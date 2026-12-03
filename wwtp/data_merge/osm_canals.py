"""OpenStreetMap canals and drains of the whole planet (stage osm_canals), for the canal flag of the outfall.

Settings: config.yaml, section ``osm_canals`` (the planet's URLs and osmium from section ``osm_planet``). Command:
``python -m wwtp.data_merge.osm_canals prepare`` (Snakemake rule osm_canals; a cluster job: compute nodes have
internet).

Hanh Nguyen (3 Dec 2026): many plants discharge into canals and drains, which HydroRIVERS and WaterGAP do not
carry as rivers, so the river flow at such an outfall says little about its dilution. OpenStreetMap maps them.

``prepare`` downloads the planet (osm_planet's ``planet_urls``, the first that works, md5-checked; a planet already
in ``paths.canals_dir`` is used), keeps the ways with a ``waterway`` of ``waterway_values`` and the ways and
multipolygon relations with a ``water`` of ``water_values`` (canal areas, ``osmium tags-filter``), exports them as
lines and polygons (``osmium export``) and writes them to ``paths.canals`` (GeoPackage, layer ``canals``: osm_type,
osm_id, kind = the waterway value or ``water=<value>``, name), with ``paths.canals_info`` (source, md5, OSM data
timestamp, osmium version, features per kind). The planet is deleted afterwards unless ``keep_planet``. A file
already there is kept (delete it to take a newer planet).

``nearest`` gives the distance from points to the nearest of these features (blocks of ``block_deg`` degrees in
processes; each block reads the features in its box).
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely

from ..annotation_scripts import osm_planet
from ..starter import load_config
from ..utils import atomic_output, configure_logging, default_cpu_workers, run_with_retry

logger = logging.getLogger(__name__)

LAYER = "canals"
COLUMNS = ["osm_type", "osm_id", "kind", "name"]
FILTERED, EXPORT = "canals.osm.pbf", "canals.geojsonseq"
KM_PER_DEGREE = 111.195  # mean Earth radius (IUGG), as discharge.KM_PER_DEGREE
RECORD_SEPARATOR = "\x1e"  # osmium's GeoJSON Text Sequence starts every feature with it (RFC 8142)


# --------------------------------------------------------------------------- #
# prepare: planet -> canals                                                   #
# --------------------------------------------------------------------------- #
def filter_expressions(cfg):
    """``osmium tags-filter`` expressions: ways with the waterway values, ways and relations with the water ones."""
    out = [f"w/waterway={','.join(cfg['waterway_values'])}"]
    if cfg["water_values"]:
        out.append(f"wr/water={','.join(cfg['water_values'])}")
    return out


def kind_of(tags, cfg):
    """``canal``, ``drain`` (the waterway value) or ``water=canal``; None for an object of neither."""
    if "waterway" in tags and tags["waterway"] in cfg["waterway_values"]:
        return tags["waterway"]
    if "water" in tags and tags["water"] in cfg["water_values"]:
        return f"water={tags['water']}"
    return None


def read_export(path, cfg):
    """The features of an ``osmium export`` GeoJSON Text Sequence, in chunks of ``chunk_features`` (GeoDataFrames
    with COLUMNS, EPSG:4326). Features of no kind (members pulled in by a relation) are left out."""
    rows, geometries = [], []
    size = int(cfg["chunk_features"])
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.lstrip(RECORD_SEPARATOR).strip()
            if not line:
                continue
            feature = json.loads(line)
            tags = feature["properties"]
            kind = kind_of(tags, cfg)
            if kind is None or feature["geometry"] is None:
                continue
            rows.append((tags["@type"], int(tags["@id"]), kind, tags["name"] if "name" in tags else None))
            geometries.append(json.dumps(feature["geometry"]))
            if len(rows) >= size:
                yield chunk(rows, geometries)
                rows, geometries = [], []
    if rows:
        yield chunk(rows, geometries)


def chunk(rows, geometries):
    df = pd.DataFrame(rows, columns=COLUMNS)
    return gpd.GeoDataFrame(df, geometry=shapely.from_geojson(geometries), crs=4326)


def prepare(cfg, planet_cfg):
    """The canals file from the planet (see the module's docstring); nothing when it is there."""
    target, info_path = cfg["paths"]["canals"], cfg["paths"]["canals_info"]
    if os.path.exists(target) and os.path.exists(info_path):
        logger.info("%s is there already", target)
        return
    folder = cfg["paths"]["canals_dir"]
    os.makedirs(folder, exist_ok=True)
    osmium = osm_planet.osmium_binary(planet_cfg)
    planet = os.path.join(folder, osm_planet.PLANET)
    if not os.path.exists(planet):
        osm_planet.download(list(planet_cfg["planet_urls"]), planet, planet_cfg)
    source_path = planet + ".json"
    source = {}
    if os.path.exists(source_path):
        with open(source_path) as fh:
            source = json.load(fh)
    header = json.loads(subprocess.run([osmium, "fileinfo", "-j", planet], check=True, capture_output=True,
                                       text=True).stdout)["header"]["option"]  # fmt: skip
    filtered, export = os.path.join(folder, FILTERED), os.path.join(folder, EXPORT)
    expressions = filter_expressions(cfg)
    osm_planet.run(osmium, "tags-filter", "--overwrite", "-o", filtered, planet, *expressions)
    osm_planet.run(osmium, "export", "--overwrite", "-o", export, "-f", "geojsonseq", "--attributes=type,id",
                   "--geometry-types=linestring,polygon", filtered)  # fmt: skip
    counts = Counter()
    with atomic_output(target) as tmp:
        first = True
        for part in read_export(export, cfg):
            pyogrio.write_dataframe(part, tmp, layer=LAYER, driver="GPKG", append=not first)
            first = False
            counts.update(part["kind"])
        if first:  # nothing found: an empty layer, so that a reader finds no canal rather than no file
            pyogrio.write_dataframe(chunk([], []), tmp, layer=LAYER, driver="GPKG")
    version = subprocess.run([osmium, "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    info = {**source, "osm_timestamp": header["osmosis_replication_timestamp"]
            if "osmosis_replication_timestamp" in header else "", "filter": expressions, "osmium": version,
            "features": dict(counts), "prepared": time.strftime("%Y-%m-%d %H:%M")}  # fmt: skip
    with atomic_output(info_path) as tmp, open(tmp, "w") as fh:
        json.dump(info, fh, indent=2)
    os.remove(export)
    if not cfg["keep_planet"]:
        os.remove(planet)
    logger.info("canals of the planet of %s: %s", info["osm_timestamp"], dict(counts))


# --------------------------------------------------------------------------- #
# Distances                                                                   #
# --------------------------------------------------------------------------- #
def nearest_block(lon, lat, max_m, path):
    """For points of one block: distance (m) to the nearest feature of ``path`` within ``max_m``, its kind and
    its OSM element (type/id); NaN / None where none."""
    n = len(lon)
    out = pd.DataFrame({"m": np.full(n, np.nan), "kind": np.full(n, None, dtype=object),
                        "osm": np.full(n, None, dtype=object)})  # fmt: skip
    pad = max_m / 1000 / KM_PER_DEGREE * 1.5
    pad_lon = pad / max(np.cos(np.radians(min(np.max(np.abs(lat)) + pad, 89.0))), 1e-6)
    bbox = (np.min(lon) - pad_lon, np.min(lat) - pad, np.max(lon) + pad_lon, np.max(lat) + pad)
    canals = pyogrio.read_dataframe(path, layer=LAYER, bbox=bbox, columns=["osm_type", "osm_id", "kind"])
    if not len(canals):
        return out
    aeqd = f"+proj=aeqd +lat_0={float(np.mean(lat))} +lon_0={float(np.mean(lon))} +datum=WGS84 +units=m"
    shapes = canals.geometry.to_crs(aeqd).to_numpy()
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(aeqd).to_numpy()
    (i_pt, i_shape), dist = shapely.STRtree(shapes).query_nearest(pts, max_distance=max_m, return_distance=True,
                                                                   all_matches=False)  # fmt: skip
    out.loc[i_pt, "m"] = dist
    out.loc[i_pt, "kind"] = canals["kind"].to_numpy()[i_shape]
    out.loc[i_pt, "osm"] = (canals["osm_type"].astype(str) + "/" + canals["osm_id"].astype(str)).to_numpy()[i_shape]
    return out


def nearest(lon, lat, max_m, cfg):
    """``nearest_block`` for every point (arrays; NaN: no point), in blocks of ``block_deg`` degrees in a process
    pool: DataFrame m, kind, osm."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = pd.DataFrame({"m": np.full(lon.size, np.nan), "kind": np.full(lon.size, None, dtype=object),
                        "osm": np.full(lon.size, None, dtype=object)})  # fmt: skip
    where = np.flatnonzero(np.isfinite(lon) & np.isfinite(lat))
    if not where.size:
        return out
    size = float(cfg["block_deg"])
    blocks = pd.DataFrame({"x": np.floor(lon[where] / size), "y": np.floor(lat[where] / size), "pos": where})
    positions = {key: g["pos"].to_numpy() for key, g in blocks.groupby(["x", "y"])}
    tasks = {key: (lon[p], lat[p], float(max_m), cfg["paths"]["canals"]) for key, p in positions.items()}
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(nearest_block, tasks, default_cpu_workers(), "nearest canals", executor_cls=executor)
    for key, df in results.items():
        out.iloc[positions[key], :] = df.to_numpy(dtype=object)
    out["m"] = pd.to_numeric(out["m"], errors="coerce").astype(float)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["prepare"])
    parser.parse_args()
    prepare(load_config(script_name="osm_canals"), load_config(script_name="osm_planet"))


if __name__ == "__main__":
    configure_logging()
    main()
