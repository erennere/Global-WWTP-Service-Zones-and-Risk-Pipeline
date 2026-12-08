"""The discharge locations of the release against real, reported outfalls (stage discharge_validation).

Settings: config.yaml, section ``discharge_validation`` (and ``discharge`` for the tracing). Commands
(``python -m wwtp.data_merge.discharge_validation <command>``)::

    fetch   the real outfalls' files (``sources``) into ``paths.validation_dir``/<source>/ (national_data's
            fetch: files already there are kept; manifest.json there records each file or its error).
            Needs internet: the Snakemake rule discharge_truth is a local rule (login node). No failed file stops
            it: what is missing is left out of the validation and listed in its sources.csv.
    run     the validation (Snakemake: ``snakemake discharge_validation``; runs again whenever the release
            file changes, after discharge_truth).

Real outfalls (the truth):

- EU / EEA: the UWWTD discharge points of the EEA (``uwwtd_calls``: the Article 15 tables of a data call, a zip in
  ``paths.uwwtd_dir``; CC BY 4.0), linked to our plants by ``uwwCode``; ``dcpWaterBodyType`` tells what they
  discharge into: FW freshwater, CW coastal water, ES estuary, LF / LC on land.
- Canada: the WSER identification file (``paths.wser``), linked by the facility ID (our
  plants with SOURCE_DS CA_WSER); the discharge-point columns are found by ``wser_lat_pattern`` /
  ``wser_lon_pattern``. When the file or the columns are missing, its columns are logged and Canada is left out.
- United States: EPA ECHO ICIS-NPDES (``paths.echo_outfalls``, ``paths.echo_npdes``): the external outfalls of
  active individual sewage treatment permits, linked to our US plant nearest to the permit holder's location
  (``us_match_m``; one to one). Missing files or columns are logged, the US left out.

An outfall reported within ``at_plant_m`` of our plant, or of the plant's location as the UWWTD reports it, is the
plant's own location, not an outfall: it is left
out of the distance and river measures (its water body type still counts). A real outfall into freshwater or an
estuary is on the HydroRIVERS reach nearest to it within ``snap_m`` (its reach; none farther away).

Candidates, each with a reach, a point and a type (river / sea / inland_sink / none):

- ``radius_<r>km``: our method with the larger-river radius r (``radii_km``; 0 = the first river downhill), traced
  again for the plants with an outfall; the release holds the configured radius.
- ``hydrowaste``: HydroWASTE's outfall (LAT_OUT / LON_OUT, HYRIV_ID) of the plant's HydroWASTE record
  (HW_WASTE_ID); sea where HydroWASTE puts it within 10 km of the coast (COAST_10KM, its infinite dilution).
- ``nearest_reach``: the HydroRIVERS reach nearest to the plant (within ``nearest_reach_max_m``), at its point
  closest to the plant: what plain snapping gives.
- ``mixed``: downhill decides sea or inland sink (``radius_0km``); a river: the nearest reach.
- ``dilution_large_<r>km``: option 3 with an extra rule for large plants (Eren, 8 Dec 2026): a plant serving at least
  ``large_plant_people`` goes to the largest river downstream within r km (our method's larger river), the rest keep
  option 3's outfall; r of ``large_plant_radii_km``. Summary group "people served": below / above that size.
- ``dilution``: option 3 (section discharge_dilution, wwtp/data_merge/discharge_dilution.py): where the river
  dilutes the plant's effluent at least df_min times, within a path cap by plant size; its reach is the one
  nearest to its outfall within ``snap_m`` (as for the real outfalls). plants.csv also holds each plant's option
  3 code, dilution factor at mean and low flow and where its flow comes from (dilution_code, dilution_df,
  dilution_df_low, dilution_flow); summary.csv a group per code.

Measures per plant and candidate, against the plant's outfall nearest to the candidate's point:
``dist_km`` (candidate point to the real outfall), ``type_ok`` (river for FW, sea for CW; ES and land not scored),
``same_reach``, ``relation`` (same reach / ours upstream / ours downstream / other river / ours none, along
HydroRIVERS), ``flow_log10`` (|log10| of the candidate reach's mean discharge over the real reach's),
``wg3_flow_log10`` (the same with the river flow at the two points themselves, each on the 90 m cell of its
reach's river: section river_flow, WaterGAP 3 at 90 m, HydroRIVERS outside it; also ``q_wg3_true`` /
``q_wg3_cand`` (mean), ``low_wg3_*`` (lowest month), ``wg3_flow_*`` (where the flow comes from) and
``q_hr_true`` (HydroRIVERS on the same cell)). Summaries for all plants, per water body type, per country and for
the plants HydroWASTE has an outfall for (head to head).

Hanh Nguyen's points (3 Dec 2026; section outfall, wwtp/data_merge/outfall.py): ``modelled_destination`` per plant
(the first river downhill: river, sea, inland_sink, unresolved; a summary group); canal_check.csv: the canal flag
(OpenStreetMap canals and drains, osm_canals) against the plants whose real outfall lies on a canal (within the
outfall's ``canal_on_m``): per distance of ``canal_check_m`` the plants flagged, precision and recall, and the share
of first rivers on the real outfall's reach by flag; destination_check.csv: UWWTD's reported destination against
the modelled one, plants per pair.

Writes ``paths.output_dir``/plants.csv (one row per plant and candidate), summary.csv, flows.csv (WaterGAP 3 at the
real outfalls against HydroRIVERS on the same cell (q of the nearest reach x upstream area), by river size
(DIS_AV_CMS of the reach, ``flow_size_breaks``) and where the flow comes from: median ratio, share within
``flow_factor``, lowest month over mean), canal_check.csv, destination_check.csv and sources.csv (each truth
file: used or why not, its outfalls, the plants linked to it); prints the summaries and the sources.

``linked_truth`` (the real outfalls linked to the plants) also gives outfall its reported outfalls.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import multiprocessing
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Geod
from scipy.spatial import cKDTree
from shapely.ops import nearest_points

from ..pop_validation_scripts import national_data
from ..starter import load_config
from ..utils import atomic_output, configure_logging, default_cpu_workers, run_with_retry
from . import discharge as dis
from . import discharge_dilution as dil
from . import osm_canals

logger = logging.getLogger(__name__)
GEOD = Geod(ellps="WGS84")
# UWWTD dcpWaterBodyType (EIONET data dictionary): what the outfall discharges into
FRESHWATER, COASTAL, ESTUARY = "FW", "CW", "ES"
TRUTH_COLUMNS = ["source", "key", "outfall", "lon", "lat", "kind"]
# UWWTD dcpIrrigation of an outfall (IR irrigation, IN infiltration, OT other; empty: none), for its destination
USE = "use"
# the plant's own location as the truth source reports it (UWWTD), to tell outfalls reported at the plant
REPORTED_PLANT = ["plant_lon", "plant_lat"]
SOURCE_COLUMNS = ["truth", "input", "status", "outfalls", "new_codes"]


# --------------------------------------------------------------------------- #
# Real outfalls                                                               #
# --------------------------------------------------------------------------- #
def fetch(cfg):
    """The files of ``sources`` (national_data's fetch, with a short connect timeout: a host that does not answer
    is given up after ``connect_timeout_seconds`` per try). Returns the manifest entries of these files."""
    timeout = (int(cfg["connect_timeout_seconds"]), int(cfg["request_timeout_seconds"]))
    nd_cfg = {"sources": cfg["sources"], "paths": {"validation_dir": cfg["paths"]["validation_dir"]},
              "request_headers": cfg["request_headers"], "page_size": cfg["page_size"],
              "request_timeout_seconds": timeout}  # fmt: skip
    manifest = national_data.fetch_all(nd_cfg)
    keys = [f"{source}/{name}" for source, entry in cfg["sources"].items() for name in entry["files"]]
    for key in keys:
        if "error" in manifest[key]:
            logger.warning("%s: not downloaded (%s); left out of the validation", key, manifest[key]["error"])
        else:
            logger.info("%s: %s bytes", key, manifest[key]["bytes"])
    return {key: manifest[key] for key in keys}


def not_downloaded(cfg, path):
    """Why ``path`` (a file of ``sources``) is not there: its error in the fetch's manifest.json."""
    name, manifest_path = os.path.basename(path), os.path.join(cfg["paths"]["validation_dir"], "manifest.json")
    keys = [f"{source}/{name}" for source, entry in cfg["sources"].items() if name in entry["files"]]
    record = {}
    if keys and os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)
        record = manifest[keys[0]] if keys[0] in manifest else {}
    reason = record["error"] if "error" in record else "not fetched yet (rule discharge_truth)"
    return f"not downloaded: {reason}"[:400]


def read_table(zip_path, member, cfg):
    """The CSV ``member`` of ``zip_path`` as text (the delimiter is the one its header line has most of); column
    names in lower case. KeyError when the zip has no such member."""
    with zipfile.ZipFile(zip_path) as zf:
        names = {n.split("/")[-1].lower(): n for n in zf.namelist()}
        if member.lower() not in names:
            raise KeyError(f"{os.path.basename(zip_path)} has no {member}; it has {sorted(names)}")
        raw = zf.read(names[member.lower()])
    text = raw.decode(cfg["uwwtd_encoding"], errors="replace")
    header = text.split("\n", 1)[0]
    sep = max([",", ";", "\t", "|"], key=header.count)
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False, na_values=[""])
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def need(df, columns, name):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{name} lacks {missing}; its columns: {list(df.columns)}")


def lonlat(df, prefix, name):
    """``<prefix>longitude`` / ``<prefix>latitude``; NaN where missing, out of range or exactly (0, 0)."""
    need(df, [f"{prefix}longitude", f"{prefix}latitude"], name)
    lon = pd.to_numeric(df[f"{prefix}longitude"], errors="coerce").astype(float)
    lat = pd.to_numeric(df[f"{prefix}latitude"], errors="coerce").astype(float)
    bad = (lon.abs() > 180) | (lat.abs() > 90) | ((lon == 0) & (lat == 0))
    return lon.mask(bad), lat.mask(bad)


def codes(series):
    return series.fillna("").astype(str).str.strip()


def uwwtd_call(zip_path, call, cfg):
    """One UWWTD call: its active discharge points (TRUTH_COLUMNS) with the plant's reported location
    (REPORTED_PLANT), and the number of inactive points left out."""
    p = read_table(zip_path, call["points"], cfg)
    need(p, ["uwwcode", "dcpcode", "dcpwaterbodytype", "dcpstate", "dcpirrigation"], call["points"])
    lon, lat = lonlat(p, "dcp", call["points"])
    out = pd.DataFrame({"source": "UWWTD", "key": codes(p["uwwcode"]), "outfall": codes(p["dcpcode"]), "lon": lon,
                        "lat": lat, "kind": codes(p["dcpwaterbodytype"]).str.upper(),
                        USE: codes(p["dcpirrigation"]).str.upper()})  # fmt: skip
    inactive = codes(p["dcpstate"]).str.lower().isin([v.lower() for v in cfg["uwwtd_inactive"]])
    out = out[~inactive.to_numpy()]
    out = out[out["key"].ne("")].dropna(subset=["lon", "lat"])
    q = read_table(zip_path, call["plants"], cfg)
    need(q, ["uwwcode"], call["plants"])
    qlon, qlat = lonlat(q, "uww", call["plants"])
    located = pd.DataFrame({"key": codes(q["uwwcode"]), "plant_lon": qlon, "plant_lat": qlat})
    located = located.dropna(subset=REPORTED_PLANT).drop_duplicates("key").set_index("key")
    out = out.join(located, on="key")
    return out[[*TRUTH_COLUMNS, USE, *REPORTED_PLANT]].reset_index(drop=True), int(inactive.sum())


def load_uwwtd(cfg):
    """The UWWTD outfalls of the calls of ``uwwtd_calls`` that are there, in order (a plant code is taken from the
    first call that has it), and a line per call for sources.csv."""
    parts, taken, lines = [], set(), []
    for call in cfg["uwwtd_calls"]:
        path = os.path.join(cfg["paths"]["uwwtd_dir"], call["file"])
        line = dict.fromkeys(SOURCE_COLUMNS, 0) | {"truth": "UWWTD", "input": call["file"]}
        if not os.path.exists(path):
            line["status"] = not_downloaded(cfg, path)
        else:
            try:
                part, inactive = uwwtd_call(path, call, cfg)
            except Exception as err:  # one unreadable file must not hide the others
                line["status"] = f"unreadable: {type(err).__name__}: {err}"[:400]
            else:
                part = part[~part["key"].isin(taken)].assign(input=call["file"])
                taken |= set(part["key"])
                parts.append(part)
                line.update(status=f"used ({inactive} inactive points left out)", outfalls=len(part),
                            new_codes=part["key"].nunique())  # fmt: skip
        log = logger.info if line["status"].startswith("used") else logger.warning
        log("UWWTD %s: %s (%d outfalls, %d new plant codes)", call["file"], line["status"], line["outfalls"],
            line["new_codes"])  # fmt: skip
        lines.append(line)
    empty = pd.DataFrame(columns=[*TRUTH_COLUMNS, USE, *REPORTED_PLANT, "input"])
    return (pd.concat(parts, ignore_index=True) if parts else empty), lines


def single_column(df, pattern):
    found = [c for c in df.columns if re.search(pattern, c)]
    return found[0] if len(found) == 1 else None


def load_wser(cfg):
    """Canada's WSER points by facility ID (per facility the points of the first type of ``wser_point_types`` it
    has), and its line for sources.csv; empty (columns or types logged) when the file, a column or the types are
    missing."""
    path = cfg["paths"]["wser"]
    line = dict.fromkeys(SOURCE_COLUMNS, 0) | {"truth": "CA_WSER", "input": os.path.basename(path)}
    empty = pd.DataFrame(columns=[*TRUTH_COLUMNS, *REPORTED_PLANT, "input"])
    if not os.path.exists(path):
        logger.warning("Canada left out: %s not there", path)
        return empty, line | {"status": not_downloaded(cfg, path)}
    df = pd.read_csv(path, dtype=str, encoding=cfg["wser_encoding"])
    df.columns = [c.strip() for c in df.columns]
    lat, lon = single_column(df, cfg["wser_lat_pattern"]), single_column(df, cfg["wser_lon_pattern"])
    kind = single_column(df, cfg["wser_type_pattern"])
    if lat is None or lon is None or kind is None or cfg["wser_id_column"] not in df.columns:
        logger.warning("Canada left out: no single latitude / longitude / point-type column in %s; columns: %s",
                       path, list(df.columns))  # fmt: skip
        return empty, line | {
            "status": f"unreadable: no single latitude / longitude / type column; columns {list(df.columns)}"
        }
    types = df[kind].fillna("").str.strip()
    logger.info("Canada: point types %s", types.value_counts().to_dict())
    rank = pd.Series(np.nan, index=df.index)
    for i, pattern in reversed(list(enumerate(cfg["wser_point_types"]))):
        rank[types.str.contains(pattern, regex=True)] = i
    out = pd.DataFrame({"source": "CA_WSER", "key": df[cfg["wser_id_column"]].str.strip(), "outfall": types,
                        "lon": pd.to_numeric(df[lon], errors="coerce"), "lat": pd.to_numeric(df[lat], errors="coerce"),
                        "kind": None, "rank": rank})  # fmt: skip
    out = out.dropna(subset=["key", "lon", "lat", "rank"])
    out = out[out["rank"] == out.groupby("key")["rank"].transform("min")]
    out = out.drop_duplicates(["key", "lon", "lat"])
    if out.empty:
        logger.warning("Canada left out: no point of the types %s; types found: %s", cfg["wser_point_types"],
                       types.value_counts().to_dict())  # fmt: skip
        return empty, line | {
            "status": f"unreadable: no point of the configured types; types {types.value_counts().to_dict()}"
        }
    logger.info("Canada: %d points of %d facilities (%s)", len(out), out["key"].nunique(),
                out["outfall"].value_counts().to_dict())  # fmt: skip
    line.update(status="used", outfalls=len(out), new_codes=out["key"].nunique())
    return out[TRUTH_COLUMNS].assign(plant_lon=np.nan, plant_lat=np.nan, input=line["input"]), line


def plant_keys(points):
    """The key that links a plant to a truth source: (source, key) per plant."""
    uww = points["uwwCode"].astype(object).where(points["uwwCode"].notna(), None)
    wser = points["SOURCE_ID"].where(points["SOURCE_DS"].astype(str) == "CA_WSER")
    keys = pd.concat([
        pd.DataFrame({"plant": points.index, "source": "UWWTD", "key": uww.astype(str).str.strip()})[uww.notna()],
        pd.DataFrame({"plant": points.index, "source": "CA_WSER", "key": wser.astype(str).str.strip()})[wser.notna()],
    ])  # fmt: skip
    return keys[keys["key"].ne("") & keys["key"].ne("nan")]


def zip_csv(path, name, columns, cfg):
    """The CSV ``name`` inside the zip ``path`` (columns ``columns``, as text, chunk by chunk); None (columns
    logged) when it lacks one of them."""
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.split("/")[-1].upper() == name.upper()]
        if len(members) != 1:
            logger.warning("%s: no single %s inside (%s)", path, name, zf.namelist())
            return None
        with zf.open(members[0]) as f:
            header = pd.read_csv(f, nrows=0, encoding=cfg["echo_encoding"]).columns
        missing = [c for c in columns if c not in header]
        if missing:
            logger.warning("%s: %s lacks %s; its columns: %s", path, name, missing, list(header))
            return None
        with zf.open(members[0]) as f:
            return pd.concat(pd.read_csv(f, usecols=columns, dtype=str, encoding=cfg["echo_encoding"],
                                         chunksize=500_000), ignore_index=True)  # fmt: skip


def unit_xyz(lon, lat):
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def load_us(points, cfg):
    """US: EPA ECHO ICIS-NPDES. The external outfalls (permitted-feature coordinates) of active individual sewage
    treatment permits (SIC ``echo_sic`` or NAICS ``echo_naics``), linked to our plant nearest to the permit
    holder's location (ICIS_FACILITIES) within ``us_match_m``, one permit per plant and one plant per permit.
    Rows: plant + TRUTH_COLUMNS + REPORTED_PLANT (the permit holder's location) + input; empty (logged) without the
    data. Also its line for sources.csv."""
    outfalls_zip, npdes_zip = cfg["paths"]["echo_outfalls"], cfg["paths"]["echo_npdes"]
    empty = pd.DataFrame(columns=["plant", *TRUTH_COLUMNS, *REPORTED_PLANT, "input"])
    line = dict.fromkeys(SOURCE_COLUMNS, 0) | {"truth": "US_NPDES", "input": os.path.basename(outfalls_zip)}
    absent = [p for p in (outfalls_zip, npdes_zip) if not os.path.exists(p)]
    if absent:
        logger.warning("United States left out: %s not there", absent)
        return empty, line | {"status": "; ".join(f"{os.path.basename(p)} {not_downloaded(cfg, p)}" for p in absent)}
    o = zip_csv(outfalls_zip, "NPDES_OUTFALLS_LAYER.csv", ["EXTERNAL_PERMIT_NMBR", "PERMIT_TYPE_CODE",
                "PERMIT_STATUS_CODE", "SIC_CODES", "NAICS_CODES", "PERM_FEATURE_NMBR", "LATITUDE83", "LONGITUDE83",
                "SUB_TYPE_DESC", "LATLONG_TYPE"], cfg)  # fmt: skip
    f = zip_csv(npdes_zip, "ICIS_FACILITIES.csv", ["NPDES_ID", "GEOCODE_LATITUDE", "GEOCODE_LONGITUDE"], cfg)
    if o is None or f is None:
        logger.warning("United States left out")
        return empty, line | {"status": "unreadable: a file or column is missing (see the log)"}
    sewage = o["SIC_CODES"].fillna("").str.contains(cfg["echo_sic"]) | o["NAICS_CODES"].fillna("").str.contains(
        cfg["echo_naics"]
    )
    keep = (
        sewage
        & o["PERMIT_TYPE_CODE"].isin(cfg["echo_permit_types"])
        & ~o["PERMIT_STATUS_CODE"].isin(cfg["echo_inactive_status"])
        & o["SUB_TYPE_DESC"].eq(cfg["echo_outfall_type"])
        & o["LATLONG_TYPE"].fillna("").str.contains(cfg["echo_feature_pattern"], regex=True)
    )
    o = o[keep].assign(
        lon=pd.to_numeric(o["LONGITUDE83"], errors="coerce"), lat=pd.to_numeric(o["LATITUDE83"], errors="coerce")
    )
    o = o.dropna(subset=["lon", "lat"])
    f = f.assign(plant_lon=pd.to_numeric(f["GEOCODE_LONGITUDE"], errors="coerce"),
                 plant_lat=pd.to_numeric(f["GEOCODE_LATITUDE"], errors="coerce"))  # fmt: skip
    f = (
        f[f["NPDES_ID"].isin(o["EXTERNAL_PERMIT_NMBR"])]
        .dropna(subset=["plant_lon", "plant_lat"])
        .drop_duplicates("NPDES_ID")
    )
    us = points[points["ISO_2"].isin(cfg["us_countries"])]
    logger.info("United States: %d sewage permits with outfall coordinates, %d with a location; %d US plants",
                o["EXTERNAL_PERMIT_NMBR"].nunique(), len(f), len(us))  # fmt: skip
    line.update(status="used", outfalls=len(o), new_codes=o["EXTERNAL_PERMIT_NMBR"].nunique())
    if not len(f) or not len(us):
        return empty, line
    chord = 2 * np.sin(float(cfg["us_match_m"]) / 2 / 6_371_008.8)  # metres on the mean Earth sphere as a chord
    dist, near = cKDTree(unit_xyz(f["plant_lon"], f["plant_lat"])).query(
        unit_xyz(us.geometry.x, us.geometry.y), distance_upper_bound=chord
    )
    found = np.isfinite(dist)
    pairs = pd.DataFrame({"plant": us.index[found], "key": f["NPDES_ID"].to_numpy()[near[found]], "d": dist[found]})
    pairs = pairs.sort_values("d").drop_duplicates("key")  # one plant per permit: the nearest
    pairs = pairs.merge(f[["NPDES_ID", "plant_lon", "plant_lat"]], left_on="key", right_on="NPDES_ID")
    out = pairs.merge(o[["EXTERNAL_PERMIT_NMBR", "PERM_FEATURE_NMBR", "lon", "lat"]], left_on="key",
                      right_on="EXTERNAL_PERMIT_NMBR")  # fmt: skip
    out = out.assign(source="US_NPDES", outfall=out["PERM_FEATURE_NMBR"], kind=None, input=line["input"])
    logger.info("United States: %d plants linked to a permit, %d outfalls", out["plant"].nunique(), len(out))
    return out[["plant", *TRUTH_COLUMNS, *REPORTED_PLANT, "input"]], line


# --------------------------------------------------------------------------- #
# Nearest reaches                                                             #
# --------------------------------------------------------------------------- #
def nearest_block(lon, lat, max_m, rivers_path):
    """For points of one block: nearest reach within ``max_m``, its closest point and the distance (m)."""
    pad = max_m / 1000 / dis.KM_PER_DEGREE * 1.5
    pad_lon = pad / max(np.cos(np.radians(min(np.max(np.abs(lat)) + pad, 89.0))), 1e-6)
    bbox = (np.min(lon) - pad_lon, np.min(lat) - pad, np.max(lon) + pad_lon, np.max(lat) + pad)
    rivers = pyogrio.read_dataframe(rivers_path, bbox=bbox, columns=["HYRIV_ID"])
    n = len(lon)
    out = pd.DataFrame({"reach": pd.array([pd.NA] * n, dtype="Int64"), "lon": np.nan, "lat": np.nan, "m": np.nan})
    if not len(rivers):
        return out
    aeqd = f"+proj=aeqd +lat_0={float(np.mean(lat))} +lon_0={float(np.mean(lon))} +datum=WGS84 +units=m"
    lines = rivers.to_crs(aeqd)
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs=4326).to_crs(aeqd)
    (i_pt, i_line), dist = lines.sindex.nearest(pts, max_distance=max_m, return_distance=True)
    first = ~pd.Series(i_pt).duplicated().to_numpy()  # ties: the first reach
    i_pt, i_line, dist = i_pt[first], i_line[first], dist[first]
    near = gpd.GeoSeries([nearest_points(pts.iloc[p], lines.geometry.iloc[k])[1] for p, k in zip(i_pt, i_line)],
                         crs=aeqd).to_crs(4326)  # fmt: skip
    out.loc[i_pt, "reach"] = rivers["HYRIV_ID"].to_numpy()[i_line]
    out.loc[i_pt, "lon"], out.loc[i_pt, "lat"], out.loc[i_pt, "m"] = near.x.to_numpy(), near.y.to_numpy(), dist
    return out


def nearest_reaches(lon, lat, max_m, cfg):
    """``nearest_block`` for every point, in blocks of discharge.block_deg degrees, in a process pool."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    out = pd.DataFrame({"reach": pd.array([pd.NA] * len(lon), dtype="Int64"), "lon": np.nan, "lat": np.nan,
                        "m": np.nan})  # fmt: skip
    where = np.flatnonzero(~np.isnan(lon) & ~np.isnan(lat))
    size = float(cfg["discharge"]["block_deg"])
    blocks = pd.DataFrame({"x": np.floor(lon[where] / size), "y": np.floor(lat[where] / size), "pos": where})
    positions = {key: g["pos"].to_numpy() for key, g in blocks.groupby(["x", "y"])}
    tasks = {key: (lon[p], lat[p], float(max_m), cfg["discharge"]["paths"]["rivers"]) for key, p in positions.items()}
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(nearest_block, tasks, default_cpu_workers(), "nearest reaches", executor_cls=executor)
    for key, df in results.items():
        out.iloc[positions[key], :] = df.to_numpy(dtype=object)
    out["reach"] = pd.array(pd.to_numeric(out["reach"], errors="coerce"), dtype="Int64")
    for c in ("lon", "lat", "m"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    return out


# --------------------------------------------------------------------------- #
# Candidates                                                                  #
# --------------------------------------------------------------------------- #
def ours(points, cfg, radius_km):
    """Our method with the larger-river radius ``radius_km``: reach, point, type and the safety check per plant."""
    dcfg = {**cfg["discharge"], "larger_river_radius_km": float(radius_km)}
    found = dis.assign(points, dcfg)
    river = found["LARGE_HYRIV_ID"].notna()
    return pd.DataFrame({
        "reach": found["LARGE_HYRIV_ID"],
        "lon": found["LARGE_LON"].where(river, found["FIRST_LON"]),
        "lat": found["LARGE_LAT"].where(river, found["FIRST_LAT"]),
        "type": found["DIS_TYPE"],
        "check": found["DIS_CHECK"],
    }, index=points.index)  # fmt: skip


def hydrowaste(points, cfg):
    """HydroWASTE's outfall of each plant's HydroWASTE record (none where the plant has none), from
    ``paths.hydrowaste`` (its zip or the CSV), and its line for sources.csv; None (the candidate is left out) when
    the file is not there."""
    path = cfg["paths"]["hydrowaste"]
    line = dict.fromkeys(SOURCE_COLUMNS, 0) | {"truth": "HydroWASTE (a candidate)", "input": os.path.basename(path)}
    if not os.path.exists(path):
        logger.warning("HydroWASTE left out: %s not there", path)
        return None, line | {"status": not_downloaded(cfg, path)}
    hw = dil.read_hydrowaste(
        path, cfg["hydrowaste_encoding"], ["WASTE_ID", "LAT_OUT", "LON_OUT", "HYRIV_ID", "COAST_10KM"]
    )
    hw = hw.drop_duplicates("WASTE_ID").set_index("WASTE_ID")
    ids = dis.reach_ids(points["HW_WASTE_ID"].to_numpy())
    rows = hw.reindex(ids)
    has = rows["LAT_OUT"].notna().to_numpy()
    coast = pd.to_numeric(rows["COAST_10KM"], errors="coerce").fillna(0).to_numpy() > 0
    out = pd.DataFrame({
        "reach": pd.array(pd.to_numeric(rows["HYRIV_ID"], errors="coerce"), dtype="Int64"),
        "lon": rows["LON_OUT"].to_numpy(float), "lat": rows["LAT_OUT"].to_numpy(float),
        "type": np.where(~has, dis.NONE, np.where(coast, dis.SEA, dis.RIVER)).astype(object),
    }, index=points.index)  # fmt: skip
    out.loc[out["type"] == dis.SEA, "reach"] = pd.NA
    return out, line | {"status": "used", "outfalls": len(hw), "new_codes": int(has.sum())}


def dilution(points, cfg):
    """Option 3 (discharge_dilution): its outfall, the HydroRIVERS reach nearest to it within ``snap_m`` (none at
    the sea), its type (a lake is fresh water: river); and the per-plant columns of option 3. Also the line of
    HydroLAKES for sources.csv."""
    dcfg = cfg["dilution"]
    found = dil.assign_dilution(points, dcfg)
    near = nearest_reaches(found["DIL_LON"].to_numpy(float), found["DIL_LAT"].to_numpy(float), cfg["snap_m"], cfg)
    kind = found["DIL_WATER"].map({dil.RIVER: dis.RIVER, dil.LAKE: dis.RIVER, dil.SEA: dis.SEA,
                                   dil.INLAND: dis.INLAND_SINK, dil.NONE: dis.NONE})  # fmt: skip
    cand = pd.DataFrame({"reach": near["reach"].to_numpy(), "lon": found["DIL_LON"].to_numpy(float),
                         "lat": found["DIL_LAT"].to_numpy(float), "type": kind.to_numpy(object)},
                        index=points.index)  # fmt: skip
    cand.loc[cand["type"] == dis.SEA, "reach"] = pd.NA
    lakes = dcfg["paths"]["hydrolakes"]
    line = dict.fromkeys(SOURCE_COLUMNS, 0) | {"truth": "HydroLAKES (option 3)",
                                               "input": os.path.basename(dcfg["paths"]["hydrolakes_zip"])}  # fmt: skip
    line["status"] = "used" if os.path.exists(lakes) else not_downloaded(cfg, dcfg["paths"]["hydrolakes_zip"])
    line["outfalls"] = int((found["DIL_WATER"] == dil.LAKE).sum())
    return cand, found, line


def large_plants(points, option3, people, radii, cfg):
    """Option 3 with an extra rule for large plants (Eren, 8 Dec 2026): a plant serving at least
    ``large_plant_people`` (``people``) goes to the largest river downstream within r km of it (our method's larger
    river, traced from the first river downhill; ``radii`` holds the radii traced already), every other plant keeps
    option 3's outfall (``option3``). One candidate dilution_large_<r>km per r of ``large_plant_radii_km``."""
    big = (people >= float(cfg["large_plant_people"])).to_numpy()
    logger.info("large plants (at least %s people): %d of %d", f"{float(cfg['large_plant_people']):,.0f}",
                int(big.sum()), len(points))  # fmt: skip
    out = {}
    for r in cfg["large_plant_radii_km"]:
        cand = option3.copy()
        if big.any():
            traced = radii[r] if r in radii else ours(points.geometry[big], cfg, r)
            idx = points.index[big]
            for column in ("reach", "lon", "lat", "type"):
                cand[column] = cand[column].astype(object)
                cand.loc[idx, column] = traced.loc[idx, column].astype(object).to_numpy()
            cand["reach"] = pd.to_numeric(cand["reach"], errors="coerce").astype(option3["reach"].dtype)
            cand["lon"], cand["lat"] = cand["lon"].astype(float), cand["lat"].astype(float)
        out[f"dilution_large_{float(r):g}km"] = cand
    return out


def mixed(first, near):
    """The mixed option: downhill decides sea or inland sink (``first``, radius 0); a river: the nearest reach."""
    out = near.copy()
    water = first["type"].isin([dis.SEA, dis.INLAND_SINK]).to_numpy()
    for column in out.columns:
        out[column] = out[column].where(~water, first[column])
    return out


def nearest(points, cfg):
    """The HydroRIVERS reach nearest to the plant."""
    near = nearest_reaches(points.geometry.x.to_numpy(), points.geometry.y.to_numpy(), cfg["nearest_reach_max_m"], cfg)
    return pd.DataFrame({"reach": near["reach"].to_numpy(), "lon": near["lon"].to_numpy(), "lat": near["lat"].to_numpy(),
                         "type": np.where(near["reach"].notna(), dis.RIVER, dis.NONE).astype(object)},
                        index=points.index)  # fmt: skip


# --------------------------------------------------------------------------- #
# Measures                                                                    #
# --------------------------------------------------------------------------- #
def measure(name, cand, truth, table, cfg):
    """One row per plant: the candidate against the plant's real outfall nearest to the candidate's point."""
    t = truth[~truth["at_plant"]].join(cand, on="plant", rsuffix="_cand")
    has_point = t["lon_cand"].notna() & t["lat_cand"].notna()
    t["dist_km"] = np.nan
    t.loc[has_point, "dist_km"] = GEOD.inv(t.loc[has_point, "lon_cand"].to_numpy(), t.loc[has_point, "lat_cand"].to_numpy(),
                                           t.loc[has_point, "lon"].to_numpy(), t.loc[has_point, "lat"].to_numpy())[2] / 1000  # fmt: skip
    t = t.sort_values("dist_km", na_position="last").drop_duplicates("plant")  # the outfall nearest to the candidate
    at_plant = truth[truth["at_plant"]].drop_duplicates("plant")
    at_plant = at_plant[~at_plant["plant"].isin(t["plant"])].join(cand, on="plant", rsuffix="_cand")
    rows = pd.concat([t, at_plant.assign(dist_km=np.nan)], ignore_index=True)
    kind, ctype = rows["kind"].astype(str), rows["type"].astype(str)
    rows["type_ok"] = np.where(
        kind == FRESHWATER, ctype == dis.RIVER, np.where(kind == COASTAL, ctype == dis.SEA, np.nan)
    )
    rows.loc[~kind.isin([FRESHWATER, COASTAL]), "type_ok"] = np.nan
    scored = ~rows["at_plant"] & rows["true_reach"].notna()
    rows["relation"] = None
    rows.loc[scored, "relation"] = dis.relation(rows.loc[scored, "reach"].to_numpy(dtype=object),
                                                rows.loc[scored, "true_reach"].to_numpy(dtype=object), table,
                                                int(cfg["discharge"]["report_max_hops"]))  # fmt: skip
    rows["same_reach"] = np.where(scored, rows["relation"] == "same reach", np.nan)
    q_cand, q_true = flows(rows["reach"], table), flows(rows["true_reach"], table)
    with np.errstate(divide="ignore", invalid="ignore"):
        rows["flow_log10"] = np.abs(np.log10(q_cand / q_true))
    rows.loc[~np.isfinite(rows["flow_log10"]) | ~scored, "flow_log10"] = np.nan
    rows["candidate"] = name
    keep = ["candidate", "plant", "WASTE_ID", "ISO_2", "source", "input", "key", "outfall", "kind", "at_plant", "lon", "lat",
            "true_reach", "reach", "type", "lon_cand", "lat_cand", "dist_km", "type_ok", "same_reach", "relation",
            "flow_log10"]  # fmt: skip
    return rows[keep]


def flows(reaches, table):
    ids = dis.reach_ids(np.asarray(reaches, dtype=object))
    rows = dis.reach_rows(table, np.nan_to_num(ids, nan=-1).astype("int64"))
    return np.where((rows >= 0) & ~np.isnan(ids), table["dis"][np.maximum(rows, 0)], np.nan)


def reach_areas(reaches, table):
    """(start, end) km² of each reach (NaN without one)."""
    ids = dis.reach_ids(np.asarray(reaches, dtype=object))
    rows = dis.reach_rows(table, np.nan_to_num(ids, nan=-1).astype("int64"))
    ok = (rows >= 0) & ~np.isnan(ids)
    at = np.maximum(rows, 0)
    return np.column_stack([np.where(ok, table["start"][at], np.nan), np.where(ok, table["end"][at], np.nan)])


def point_flows(plants, table, cfg):
    """River flow (river_flow: WaterGAP 3 at 90 m, HydroRIVERS outside it) at every real outfall into a river and
    at every candidate's point on a river, each on the cell of its reach's river (dil.snap): plants gets
    q_wg3_true / q_wg3_cand (mean, m³/s), low_wg3_true / low_wg3_cand (lowest month), wg3_flow_true /
    wg3_flow_cand (where the flow comes from), q_hr_true (HydroRIVERS at the same cell) and wg3_flow_log10
    (|log10| of the candidate's flow over the real outfall's). Also the table of WaterGAP 3 against HydroRIVERS at
    the real outfalls, by river size (DIS_AV_CMS of the real outfall's reach)."""
    on_river = plants["kind"].isin([FRESHWATER, ESTUARY]) & ~plants["at_plant"].astype(bool)
    cand_river = plants["type"] == dis.RIVER
    sides = {"true": ("lon", "lat", "true_reach", on_river), "cand": ("lon_cand", "lat_cand", "reach", cand_river)}
    pts = pd.concat([plants.loc[mask, [x, y, reach]].set_axis(["lon", "lat", "reach"], axis=1)
                     for x, y, reach, mask in sides.values()])  # fmt: skip
    pts["reach"] = dis.reach_ids(pts["reach"])  # one key type for both sides (int, Float64, text)
    pts = pts.dropna(subset=["lon", "lat"]).drop_duplicates().reset_index(drop=True)
    run_cfg = dil.setup(cfg["dilution"])
    got = dil.flows_at(pts["lon"].to_numpy(float), pts["lat"].to_numpy(float), run_cfg,
                       reach_areas(pts["reach"], table))  # fmt: skip
    pts = pd.concat([pts, got], axis=1)
    for side, (x, y, reach, mask) in sides.items():
        keys = plants[[x, y, reach]].set_axis(["lon", "lat", "reach"], axis=1)
        keys = keys.assign(reach=dis.reach_ids(keys["reach"]))
        joined = keys.merge(pts, on=["lon", "lat", "reach"], how="left")
        plants[f"q_wg3_{side}"] = np.where(mask, joined["q"].to_numpy(float), np.nan)
        plants[f"low_wg3_{side}"] = np.where(mask, joined["low"].to_numpy(float), np.nan)
        plants[f"wg3_flow_{side}"] = np.where(mask, joined["flow"].to_numpy(object), None)
        if side == "true":
            plants["q_hr_true"] = np.where(mask, joined["hydrorivers"].to_numpy(float), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.abs(np.log10(plants["q_wg3_cand"] / plants["q_wg3_true"]))
    plants["wg3_flow_log10"] = np.where(np.isfinite(ratio), ratio, np.nan)
    # WaterGAP 3 against HydroRIVERS at the real outfalls (one row per outfall), both on the same cell
    real = plants[on_river].drop_duplicates(["plant", "outfall", "lon", "lat"])
    real = real.assign(hydrorivers=flows(real["true_reach"], table)).dropna(subset=["hydrorivers", "q_wg3_true"])
    real = real[(real["hydrorivers"] > 0) & (real["q_wg3_true"] > 0) & (real["q_hr_true"] > 0)]
    real["log10_wg3_over_hr"] = np.log10(real["q_wg3_true"] / real["q_hr_true"])
    breaks = [float(b) for b in cfg["flow_size_breaks"]]
    labels = [f"<{breaks[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(breaks[:-1], breaks[1:])] + [f">={breaks[-1]:g}"]
    real["size"] = pd.cut(real["hydrorivers"], [0, *breaks, np.inf], labels=labels, right=False)
    factor = np.log10(float(cfg["flow_factor"]))
    rows = []
    for (size, flag), d in [(("all", "all"), real)] + list(real.groupby(["size", "wg3_flow_true"], observed=True)):
        rows.append({"hydrorivers_m3s": size, "flow": flag, "outfalls": len(d),
                     "median_hydrorivers_reach": d["hydrorivers"].median(),
                     "median_hydrorivers_here": d["q_hr_true"].median(), "median_wg3": d["q_wg3_true"].median(),
                     "median_log10_wg3_over_hr": d["log10_wg3_over_hr"].median(),
                     f"within_x{cfg['flow_factor']:g}": (d["log10_wg3_over_hr"].abs() <= factor).mean(),
                     "median_wg3_low_over_mean": (d["low_wg3_true"] / d["q_wg3_true"]).median()})  # fmt: skip
    return plants, pd.DataFrame(rows)


def summarize(plants, cfg):
    """Shares and medians per candidate and group (all, head to head with HydroWASTE, water body type, country,
    option 3's code of the plant, modelled destination, people served below or above ``large_plant_people``)."""
    factor = np.log10(float(cfg["flow_factor"]))
    hw = plants[(plants["candidate"] == "hydrowaste") & (plants["type"] != dis.NONE)]["plant"]
    groups = [("all", "all", plants), ("head to head with HydroWASTE", "all", plants[plants["plant"].isin(hw)])]
    groups += [("water body type", k, g) for k, g in plants.groupby(plants["kind"].fillna("unknown").astype(str))]
    groups += [("country", k, g) for k, g in plants.groupby(plants["ISO_2"].astype(str))]
    groups += [("option 3 code", k, g) for k, g in plants.groupby(plants["dilution_code"].astype(str))]
    groups += [("modelled destination", k, g) for k, g in plants.groupby(plants["modelled_destination"].astype(str))]
    limit = float(cfg["large_plant_people"])
    size = np.where(plants["people"] >= limit, f">={limit:,.0f}", f"<{limit:,.0f}")
    groups += [("people served", k, g) for k, g in plants.groupby(size)]
    rows = []
    for group, value, df in groups:
        for name, d in df.groupby("candidate", sort=False):
            dist = d["dist_km"].dropna()
            rel = d["relation"].dropna()
            row = {
                "group": group, "value": value, "candidate": name, "plants": d["plant"].nunique(),
                "with_outfall": int(dist.size), "median_km": dist.median(), "p75_km": dist.quantile(0.75),
                "within_1km": (dist <= 1).mean(), "within_5km": (dist <= 5).mean(),
                "type_ok": d["type_ok"].dropna().astype(float).mean(), "with_true_reach": int(rel.size),
                "same_reach": (rel == "same reach").mean(),
                "same_or_ours_upstream": rel.isin(["same reach", "ours upstream"]).mean(),
                "ours_downstream": (rel == "ours downstream").mean(), "other_river": (rel == "other river").mean(),
                "ours_none": (rel == "ours none").mean(), "median_flow_log10": d["flow_log10"].median(),
                f"flow_within_x{cfg['flow_factor']:g}": (d["flow_log10"].dropna() <= factor).mean(),
                "median_wg3_flow_log10": d["wg3_flow_log10"].median(),
                f"wg3_flow_within_x{cfg['flow_factor']:g}": (d["wg3_flow_log10"].dropna() <= factor).mean(),
            }  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def canal_check(truth, points, first, cfg):
    """How well the canal flag (section outfall) finds the plants whose real outfall lies on a canal or drain
    (osm_canals): per plant its real outfall as outfall chooses it (away from the plant, into surface water or of
    no type), on a canal within ``canal_on_m``. The modelled flag at each distance of ``canal_check_m``: a canal
    within it of the plant and nearer to the plant than the first river downhill (``first``: radius 0). Rows: per
    distance the plants, those on a canal, those flagged, precision and recall; then the share of plants whose
    first river is the real outfall's reach (same_reach), by flag (at ``canal_near_m``) and by canal."""
    from . import outfall

    ocfg, ccfg = cfg["outfall"], cfg["canals"]
    surface = truth[truth["kind"].isin([FRESHWATER, ESTUARY]) | truth["kind"].isna()]
    real, _ = outfall.choose_reported(surface, ocfg)
    columns = ["table", "value", "plants", "on_canal", "flagged", "precision", "recall", "same_reach"]
    if real.empty:
        return pd.DataFrame(columns=columns)
    idx = real.index.to_numpy(int)
    search = float(ocfg["canal_search_m"])
    at_outfall = osm_canals.nearest(real["lon"].to_numpy(float), real["lat"].to_numpy(float), search, ccfg)["m"]
    px, py = points.geometry.x.to_numpy()[idx], points.geometry.y.to_numpy()[idx]
    at_plant = osm_canals.nearest(px, py, search, ccfg)["m"].to_numpy(float)
    on = at_outfall.to_numpy(float) <= float(ocfg["canal_on_m"])
    flon = first["lon"].reindex(points.index[idx]).to_numpy(float)
    flat = first["lat"].reindex(points.index[idx]).to_numpy(float)
    to_first = np.full(idx.size, np.nan)
    has = np.isfinite(flon) & np.isfinite(flat)
    to_first[has] = GEOD.inv(px[has], py[has], flon[has], flat[has])[2]
    nearer = ~np.isfinite(to_first) | (at_plant < to_first)
    rows = []
    for limit in [float(m) for m in ocfg["canal_check_m"]]:
        flagged = (at_plant <= limit) & nearer
        hit = int((flagged & on).sum())
        rows.append({"table": "flag within m of the plant", "value": limit, "plants": int(idx.size),
                     "on_canal": int(on.sum()), "flagged": int(flagged.sum()),
                     "precision": hit / flagged.sum() if flagged.any() else np.nan,
                     "recall": hit / on.sum() if on.any() else np.nan, "same_reach": np.nan})  # fmt: skip
    rel = first.reindex(points.index[idx])
    same = pd.Series(np.nan, index=range(idx.size))
    scored = rel["reach"].notna().to_numpy() & real["true_reach"].notna().to_numpy()
    same[scored] = (dis.reach_ids(rel["reach"].to_numpy(dtype=object))[scored]
                    == dis.reach_ids(real["true_reach"].to_numpy(dtype=object))[scored]).astype(float)  # fmt: skip
    flagged = (at_plant <= float(ocfg["canal_near_m"])) & nearer
    for table, mask in (("flag at canal_near_m", flagged), ("real outfall on a canal", on)):
        for value in (True, False):
            part = mask == value
            rows.append({"table": table, "value": value, "plants": int(part.sum()), "on_canal": int((on & part).sum()),
                         "flagged": int((flagged & part).sum()), "precision": np.nan, "recall": np.nan,
                         "same_reach": same[part].mean()})  # fmt: skip
    return pd.DataFrame(rows, columns=columns)


def destination_check(truth, first, points, cfg):
    """Where the wastewater goes, reported (UWWTD's water body type of the outfall outfall would choose, else of one
    at the plant; its use on land) against modelled (the first river downhill: river, sea, inland_sink, unresolved):
    plants per pair."""
    from . import outfall

    ocfg = cfg["outfall"]
    uwwtd = truth[truth["source"] == "UWWTD"]
    away, at_plant = outfall.choose_reported(uwwtd, ocfg)
    chosen = pd.concat([away, at_plant[~at_plant.index.isin(away.index)]])
    if chosen.empty:
        return pd.DataFrame(columns=["reported", "modelled", "plants"])
    plants = points.index[chosen.index.to_numpy(int)]
    rel = first.reindex(plants)
    modelled = outfall.modelled_destination(rel["type"].astype(str), rel["check"].astype(str))
    reported = outfall.destination_of(chosen["kind"], chosen[USE], dis.reach_ids(chosen["true_reach"]), modelled, ocfg)
    pairs = pd.DataFrame({"reported": reported, "modelled": modelled})
    return pairs.groupby(["reported", "modelled"]).size().rename("plants").reset_index()


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
def write_sources(sources, out):
    with atomic_output(os.path.join(out, "sources.csv")) as tmp:
        sources.to_csv(tmp, index=False)


def linked_truth(points, cfg):
    """The real outfalls linked to ``points`` (the release's plants: WASTE_ID, ISO_2, uwwCode, SOURCE_DS, SOURCE_ID;
    EPSG:4326; ``plant`` = their position): TRUTH_COLUMNS, USE (UWWTD; empty elsewhere), REPORTED_PLANT, input,
    plant, WASTE_ID, ISO_2, plant_m (to our plant), reported_plant_m, at_plant and true_reach (the HydroRIVERS
    reach nearest to an outfall into freshwater, an estuary or of no type within ``snap_m``). Outfalls farther than
    ``max_outfall_km`` from our plant are left out. Also the sources table (SOURCE_COLUMNS, too_far,
    plants_linked)."""
    uwwtd, lines = load_uwwtd(cfg)
    wser, line = load_wser(cfg)
    us, us_line = load_us(points, cfg)
    lines += [line, us_line]
    keyed = pd.concat([uwwtd, wser], ignore_index=True).dropna(subset=["key", "lon", "lat"])
    keyed["key"] = keyed["key"].astype(str).str.strip()
    truth = pd.concat([plant_keys(points).merge(keyed, on=["source", "key"]), us], ignore_index=True)
    truth[USE] = truth[USE].fillna("").astype(str) if USE in truth.columns else ""
    sources = pd.DataFrame(lines, columns=SOURCE_COLUMNS)
    sources["too_far"], sources["plants_linked"] = 0, 0
    if truth.empty:
        return truth.assign(plant=pd.Series(dtype=int), at_plant=pd.Series(dtype=bool)), sources
    truth["plant"] = truth["plant"].astype(int)
    truth["WASTE_ID"] = points["WASTE_ID"].to_numpy()[truth["plant"].to_numpy()]
    truth["ISO_2"] = points["ISO_2"].to_numpy()[truth["plant"].to_numpy()]
    plant_xy = points.geometry.iloc[truth["plant"].to_numpy()]
    truth["plant_m"] = GEOD.inv(
        plant_xy.x.to_numpy(), plant_xy.y.to_numpy(), truth["lon"].to_numpy(), truth["lat"].to_numpy()
    )[2]
    far = truth["plant_m"] > float(cfg["max_outfall_km"]) * 1000  # a wrong coordinate, not an outfall
    sources["too_far"] = sources["input"].map(truth[far].groupby("input").size()).fillna(0).astype(int)
    truth = truth[~far].reset_index(drop=True)
    sources["plants_linked"] = sources["input"].map(truth.groupby("input")["plant"].nunique()).fillna(0).astype(int)
    for name, part in sources.groupby("truth", sort=False):
        if not part["plants_linked"].sum():
            logger.warning("%s left out of the validation: no plant linked (%s)", name, "; ".join(part["status"]))
    if truth.empty:
        return truth.assign(at_plant=pd.Series(dtype=bool)), sources
    # at the plant: at our plant point, or at the plant's location as the source reports it
    for c in REPORTED_PLANT:
        truth[c] = pd.to_numeric(truth[c], errors="coerce")
    reported = truth["plant_lon"].notna() & truth["plant_lat"].notna()
    truth["reported_plant_m"] = np.nan
    truth.loc[reported, "reported_plant_m"] = GEOD.inv(
        truth.loc[reported, "plant_lon"].to_numpy(float), truth.loc[reported, "plant_lat"].to_numpy(float),
        truth.loc[reported, "lon"].to_numpy(float), truth.loc[reported, "lat"].to_numpy(float),
    )[2]  # fmt: skip
    limit = float(cfg["at_plant_m"])
    truth["at_plant"] = (truth["plant_m"] <= limit) | (truth["reported_plant_m"] <= limit)
    logger.info("real outfalls: %d of %d plants (%s); %d outfalls at the plant's own location, %d farther than "
                "%g km left out", truth["plant"].nunique(), len(points),
                truth.groupby("source")["plant"].nunique().to_dict(), int(truth["at_plant"].sum()), int(far.sum()),
                cfg["max_outfall_km"])  # fmt: skip
    on_river = truth["kind"].isin([FRESHWATER, ESTUARY]) | truth["kind"].isna()
    snap = nearest_reaches(truth["lon"].where(on_river), truth["lat"].where(on_river), cfg["snap_m"], cfg)
    truth["true_reach"] = snap["reach"].to_numpy()
    return truth, sources


def run(cfg, release_cfg):
    path, layer = release_cfg["paths"]["release_filepath"], release_cfg["layers"]["points"]
    dcfg = cfg["dilution"]
    points = gpd.read_file(path, layer=layer, engine="pyogrio",
                           columns=["WASTE_ID", "ISO_2", "uwwCode", "SOURCE_DS", "SOURCE_ID", "HW_WASTE_ID",
                                    dcfg["size_column"], dcfg["category_column"], dcfg["footprint_area_column"]])  # fmt: skip
    points = points.to_crs(4326)
    truth, sources = linked_truth(points, cfg)
    out = cfg["paths"]["output_dir"]
    os.makedirs(out, exist_ok=True)
    if not sources["plants_linked"].sum():
        write_sources(sources, out)
        raise RuntimeError(f"no real outfall linked to a plant within max_outfall_km; see {out}/sources.csv")

    subset = points.loc[np.unique(truth["plant"])]
    table = dis.reach_table(cfg["discharge"])
    radii = {r: ours(subset.geometry, cfg, r) for r in cfg["radii_km"]}
    found = [measure(f"radius_{r:g}km", cand, truth, table, cfg) for r, cand in radii.items()]
    hw, hw_line = hydrowaste(subset, cfg)
    if hw is not None:
        found.append(measure("hydrowaste", hw, truth, table, cfg))
    near = nearest(subset, cfg)
    found.append(measure("nearest_reach", near, truth, table, cfg))
    first = radii[0] if 0 in radii else ours(subset.geometry, cfg, 0)
    found.append(measure("mixed", mixed(first, near), truth, table, cfg))
    option3, option3_columns, lakes_line = dilution(subset, cfg)
    found.append(measure("dilution", option3, truth, table, cfg))
    people = pd.to_numeric(subset[dcfg["size_column"]], errors="coerce")
    for name, cand in large_plants(subset, option3, people, radii, cfg).items():
        found.append(measure(name, cand, truth, table, cfg))
    extra = pd.DataFrame([hw_line, lakes_line]).assign(too_far=0, plants_linked=0)
    sources = pd.concat([sources, extra], ignore_index=True)
    write_sources(sources, out)
    plants = pd.concat(found, ignore_index=True)
    plants["people"] = plants["plant"].map(people)
    for name, column in (("dilution_code", "DIL_CODE"), ("dilution_df", "DIL_DF"), ("dilution_df_low", "DIL_DF_LOW"),
                         ("dilution_flow", "DIL_FLOW")):  # fmt: skip
        plants[name] = plants["plant"].map(option3_columns[column])
    from . import outfall

    destination = pd.Series(outfall.modelled_destination(first["type"].astype(str), first["check"].astype(str)),
                            index=first.index)  # fmt: skip
    plants["modelled_destination"] = plants["plant"].map(destination)
    plants, flow_table = point_flows(plants, table, cfg)
    summary = summarize(plants, cfg)
    canals = canal_check(truth, points, first, cfg)
    destinations = destination_check(truth, first, points, cfg)
    with atomic_output(os.path.join(out, "plants.csv")) as tmp:
        plants.to_csv(tmp, index=False)
    with atomic_output(os.path.join(out, "summary.csv")) as tmp:
        summary.to_csv(tmp, index=False)
    for name, df in (("flows", flow_table), ("canal_check", canals), ("destination_check", destinations)):
        with atomic_output(os.path.join(out, f"{name}.csv")) as tmp:
            df.to_csv(tmp, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        for group in ("all", "head to head with HydroWASTE"):
            print(
                f"\n== {group}\n{summary[summary['group'] == group].drop(columns=['group', 'value']).to_string(index=False)}"
            )
        print(
            f"\n== water body type\n{summary[summary['group'] == 'water body type'].drop(columns='group').to_string(index=False)}"
        )
        print(
            f"\n== option 3 code\n{summary[summary['group'] == 'option 3 code'].drop(columns='group').to_string(index=False)}"
        )
        print(
            f"\n== river flow at the real outfalls: WaterGAP 3 at 90 m vs HydroRIVERS\n{flow_table.to_string(index=False)}"
        )
        print(f"\n== canal flag against the real outfalls on canals\n{canals.to_string(index=False)}")
        print(f"\n== where the wastewater goes: reported against modelled\n{destinations.to_string(index=False)}")
        print(f"\n== sources\n{sources.to_string(index=False)}")
    print(f"\nwritten: {out}/plants.csv, summary.csv, flows.csv, canal_check.csv, destination_check.csv, sources.csv")
    return plants, summary, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch", "run"])
    args = parser.parse_args()
    cfg = load_config(script_name="discharge_validation")
    if args.command == "fetch":
        fetch(cfg)
        return
    cfg["discharge"] = load_config(script_name="discharge")
    cfg["dilution"] = load_config(script_name="discharge_dilution") | {
        "discharge": cfg["discharge"], "river_flow": load_config(script_name="river_flow")
    }  # fmt: skip
    cfg["outfall"], cfg["canals"] = load_config(script_name="outfall"), load_config(script_name="osm_canals")
    run(cfg, load_config(script_name="release_export"))


if __name__ == "__main__":
    configure_logging()
    main()
