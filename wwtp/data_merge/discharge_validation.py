"""The discharge locations of the release against real, reported outfalls (stage discharge_validation).

Settings: config.yaml, section ``discharge_validation`` (and ``discharge`` for the tracing). Command:
``python -m wwtp.data_merge.discharge_validation``; Snakemake: ``snakemake discharge_validation --config
run_once=discharge_validation``.

Real outfalls (the truth):

- EU / EEA (and the UK from the older call): the UWWTD discharge points of the EEA (``uwwtd_services``, newest
  first; CC BY 4.0), linked to our plants by ``uwwCode``; ``dcpWaterBodyType`` tells what they discharge into:
  FW freshwater, CW coastal water, ES estuary, LF / LC on land. Downloaded once into ``paths.uwwtd_points``.
- Canada: the WSER identification file of national_data (``paths.wser``), linked by the facility ID (our
  plants with SOURCE_DS CA_WSER); the discharge-point columns are found by ``wser_lat_pattern`` /
  ``wser_lon_pattern``. When the file or the columns are missing, its columns are logged and Canada is left out.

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

Measures per plant and candidate, against the plant's outfall nearest to the candidate's point:
``dist_km`` (candidate point to the real outfall), ``type_ok`` (river for FW, sea for CW; ES and land not scored),
``same_reach``, ``relation`` (same reach / ours upstream / ours downstream / other river / ours none, along
HydroRIVERS), ``flow_log10`` (|log10| of the candidate reach's mean discharge over the real reach's). Summaries for
all plants, per water body type, per country and for the plants HydroWASTE has an outfall for (head to head).

Writes ``paths.output_dir``/plants.csv (one row per plant and candidate) and summary.csv; prints the summary of
all plants.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from pyproj import Geod
from shapely.ops import nearest_points

from ..starter import load_config
from ..utils import atomic_output, configure_logging, default_cpu_workers, requests_session_with_retries, run_with_retry
from . import discharge as dis

logger = logging.getLogger(__name__)
GEOD = Geod(ellps="WGS84")
# UWWTD dcpWaterBodyType (EIONET data dictionary): what the outfall discharges into
FRESHWATER, COASTAL, ESTUARY = "FW", "CW", "ES"
TRUTH_COLUMNS = ["source", "key", "outfall", "lon", "lat", "kind"]
# the plant's own location as the truth source reports it (UWWTD), to tell outfalls reported at the plant
REPORTED_PLANT = ["plant_lon", "plant_lat"]


# --------------------------------------------------------------------------- #
# Real outfalls                                                               #
# --------------------------------------------------------------------------- #
def features(session, url, fields, cfg):
    """Every feature of an ArcGIS layer: (attributes, longitude, latitude), page by page (EPSG:4326 geometry)."""
    offset = 0
    while True:
        params = {"where": "1=1", "outFields": fields, "returnGeometry": "true", "outSR": "4326", "f": "json",
                  "orderByFields": "OBJECTID", "resultOffset": str(offset),
                  "resultRecordCount": str(int(cfg["page_size"]))}  # fmt: skip
        response = session.get(f"{url}/query", params=params, timeout=int(cfg["request_timeout_seconds"]))
        response.raise_for_status()
        page = response.json()
        if "error" in page:
            raise RuntimeError(f"{url}: {page['error']}")
        for feature in page["features"]:
            g = feature["geometry"] if "geometry" in feature else None
            yield feature["attributes"], (g["x"] if g else None), (g["y"] if g else None)
        offset += len(page["features"])
        if not page["features"] or not ("exceededTransferLimit" in page and page["exceededTransferLimit"]):
            break


def fetch_uwwtd(cfg):
    """UWWTD discharge points, from ``paths.uwwtd_points`` or (first time) the EEA services, newest first (a
    plant code found in a newer call is not taken from an older one), with the reported plant location
    (``uwwtd_plant_services``: plant_lon, plant_lat) to tell outfalls reported at the plant itself."""
    path = cfg["paths"]["uwwtd_points"]
    if os.path.exists(path):
        return pd.read_csv(path, dtype={"key": str, "outfall": str, "kind": str})
    session, parts, codes = requests_session_with_retries(), [], set()
    for url in cfg["uwwtd_services"]:
        rows = []
        for a, x, y in features(session, url, "uwwCode,dcpCode,dcpWaterBodyType,dcpLatitude,dcpLongitude", cfg):
            lon, lat = (x, y) if x is not None else (a["dcpLongitude"], a["dcpLatitude"])
            rows.append({"source": "UWWTD", "key": a["uwwCode"], "outfall": a["dcpCode"], "lon": lon, "lat": lat,
                         "kind": a["dcpWaterBodyType"]})  # fmt: skip
        part = pd.DataFrame(rows, columns=TRUTH_COLUMNS)
        part = part[~part["key"].isin(codes)]
        codes |= set(part["key"].dropna())
        logger.info("%s: %d discharge points (%d new plant codes)", url, len(part), part["key"].nunique())
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    plants = {}
    for url in cfg["uwwtd_plant_services"]:
        for a, x, y in features(session, url, "uwwCode,uwwLatitude,uwwLongitude", cfg):
            if a["uwwCode"] not in plants:
                plants[a["uwwCode"]] = (x, y) if x is not None else (a["uwwLongitude"], a["uwwLatitude"])
    located = pd.DataFrame.from_dict(plants, orient="index", columns=REPORTED_PLANT)
    out = out.join(located, on="key")
    with atomic_output(path) as tmp:
        out.to_csv(tmp, index=False)
    return out


def load_wser(cfg):
    """Canada's WSER discharge points by facility ID; empty (columns logged) when the file or columns are missing."""
    path = cfg["paths"]["wser"]
    if not os.path.exists(path):
        logger.warning("Canada left out: %s not there (national_data fetch)", path)
        return pd.DataFrame(columns=TRUTH_COLUMNS)
    df = pd.read_csv(path, dtype=str, encoding=cfg["wser_encoding"])
    lat = [c for c in df.columns if re.search(cfg["wser_lat_pattern"], c)]
    lon = [c for c in df.columns if re.search(cfg["wser_lon_pattern"], c)]
    if len(lat) != 1 or len(lon) != 1 or cfg["wser_id_column"] not in df.columns:
        logger.warning("Canada left out: no single discharge-point latitude / longitude column in %s; columns: %s",
                       path, list(df.columns))  # fmt: skip
        return pd.DataFrame(columns=TRUTH_COLUMNS)
    out = pd.DataFrame({"source": "CA_WSER", "key": df[cfg["wser_id_column"]].str.strip(), "outfall": None,
                        "lon": pd.to_numeric(df[lon[0]], errors="coerce"),
                        "lat": pd.to_numeric(df[lat[0]], errors="coerce"), "kind": None})  # fmt: skip
    out = out.dropna(subset=["key", "lon", "lat"]).drop_duplicates(["key", "lon", "lat"])
    logger.info("Canada: %d discharge points of %d facilities (%s, %s)", len(out), out["key"].nunique(), lat[0], lon[0])
    return out[TRUTH_COLUMNS].assign(plant_lon=np.nan, plant_lat=np.nan)


def plant_keys(points):
    """The key that links a plant to a truth source: (source, key) per plant."""
    uww = points["uwwCode"].astype(object).where(points["uwwCode"].notna(), None)
    wser = points["SOURCE_ID"].where(points["SOURCE_DS"].astype(str) == "CA_WSER")
    keys = pd.concat([
        pd.DataFrame({"plant": points.index, "source": "UWWTD", "key": uww.astype(str).str.strip()})[uww.notna()],
        pd.DataFrame({"plant": points.index, "source": "CA_WSER", "key": wser.astype(str).str.strip()})[wser.notna()],
    ])  # fmt: skip
    return keys[keys["key"].ne("") & keys["key"].ne("nan")]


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
    """Our method with the larger-river radius ``radius_km``: reach, point and type per plant."""
    dcfg = {**cfg["discharge"], "larger_river_radius_km": float(radius_km)}
    found = dis.assign(points, dcfg)
    river = found["LARGE_HYRIV_ID"].notna()
    return pd.DataFrame({
        "reach": found["LARGE_HYRIV_ID"],
        "lon": found["LARGE_LON"].where(river, found["FIRST_LON"]),
        "lat": found["LARGE_LAT"].where(river, found["FIRST_LAT"]),
        "type": found["DIS_TYPE"],
    }, index=points.index)  # fmt: skip


def hydrowaste(points, cfg):
    """HydroWASTE's outfall of each plant's HydroWASTE record (none where the plant has none); None when the
    HydroWASTE file is not there (the candidate is left out)."""
    if not os.path.exists(cfg["paths"]["hydrowaste"]):
        logger.warning("HydroWASTE left out: %s not there", cfg["paths"]["hydrowaste"])
        return None
    hw = pd.read_csv(cfg["paths"]["hydrowaste"], encoding=cfg["hydrowaste_encoding"],
                     usecols=["WASTE_ID", "LAT_OUT", "LON_OUT", "HYRIV_ID", "COAST_10KM"])  # fmt: skip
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
    keep = ["candidate", "plant", "WASTE_ID", "ISO_2", "source", "key", "outfall", "kind", "at_plant", "lon", "lat",
            "true_reach", "reach", "type", "lon_cand", "lat_cand", "dist_km", "type_ok", "same_reach", "relation",
            "flow_log10"]  # fmt: skip
    return rows[keep]


def flows(reaches, table):
    ids = dis.reach_ids(np.asarray(reaches, dtype=object))
    rows = dis.reach_rows(table, np.nan_to_num(ids, nan=-1).astype("int64"))
    return np.where((rows >= 0) & ~np.isnan(ids), table["dis"][np.maximum(rows, 0)], np.nan)


def summarize(plants, cfg):
    """Shares and medians per candidate and group (all, water body type, country, head to head with HydroWASTE)."""
    factor = np.log10(float(cfg["flow_factor"]))
    hw = plants[(plants["candidate"] == "hydrowaste") & (plants["type"] != dis.NONE)]["plant"]
    groups = [("all", "all", plants), ("head to head with HydroWASTE", "all", plants[plants["plant"].isin(hw)])]
    groups += [("water body type", k, g) for k, g in plants.groupby(plants["kind"].astype(str))]
    groups += [("country", k, g) for k, g in plants.groupby(plants["ISO_2"].astype(str))]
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
            }  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
def run(cfg, release_cfg):
    path, layer = release_cfg["paths"]["release_filepath"], release_cfg["layers"]["points"]
    points = gpd.read_file(path, layer=layer, engine="pyogrio",
                           columns=["WASTE_ID", "ISO_2", "uwwCode", "SOURCE_DS", "SOURCE_ID", "HW_WASTE_ID"])  # fmt: skip
    points = points.to_crs(4326)
    truth = pd.concat([fetch_uwwtd(cfg), load_wser(cfg)], ignore_index=True)
    truth = truth.dropna(subset=["key", "lon", "lat"])
    truth["key"] = truth["key"].astype(str).str.strip()
    truth = plant_keys(points).merge(truth, on=["source", "key"])
    truth["WASTE_ID"] = points["WASTE_ID"].to_numpy()[truth["plant"].to_numpy()]
    truth["ISO_2"] = points["ISO_2"].to_numpy()[truth["plant"].to_numpy()]
    plant_xy = points.geometry.iloc[truth["plant"].to_numpy()]
    truth["plant_m"] = GEOD.inv(
        plant_xy.x.to_numpy(), plant_xy.y.to_numpy(), truth["lon"].to_numpy(), truth["lat"].to_numpy()
    )[2]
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
    logger.info("real outfalls: %d of %d plants (%s); %d outfalls at the plant's own location",
                truth["plant"].nunique(), len(points), truth.groupby("source")["plant"].nunique().to_dict(),
                int(truth["at_plant"].sum()))  # fmt: skip
    on_river = truth["kind"].isin([FRESHWATER, ESTUARY]) | truth["kind"].isna()
    snap = nearest_reaches(truth["lon"].where(on_river), truth["lat"].where(on_river), cfg["snap_m"], cfg)
    truth["true_reach"] = snap["reach"].to_numpy()

    subset = points.loc[np.unique(truth["plant"])]
    table = dis.reach_table(cfg["discharge"])
    found = [measure(f"radius_{r:g}km", ours(subset.geometry, cfg, r), truth, table, cfg) for r in cfg["radii_km"]]
    hw = hydrowaste(subset, cfg)
    if hw is not None:
        found.append(measure("hydrowaste", hw, truth, table, cfg))
    found.append(measure("nearest_reach", nearest(subset, cfg), truth, table, cfg))
    plants = pd.concat(found, ignore_index=True)
    summary = summarize(plants, cfg)
    out = cfg["paths"]["output_dir"]
    os.makedirs(out, exist_ok=True)
    with atomic_output(os.path.join(out, "plants.csv")) as tmp:
        plants.to_csv(tmp, index=False)
    with atomic_output(os.path.join(out, "summary.csv")) as tmp:
        summary.to_csv(tmp, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        for group in ("all", "head to head with HydroWASTE"):
            print(
                f"\n== {group}\n{summary[summary['group'] == group].drop(columns=['group', 'value']).to_string(index=False)}"
            )
        print(
            f"\n== water body type\n{summary[summary['group'] == 'water body type'].drop(columns='group').to_string(index=False)}"
        )
    print(f"\nwritten: {out}/plants.csv, {out}/summary.csv")
    return plants, summary


def main():
    cfg = load_config(script_name="discharge_validation")
    cfg["discharge"] = load_config(script_name="discharge")
    run(cfg, load_config(script_name="release_export"))


if __name__ == "__main__":
    configure_logging()
    main()
