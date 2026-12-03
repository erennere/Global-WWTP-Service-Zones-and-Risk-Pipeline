"""WaterGAP 2.2 against WaterGAP 3 on every river in WaterGAP 3's area (stage flow_comparison).

Settings: config.yaml, section ``flow_comparison`` (river_flow, discharge_dilution and discharge for the flows).
Commands (``python -m wwtp.data_merge.flow_comparison <command>``)::

    fetch   RiverATLAS v1.0 (the first of ``riveratlas_urls`` that answers) into ``paths.riveratlas_zip``;
            needs internet: the Snakemake rule riveratlas is a local rule (login node). A failure is logged;
            the comparison then has no lowest month and no aridity for WaterGAP 2.2.
    run     the comparison (rule flow_comparison, after discharge_validation).

WaterGAP 2.2 as the HydroSHEDS team downscaled it (15 arc-seconds; 1971-2000, natural flow): HydroRIVERS
DIS_AV_CMS (mean) and RiverATLAS dis_m3_pmn (the lowest of the 12 long-term monthly means: the definition of our
lowest month). WaterGAP 3: river_flow at 90 m (2015-2024).

Three comparisons (ratio WaterGAP 3 / WaterGAP 2.2):

- ``product``: at the pour point of every HydroRIVERS reach whose pour point lies in a WaterGAP 3 cell, on its 90 m
  cell (discharge_dilution.snap with the reach's UPLAND_SKM): river_flow's mean and lowest month against the
  reach's DIS_AV_CMS and dis_m3_pmn. What a user of our flows sees.
- ``models``: at every kept pin (the exit of a 5 arc-minute cell; each once, in its own block): WaterGAP 3's own
  value of the cell against HydroRIVERS on the same cell (DIS_AV_CMS / UPLAND_SKM of the nearest reach x upstream
  area; dis_m3_pmn alike). No downscaling of WaterGAP 3 in between: the models (and periods) alone.
- ``method``: our pins with WaterGAP 2.2's flow (HydroRIVERS on the pin cells) against HydroRIVERS at the reaches
  not on a pin: whether our way of spreading the water gives what the HydroSHEDS team's gives for the same model.

Groups: all, river size (DIS_AV_CMS, ``size_breaks``), country (paths.overture), aridity (RiverATLAS ari_ix_cav,
global aridity index x 100, ``aridity_breaks``), where the flow comes from (river_flow's flag). Measures: pairs with
both flows above 0, median ratio, share within x1.5 and x2, Spearman rank correlation. Plants: the share with a
dilution factor below ``df_threshold`` at their real outfalls (discharge_validation's plants.csv) with either
model, mean and lowest month.

Writes ``paths.output_dir``/flow_comparison.csv, flow_comparison_plants.csv and flow_comparison_reaches.gpkg (the
pour points with both models' flows, for maps); prints the tables.
"""

from __future__ import annotations

import argparse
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
import shapely
from scipy.stats import spearmanr

from ..starter import load_config
from ..utils import atomic_output, configure_logging, default_cpu_workers, requests_session_with_retries, run_with_retry
from . import discharge as dis
from . import discharge_dilution as dil
from . import river_flow as rf

logger = logging.getLogger(__name__)

RIVERATLAS_COLUMNS = ["HYRIV_ID", "dis_m3_pyr", "dis_m3_pmn", "ari_ix_cav"]
REACH_COLUMNS = ["HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS"]
PRODUCT, MODELS, METHOD = "product", "models", "method"
MEAN, LOW = "mean", "lowest month"

# Set before the worker processes start (fork): dis_m3_pmn by reach table row (NaN where not known); and
# dis_m3_pmn / dis_m3_pyr by HYRIV_ID (float keys) for the plants
_LOW, _REACH_LOW_SHARE = None, None


# --------------------------------------------------------------------------- #
# RiverATLAS                                                                  #
# --------------------------------------------------------------------------- #
def fetch(cfg):
    """RiverATLAS into ``paths.riveratlas_zip`` (kept when there); the first URL that answers. Never raises."""
    target = cfg["paths"]["riveratlas_zip"]
    if os.path.exists(target) and os.path.getsize(target) > 0:
        logger.info("RiverATLAS already there: %s", target)
        return target
    os.makedirs(os.path.dirname(target), exist_ok=True)
    session = requests_session_with_retries()
    session.headers.update({"User-Agent": cfg["user_agent"]})
    timeout = (int(cfg["connect_timeout_seconds"]), int(cfg["request_timeout_seconds"]))
    for url in cfg["riveratlas_urls"]:
        try:
            with atomic_output(target) as tmp:
                with session.get(url, timeout=timeout, stream=True) as response:
                    response.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in response.iter_content(chunk_size=1 << 22):
                            fh.write(chunk)
                if not zipfile.is_zipfile(tmp):
                    with open(tmp, "rb") as fh:
                        head = fh.read(300)
                    raise ValueError(f"not a zip file: {response.status_code}, "
                                     f"{response.headers.get('Content-Type')}, {os.path.getsize(tmp)} bytes, "
                                     f"{response.url}: {head!r}")  # fmt: skip
            logger.info("RiverATLAS from %s: %d MB", url, os.path.getsize(target) // 2**20)
            return target
        except Exception as err:
            logger.warning("RiverATLAS not downloaded from %s: %s: %s", url, type(err).__name__, str(err)[:300])
    logger.warning("RiverATLAS not there: the comparison has no lowest month and no aridity for WaterGAP 2.2")
    return None


def riveratlas(cfg):
    """RiverATLAS attributes (RIVERATLAS_COLUMNS) of every shapefile in the zip, by HYRIV_ID; None without it."""
    path = cfg["paths"]["riveratlas_zip"]
    if not os.path.exists(path):
        logger.warning("RiverATLAS not there (%s): mean flow only", path)
        return None
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if re.search(r"RiverATLAS_v10_\w+\.shp$", m)]
    if not members:
        raise ValueError(f"{path}: no RiverATLAS_v10_<region>.shp in the zip")
    parts = [pyogrio.read_dataframe(f"/vsizip/{path}/{m}", columns=RIVERATLAS_COLUMNS, read_geometry=False)
             for m in members]  # fmt: skip
    table = pd.concat(parts, ignore_index=True).drop_duplicates("HYRIV_ID")
    logger.info("RiverATLAS: %d reaches from %d files", len(table), len(members))
    return table.astype({"HYRIV_ID": "int64"}).set_index("HYRIV_ID")


# --------------------------------------------------------------------------- #
# Pour points                                                                 #
# --------------------------------------------------------------------------- #
def pour_points(rivers):
    """The downstream end of every reach: the end of its line nearer to the reach it flows into (the last point
    where there is none)."""
    coords, index = shapely.get_coordinates(rivers.geometry.to_numpy(), return_index=True)
    first = np.unique(index, return_index=True)[1]
    last = np.r_[first[1:] - 1, len(index) - 1]
    head, tail = shapely.points(coords[first]), shapely.points(coords[last])
    where = pd.Series(np.arange(len(rivers)), index=rivers["HYRIV_ID"].to_numpy())
    nxt = where.reindex(rivers["NEXT_DOWN"].to_numpy()).to_numpy()
    has = ~np.isnan(nxt)
    use_head = np.zeros(len(rivers), bool)
    if has.any():
        down = rivers.geometry.to_numpy()[nxt[has].astype(int)]
        use_head[has] = shapely.distance(head[has], down) < shapely.distance(tail[has], down)
    return np.where(use_head, coords[first][:, 0], coords[last][:, 0]), np.where(
        use_head, coords[first][:, 1], coords[last][:, 1]
    )


def reach_ends(dcfg, wg):
    """HydroRIVERS reaches whose pour point lies in a WaterGAP 3 cell: their columns and pour points."""
    west, north = wg["c0"] / rf.CELLS_PER_DEGREE_5M - 180, 90 - wg["r0"] / rf.CELLS_PER_DEGREE_5M
    east = west + wg["grid"].shape[1] / rf.CELLS_PER_DEGREE_5M
    south = north - wg["grid"].shape[0] / rf.CELLS_PER_DEGREE_5M
    rivers = pyogrio.read_dataframe(dcfg["paths"]["rivers"], bbox=(west, south, east, north), columns=REACH_COLUMNS)
    rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty].reset_index(drop=True)
    lon, lat = pour_points(rivers)
    r = np.floor((90 - lat) * rf.CELLS_PER_DEGREE_5M).astype(np.int64) - wg["r0"]
    c = np.floor((lon + 180) * rf.CELLS_PER_DEGREE_5M).astype(np.int64) - wg["c0"]
    inside = (r >= 0) & (r < wg["grid"].shape[0]) & (c >= 0) & (c < wg["grid"].shape[1])
    inside[inside] = wg["grid"][r[inside], c[inside]] >= 0
    out = pd.DataFrame({"HYRIV_ID": rivers["HYRIV_ID"].astype("int64"), "upland": rivers["UPLAND_SKM"].astype(float),
                        "hr_mean": rivers["DIS_AV_CMS"].astype(float), "lon": lon, "lat": lat})[inside]  # fmt: skip
    logger.info("%d reaches with their pour point in WaterGAP 3's area (of %d read)", len(out), len(rivers))
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# One block                                                                   #
# --------------------------------------------------------------------------- #
def block(lon, lat, upland, key, cfg):
    """Flows at the pour points of one block and the block's kept pins; (reaches, pins) DataFrames."""
    fr = dil.frame(lon, lat, cfg)
    n = len(lon)
    out = {c: np.full(n, np.nan) for c in ("wg3_mean", "wg3_low", "method_mean", "hr_here", "hr_low_here")}
    out |= {"flow": np.full(n, None, dtype=object), "at_pin": np.zeros(n, bool)}
    grid = dil.grid_3s(fr, cfg)
    empty_pins = pd.DataFrame(columns=["lon", "lat", "wg3_mean", "wg3_low", "hr_here", "hr_low_here", "flow"])
    if grid is None:  # no 3 arc-second data (north of 60°N without tiles)
        return pd.DataFrame(out), empty_pins
    engine, res, f = grid["engine"], grid["res"], dis.FACTOR
    low15 = dil.specific_discharge(fr["w15"], fr["h15"], fr["west"], fr["north"], fr["rivers"], fr["rows"], _LOW)
    hr_low = np.repeat(np.repeat(low15, f, axis=0), f, axis=1).astype("float32") * grid["snap_upa"]
    method = rf.flow_window(grid["dirs"], grid["snap_upa"], fr["west"], fr["north"], res, dil._WG, grid["fallback"],
                            grid["open_sources"], cfg["river_flow"], pin_q=grid["hydrorivers"])  # fmt: skip
    pinned = np.zeros(grid["dirs"].size, bool)
    pinned[engine["pin_cells"]] = True
    r = np.floor((fr["north"] - lat) / res).astype(int)
    c = np.floor((lon - fr["west"]) / res).astype(int)
    for i in range(n):
        cell = dil.snap(grid, r[i], c[i], lat[i], np.array([upland[i], upland[i]]), cfg)
        if cell is None:
            continue
        out["wg3_mean"][i], out["wg3_low"][i] = grid["q"][cell], grid["low"][cell]
        out["method_mean"][i] = method["mean"][cell]
        out["hr_here"][i], out["hr_low_here"][i] = grid["hydrorivers"][cell], hr_low[cell]
        out["flow"][i] = rf.FLAGS[int(grid["flag"][cell])]
        out["at_pin"][i] = pinned[cell[0] * grid["dirs"].shape[1] + cell[1]]
    # the kept pins of the block's own square (each pin once over all blocks)
    width = grid["dirs"].shape[1]
    pr, pc = np.divmod(engine["pin_cells"], width)
    plon, plat = fr["west"] + (pc + 0.5) * res, fr["north"] - (pr + 0.5) * res
    size = float(cfg["block_deg"])
    own = (np.floor(plon / size) == key[0]) & (np.floor(plat / size) == key[1])
    cells = engine["pin_cells"][own]
    pins = pd.DataFrame({"lon": plon[own], "lat": plat[own], "wg3_mean": engine["pin_mean"][own],
                         "wg3_low": engine["pin_low"][own], "hr_here": grid["hydrorivers"].ravel()[cells],
                         "hr_low_here": hr_low.ravel()[cells],
                         "flow": [rf.FLAGS[int(k)] for k in grid["flag"].ravel()[cells]]})  # fmt: skip
    return pd.DataFrame(out), pins


def block_safe(lon, lat, upland, key, cfg):
    try:
        return block(lon, lat, upland, key, cfg)
    except Exception:
        logger.exception("flow comparison: block %s failed", key)
        return None


# --------------------------------------------------------------------------- #
# Tables                                                                      #
# --------------------------------------------------------------------------- #
def classes(values, breaks):
    labels = [f"<{breaks[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(breaks[:-1], breaks[1:])] + [f">={breaks[-1]:g}"]
    return pd.cut(values, [-np.inf, *breaks, np.inf], labels=labels, right=False).astype(str)


def measures(new, old):
    """n, median ratio, within x1.5 and x2, Spearman rank correlation of the pairs with both above 0."""
    ok = np.isfinite(new) & np.isfinite(old) & (new > 0) & (old > 0)
    n = int(ok.sum())
    if not n:
        return {"n": 0}
    lr = np.abs(np.log10(new[ok] / old[ok]))
    rho = spearmanr(new[ok], old[ok]).statistic if n > 2 else np.nan
    return {"n": n, "median_ratio": float(np.median(new[ok] / old[ok])), "within_x1.5": float((lr <= np.log10(1.5)).mean()),
            "within_x2": float((lr <= np.log10(2)).mean()), "spearman": float(rho)}  # fmt: skip


def table(reaches, pins, cfg):
    rows = []
    pairs = [(PRODUCT, MEAN, reaches, "wg3_mean", "hr_mean"), (PRODUCT, LOW, reaches, "wg3_low", "hr_low"),
             (MODELS, MEAN, pins, "wg3_mean", "hr_here"), (MODELS, LOW, pins, "wg3_low", "hr_low_here"),
             (METHOD, MEAN, reaches[~reaches["at_pin"]], "method_mean", "hr_mean")]  # fmt: skip
    for comparison, statistic, df, new, old in pairs:
        groups = [("all", "all", df)]
        for column in ("size", "country", "aridity", "flow"):
            if column in df:
                groups += [(column, k, g) for k, g in df.groupby(df[column].astype(str))]
        for group, value, g in groups:
            m = measures(g[new].to_numpy(float), g[old].to_numpy(float))
            if m["n"]:
                rows.append({"comparison": comparison, "statistic": statistic, "group": group, "value": value} | m)
    return pd.DataFrame(rows)


def plant_dilution(cfg):
    """Share of plants with a dilution factor below ``df_threshold`` at their real river outfalls (in WaterGAP 3's
    area), with WaterGAP 2.2 (HydroRIVERS on the same cell; lowest month: x dis_m3_pmn / DIS_AV_CMS of its reach)
    and WaterGAP 3, by country. The effluent: option 3's (DIL_W = Q / (DF - 1) at its outfall)."""
    path = cfg["paths"]["validation_plants"]
    cols = ["candidate", "plant", "ISO_2", "kind", "at_plant", "true_reach", "q_wg3_true", "low_wg3_true",
            "q_hr_true", "wg3_flow_true", "q_wg3_cand", "dilution_df"]  # fmt: skip
    p = pd.read_csv(path, usecols=cols, low_memory=False)
    d = p[(p["candidate"] == "dilution") & (p["dilution_df"] > 1) & (p["q_wg3_cand"] > 0)].drop_duplicates("plant")
    w = (d["q_wg3_cand"] / (d["dilution_df"] - 1)).rename("w")
    real = p[(p["candidate"] == "radius_0km") & p["kind"].isin(["FW", "ES"]) & ~p["at_plant"].astype(bool)]
    real = real[real["wg3_flow_true"] == rf.FLAGS[rf.WG3]].drop_duplicates("plant")
    real = real.merge(pd.concat([d["plant"], w], axis=1), on="plant")
    low_share = real["true_reach"].map(_REACH_LOW_SHARE) if _REACH_LOW_SHARE is not None else np.nan
    flows = {("WaterGAP 2.2", MEAN): real["q_hr_true"], ("WaterGAP 2.2", LOW): real["q_hr_true"] * low_share,
             ("WaterGAP 3", MEAN): real["q_wg3_true"], ("WaterGAP 3", LOW): real["low_wg3_true"]}  # fmt: skip
    limit = float(cfg["df_threshold"])
    rows = []
    for (model, statistic), q in flows.items():
        df = (q + real["w"]) / real["w"]
        for value, g in [("all", df)] + list(df.groupby(real["ISO_2"].astype(str))):
            g = g.dropna()
            if len(g):
                rows.append({"model": model, "statistic": statistic, "country": value, "plants": len(g),
                             f"share_df_below_{limit:g}": float((g < limit).mean()), "median_df": float(g.median())})  # fmt: skip
    return pd.DataFrame(rows, columns=["model", "statistic", "country", "plants", f"share_df_below_{limit:g}",
                                       "median_df"])  # fmt: skip


def countries(lon, lat, cfg):
    from ..service_areas.joins import intersects_with_country_db

    pts = gpd.GeoDataFrame({"i": np.arange(len(lon))}, geometry=gpd.points_from_xy(lon, lat), crs=4326)
    joined = intersects_with_country_db(pts, cfg["paths"]["overture"], cfg["country_boundary_column"], "ISO_2")
    iso = joined.drop_duplicates("i").set_index("i")["ISO_2"].reindex(np.arange(len(lon)))
    return iso.fillna("XX").to_numpy(object)


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
def run(cfg):
    global _LOW, _REACH_LOW_SHARE
    dcfg = cfg["dilution"]
    if dcfg["flow_source"] != dil.WATERGAP3:
        raise ValueError("flow_comparison needs discharge_dilution.flow_source watergap3")
    run_cfg = dil.setup(dcfg)
    ra = riveratlas(cfg)
    table_ids = dil._REACHES["id"]
    if ra is not None:
        _LOW = ra["dis_m3_pmn"].reindex(table_ids).to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            share = (ra["dis_m3_pmn"] / ra["dis_m3_pyr"]).replace([np.inf, -np.inf], np.nan)
        _REACH_LOW_SHARE = pd.Series(share.to_numpy(float), index=ra.index.astype(float))
    else:
        _LOW = np.full(len(table_ids), np.nan)
    ends = reach_ends(dcfg["discharge"], dil._WG)
    ends["hr_low"] = ra["dis_m3_pmn"].reindex(ends["HYRIV_ID"]).to_numpy(float) if ra is not None else np.nan
    aridity = (
        ra["ari_ix_cav"].reindex(ends["HYRIV_ID"]).to_numpy(float) if ra is not None else np.full(len(ends), np.nan)
    )
    size = float(cfg["block_deg"])
    keys = pd.DataFrame({"x": np.floor(ends["lon"] / size), "y": np.floor(ends["lat"] / size)})
    positions = {k: g.index.to_numpy() for k, g in keys.groupby(["x", "y"])}
    run_cfg = {**run_cfg, "block_deg": size}
    tasks = {k: (ends["lon"].to_numpy()[pos], ends["lat"].to_numpy()[pos], ends["upland"].to_numpy()[pos], k, run_cfg)
             for k, pos in positions.items()}  # fmt: skip
    logger.info("flow comparison: %d reach ends in %d blocks", len(ends), len(tasks))
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(block_safe, tasks, default_cpu_workers(), "flow comparison", executor_cls=executor)
    parts, pins = [], []
    failed = 0
    for k, result in results.items():
        if result is None:
            failed += 1
            continue
        part, block_pins = result
        parts.append(part.set_index(positions[k]))
        pins.append(block_pins)
    if failed:
        logger.warning("%d of %d blocks failed (logged above); their reaches are left out", failed, len(tasks))
    reaches = ends.join(pd.concat(parts)) if parts else ends
    pins = pd.concat(pins, ignore_index=True) if pins else pd.DataFrame()
    breaks = [float(b) for b in cfg["size_breaks"]]
    reaches["size"] = classes(reaches["hr_mean"], breaks)
    reaches["aridity"] = classes(pd.Series(aridity), [float(b) for b in cfg["aridity_breaks"]])
    reaches.loc[np.isnan(aridity), "aridity"] = "unknown"
    reaches["country"] = countries(reaches["lon"].to_numpy(), reaches["lat"].to_numpy(), cfg)
    if len(pins):
        pins["size"] = classes(pins["hr_here"], breaks)
        pins["country"] = countries(pins["lon"].to_numpy(), pins["lat"].to_numpy(), cfg)
    result = table(reaches, pins, cfg)
    plants = plant_dilution(cfg)
    out = cfg["paths"]["output_dir"]
    os.makedirs(out, exist_ok=True)
    with atomic_output(os.path.join(out, "flow_comparison.csv")) as tmp:
        result.to_csv(tmp, index=False)
    with atomic_output(os.path.join(out, "flow_comparison_plants.csv")) as tmp:
        plants.to_csv(tmp, index=False)
    points = gpd.GeoDataFrame(reaches.drop(columns=["lon", "lat"]),
                              geometry=gpd.points_from_xy(reaches["lon"], reaches["lat"]), crs=4326)  # fmt: skip
    with np.errstate(divide="ignore", invalid="ignore"):
        points["ratio_mean"] = points["wg3_mean"] / points["hr_mean"]
        points["ratio_low"] = points["wg3_low"] / points["hr_low"]
    with atomic_output(os.path.join(out, "flow_comparison_reaches.gpkg")) as tmp:
        pyogrio.write_dataframe(points, tmp, driver="GPKG", layer="reaches")
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        for comparison in (PRODUCT, MODELS, METHOD):
            sub = result[(result["comparison"] == comparison) & result["group"].isin(["all", "size", "aridity"])]
            print(f"\n== {comparison}\n{sub.drop(columns='comparison').to_string(index=False)}")
        print(f"\n== plants\n{plants[plants['country'] == 'all'].to_string(index=False)}")
    print(f"\nwritten: {out}/flow_comparison.csv, flow_comparison_plants.csv, flow_comparison_reaches.gpkg")
    return result, plants


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["fetch", "run"])
    args = parser.parse_args()
    cfg = load_config(script_name="flow_comparison")
    if args.command == "fetch":
        fetch(cfg)
        return
    discharge = load_config(script_name="discharge")
    cfg["dilution"] = load_config(script_name="discharge_dilution") | {
        "discharge": discharge, "river_flow": load_config(script_name="river_flow")
    }  # fmt: skip
    run(cfg)


if __name__ == "__main__":
    configure_logging()
    main()
