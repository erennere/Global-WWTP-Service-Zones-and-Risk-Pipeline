"""Option 3 of the discharge location: where the river is large enough to dilute the plant's effluent.

Settings: config.yaml, section ``discharge_dilution`` (``discharge`` for the HydroSHEDS rasters and HydroRIVERS,
``river_flow`` for the flows). Proposed by Sukanya Randhawa (1 Dec 2026, "WWTP Outfall Assignment:
Implementation Workflow"); compared with the other options by discharge_validation (candidate ``dilution``).

For every plant:

1. Effluent W (m³/s) = plant size (people, ``size_column``) x wastewater per person and day of its country
   x a factor of its type. The per-person rates are the ones HydroWASTE used (Jones et al. 2021): WASTE_DIS /
   POP_SERVED of HydroWASTE's plants whose discharge it estimated (QUAL_WASTE ``hydrowaste_estimated_quality``),
   the median country rate where a country has none, kept within ``per_capita_l_day_range``.
2. The receiving river needs Q >= Q_min = (``df_min`` - 1) x W (dilution factor at least ``df_min``) and an
   upstream area of at least ``min_upstream_km2`` (a real channel).
3. River flow at 90 m (3 arc-seconds), ``flow_source``: watergap3 (section river_flow,
   wwtp/data_merge/river_flow.py: every 5 arc-minute cell's WaterGAP 3 discharge pinned on our river where it
   leaves the cell, the water gained between pins spread over the land between them; mean of the months and
   lowest month; HydroRIVERS outside WaterGAP 3, flagged) or hydrorivers (q of the nearest HydroRIVERS reach,
   DIS_AV_CMS / UPLAND_SKM: WaterGAP 2.2 downscaled by HydroSHEDS, times the cell's upstream area; no low
   flow). The upstream area of a 3 arc-second cell is its flow accumulation (cells) x the cell area at its
   latitude.
4. Heavy industry (``heavy_categories``): a lake, the sea or a river with Q >= ``heavy_q_m3s`` within
   ``heavy_km`` of the plant's footprint (code heavy_adjacent).
5. A qualifying cell (Q >= Q_min, a lake of HydroLAKES of at least ``min_lake_km2``, or the sea) within
   ``bank_km`` of the footprint (code riverbank). The footprint is a disc of the plant's tank area
   (``footprint_area_column``), at least the plant's cell.
6. Otherwise downhill from the footprint cell with the largest upstream area, along the HydroSHEDS flow
   directions, to the first cell with Q >= Q_min (flow_path), a lake or the sea (lake_or_coast), or an inland
   sink (sink), at most the path cap of the plant's size class (``size_breaks``, ``cap_km``); past the cap,
   the last cell (cap_reached: low dilution, not moved to a distant river).
7. North of 60°N (river_flow ``north_from_lat``; blocks whose plants all lie north of it), and where more than
   river_flow's ``tiles_from_missing_share`` of the window's land lacks HydroSHEDS's 3 arc-second data (north of
   60°N, or directions without accumulation: Sweden and Norway south of 60°N, north-west Russia): Hydrography90m
   (downloaded by the rule hydrography90m) or MERIT Hydro tiles at 3 arc-seconds when they are there
   (``paths.north_dir``; upstream areas routed along their directions). Without them, and where the 3
   arc-second data end: the same on
   the 15 arc-second grid, on which HydroRIVERS was drawn: a channel is a cell with a reach, its flow WaterGAP 3
   pinned on the reaches (watergap3) or its DIS_AV_CMS (hydrorivers).

Columns (``OUTPUT_COLUMNS``): DIL_CODE (above, no_data without a start cell, error when the block failed),
DIL_WATER (river, lake, sea, sink, none), DIL_LON / DIL_LAT the outfall, DIL_PATH_KM the path (or the distance
from the footprint for heavy_adjacent / riverbank), DIL_Q / DIL_Q_LOW (m³/s at the outfall, mean and lowest
month; none at a lake or the sea), DIL_UPA (km²), DIL_W (effluent, m³/s), DIL_QMIN, DIL_DF / DIL_DF_LOW = (Q +
W) / W at a river (none at a lake or the sea), DIL_FLOW (where the flow comes from: watergap3, watergap3_open
when water of unknown gain reaches the cell before a pin, hydrorivers), DIL_GRID (3s, hydrography90m, merit
or 15s), DIL_HYRIV_ID (the HydroRIVERS reach nearest to a river or lake outfall within ``reach_snap_m``),
DIL_Q_M01-12 (the 12 monthly means at the outfall, WaterGAP 3 only), DIL_Q_WG22 (HydroRIVERS on the outfall's
cell: WaterGAP 2.2).

Release (``python -m wwtp.data_merge.discharge_dilution release [--dry-run]``, one-time stage dilution_release;
release_export for every new release): RELEASE_COLUMNS (``release_columns``) added to both layers of the release
file, in release_export's column order. They are read at the plant's outfall as discharge places it without any
flow: the first river downhill (FIRST_*), the sea or an inland sink (DIS_TYPE). Q_MEAN, Q_LOW, Q_LOW_MONTH (1-12),
Q_M01-12 (m³/s, WaterGAP 3 2015-2024, on the 90 m cell of the first river's reach; NaN where the flow there is not
WaterGAP 3's: outside its area, Europe so far), Q_SOURCE, Q_GRID, UPA_KM2, Q_WG22 (WaterGAP 2.2 via HydroRIVERS on
the same cell, everywhere), W_M3S (effluent, step 1), DF_MEAN / DF_LOW (WaterGAP 3) and DF_WG22 = (Q_WG22 + W) / W;
none at the sea or an inland sink. Option 3's own outfall stays in discharge_validation (candidate dilution).

Not done: the flag for industrial plants that may discharge to a sewer (needs GHS-SMOD; it moves no outfall).
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage

from ..utils import atomic_output, default_cpu_workers, get_iso_codes, run_with_retry
from . import discharge as dis
from . import river_flow as rf

logger = logging.getLogger(__name__)

MONTH_COLUMNS = [f"DIL_Q_M{m:02d}" for m in range(1, 13)]
OUTPUT_COLUMNS = ["DIL_CODE", "DIL_WATER", "DIL_LON", "DIL_LAT", "DIL_PATH_KM", "DIL_HYRIV_ID", "DIL_Q", "DIL_Q_LOW",
                  *MONTH_COLUMNS, "DIL_Q_WG22", "DIL_UPA", "DIL_W", "DIL_QMIN", "DIL_DF", "DIL_DF_LOW", "DIL_FLOW",
                  "DIL_GRID"]  # fmt: skip
NUMERIC = ["DIL_LON", "DIL_LAT", "DIL_PATH_KM", "DIL_HYRIV_ID", "DIL_Q", "DIL_Q_LOW", *MONTH_COLUMNS, "DIL_Q_WG22",
           "DIL_UPA", "DIL_W", "DIL_QMIN", "DIL_DF", "DIL_DF_LOW"]  # fmt: skip
# The columns added to the release (release_columns): the river flow and the dilution at the plant's outfall, the
# first river downhill (discharge's FIRST_* point; the sea or an inland sink where the downhill path ends there,
# DIS_TYPE). Eren, 3 Dec 2026: the outfall is placed without any flow (as Hanh Nguyen asked: dilution is read at
# the outfall, never used to place it); WaterGAP 3's values NaN where the flow there is not WaterGAP 3's
RELEASE_MONTHS = [f"Q_M{m:02d}" for m in range(1, 13)]
RELEASE_COLUMNS = ["Q_MEAN", "Q_LOW", "Q_LOW_MONTH", *RELEASE_MONTHS, "Q_SOURCE", "Q_GRID", "UPA_KM2", "Q_WG22", "W_M3S",
                   "DF_MEAN", "DF_LOW", "DF_WG22"]  # fmt: skip
# discharge's columns the release columns are read at
OUTFALL_INPUTS = ["FIRST_LON", "FIRST_LAT", "FIRST_HYRIV_ID", "DIS_TYPE"]
# DIL_CODE: how the outfall was found
HEAVY, BANK, FLOW, LAKE_COAST, SINK, CAP, NO_DATA, ERROR = (
    "heavy_adjacent", "riverbank", "flow_path", "lake_or_coast", "sink", "cap_reached", "no_data", "error"
)  # fmt: skip
# DIL_WATER: what it discharges into; the water mask holds 1 for a lake, 2 for the sea
RIVER, LAKE, SEA, INLAND, NONE = "river", "lake", "sea", "sink", "none"
W_LAKE, W_SEA = 1, 2
# Path states (as discharge.walk)
ACTIVE, AT_FLOW, AT_WATER, AT_SINK, AT_CAP, OFF_DATA = 0, 1, 2, 3, 4, 5
WATERGAP3 = "watergap3"  # flow_source

# Set before the worker processes start (fork): rasters, reach table, WaterGAP 3, the 3 arc-second tiles
_GRIDS, _REACHES, _WG, _NORTH = None, None, None, None


# --------------------------------------------------------------------------- #
# Effluent                                                                    #
# --------------------------------------------------------------------------- #
def read_hydrowaste(path, encoding, columns):
    """HydroWASTE's table from its zip (as downloaded) or its CSV."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            member = [m for m in zf.namelist() if m.lower().endswith("hydrowaste_v10.csv")][0]
            with zf.open(member) as fh:
                return pd.read_csv(fh, encoding=encoding, usecols=columns)
    return pd.read_csv(path, encoding=encoding, usecols=columns)


def per_capita_rates(cfg):
    """Wastewater per person and day (L) by ISO_2: the rates HydroWASTE used, the median country elsewhere
    (key None), kept within ``per_capita_l_day_range``."""
    hw = read_hydrowaste(cfg["paths"]["hydrowaste"], cfg["hydrowaste_encoding"],
                         ["CNTRY_ISO", "POP_SERVED", "WASTE_DIS", "QUAL_WASTE"])  # fmt: skip
    hw = hw[(hw["QUAL_WASTE"] == int(cfg["hydrowaste_estimated_quality"])) & (hw["POP_SERVED"] > 0)]
    hw = hw[hw["WASTE_DIS"] > 0]
    rate = (1000 * hw["WASTE_DIS"] / hw["POP_SERVED"]).groupby(hw["CNTRY_ISO"].str.upper()).median()
    alpha_3_to_2 = get_iso_codes()[0]
    rate.index = [alpha_3_to_2[c] if c in alpha_3_to_2 else c for c in rate.index]
    low, high = (float(v) for v in cfg["per_capita_l_day_range"])
    rates = rate.clip(low, high).to_dict()
    rates[None] = float(np.clip(rate.median(), low, high))
    return rates


def plant_inputs(plants, cfg):
    """Per plant: effluent W (m³/s), Q_min, path cap (km), heavy (bool), footprint radius (km)."""
    rates = per_capita_rates(cfg)
    iso2 = plants["ISO_2"].astype(object).where(plants["ISO_2"].notna(), None)
    rate = np.array([rates[c] if c in rates else rates[None] for c in iso2], dtype=float)
    size = pd.to_numeric(plants[cfg["size_column"]], errors="coerce").fillna(0).clip(lower=0).to_numpy(float)
    category = pd.to_numeric(plants[cfg["category_column"]], errors="coerce").to_numpy(float)
    heavy = np.isin(category, [float(c) for c in cfg["heavy_categories"]])
    industrial = np.isin(category, [float(c) for c in cfg["industrial_categories"]])
    factors = cfg["type_factor"]
    factor = np.where(heavy, float(factors["heavy_industrial"]),
                      np.where(industrial, float(factors["industrial"]), float(factors["municipal"])))  # fmt: skip
    w = size * rate / 1000 / 86400 * factor
    breaks, caps = [float(b) for b in cfg["size_breaks"]], [float(c) for c in cfg["cap_km"]]
    cap = np.array(caps)[np.searchsorted(breaks, size, side="right")]
    area = pd.to_numeric(plants[cfg["footprint_area_column"]], errors="coerce").fillna(0).clip(lower=0)
    foot_km = np.sqrt(area.to_numpy(float) / math.pi) / 1000
    return pd.DataFrame({"w": w, "qmin": (float(cfg["df_min"]) - 1) * w, "cap": cap, "heavy": heavy,
                         "foot_km": foot_km}, index=plants.index)  # fmt: skip


# --------------------------------------------------------------------------- #
# Lakes                                                                       #
# --------------------------------------------------------------------------- #
def lakes_file(cfg):
    """HydroLAKES polygons of at least ``min_lake_km2``, as a GeoPackage with a spatial index (written once from
    the downloaded zip); None (logged) when the zip is not there."""
    path, archive = cfg["paths"]["hydrolakes"], cfg["paths"]["hydrolakes_zip"]
    if os.path.exists(path):
        return path
    if not os.path.exists(archive):
        logger.warning("lakes left out of option 3: %s not there (discharge_truth)", archive)
        return None
    with zipfile.ZipFile(archive) as zf:
        member = [m for m in zf.namelist() if m.lower().endswith(".shp")][0]
    lakes = pyogrio.read_dataframe(f"/vsizip/{archive}/{member}", columns=["Hylak_id", "Lake_area"],
                                   where=f"Lake_area >= {float(cfg['min_lake_km2'])}")  # fmt: skip
    with atomic_output(path) as tmp:
        pyogrio.write_dataframe(lakes, tmp, driver="GPKG", layer="lakes")
    logger.info("%d lakes of at least %g km² written to %s", len(lakes), float(cfg["min_lake_km2"]), path)
    return path


# --------------------------------------------------------------------------- #
# Specific discharge                                                          #
# --------------------------------------------------------------------------- #
def specific_discharge(w15, h15, west, north, rivers, rows, values=None):
    """q (m³/s per km²) of the nearest HydroRIVERS reach on the window's 15 arc-second grid: its DIS_AV_CMS, or
    ``values`` (by reach table row), over its UPLAND_SKM."""
    table = _REACHES
    if not len(rows):
        return np.full((h15, w15), np.nan)
    flow = table["dis"][rows] if values is None else values[rows]
    with np.errstate(divide="ignore", invalid="ignore"):
        q_reach = np.where(table["end"][rows] > 0, flow / table["end"][rows], np.nan)
    order = np.argsort(table["end"][rows], kind="stable")  # larger reaches last: they win shared cells
    burnt = rasterize(((rivers.geometry.iloc[k], k + 1) for k in order), out_shape=(h15, w15),
                      transform=from_origin(west, north, dis.RES_15S, dis.RES_15S), fill=0, dtype="int32")  # fmt: skip
    if not (burnt > 0).any():
        return np.full((h15, w15), np.nan)
    nearest = ndimage.distance_transform_edt(burnt == 0, return_distances=False, return_indices=True)
    return q_reach[burnt[nearest[0], nearest[1]] - 1]


# --------------------------------------------------------------------------- #
# Finding the outfall                                                         #
# --------------------------------------------------------------------------- #
def nearest_ok(r, c, foot_km, max_km, q_min, grid):
    """The cell closest to the footprint (a disc of ``foot_km`` around cell r, c) within ``max_km`` that is a
    lake, the sea, or a channel with Q >= ``q_min``: (row, col, km from the footprint) or None."""
    res, lat = grid["res"], grid["lat"]
    dy = res * dis.KM_PER_DEGREE
    dx = dy * max(math.cos(math.radians(lat[r])), 1e-6)
    kr, kc = int(math.ceil((max_km + foot_km) / dy)) + 1, int(math.ceil((max_km + foot_km) / dx)) + 1
    height, width = grid["dirs"].shape
    r0, r1, c0, c1 = max(r - kr, 0), min(r + kr + 1, height), max(c - kc, 0), min(c + kc + 1, width)
    near = (slice(r0, r1), slice(c0, c1))
    ok = (grid["water"][near] > 0) | (grid["channel"][near] & (grid["q"][near] >= q_min))
    rr, cc = np.nonzero(ok)
    if not rr.size:
        return None
    dist = np.maximum(np.hypot((rr + r0 - r) * dy, (cc + c0 - c) * dx) - foot_km, 0)
    j = int(np.argmin(dist))
    return (int(rr[j] + r0), int(cc[j] + c0), float(dist[j])) if dist[j] <= max_km else None


def footprint_start(r, c, foot_km, upa, lat, res):
    """The cell of the footprint with the largest upstream area (the plant's own cell when it is one cell)."""
    if upa is None:
        return r, c
    dy = res * dis.KM_PER_DEGREE
    dx = dy * max(math.cos(math.radians(lat[r])), 1e-6)
    kr, kc = int(foot_km // dy), int(foot_km // dx)
    r0, r1, c0, c1 = max(r - kr, 0), min(r + kr + 1, upa.shape[0]), max(c - kc, 0), min(c + kc + 1, upa.shape[1])
    rr, cc = np.mgrid[r0:r1, c0:c1]
    inside = np.hypot((rr - r) * dy, (cc - c) * dx) <= max(foot_km, 0)
    inside[r - r0, c - c0] = True
    pick = np.argmax(np.where(inside, upa[r0:r1, c0:c1], -np.inf))
    return int(rr.flat[pick]), int(cc.flat[pick])


def trace(r, c, qmin, cap, grid):
    """Downhill from the cells (r, c), all plants at once; stops per plant at the first cell with Q >= its
    Q_min (and a channel), a lake or the sea (``water``), an inland sink, or its cap. Returns state, end cells,
    km."""
    dirs, msk, q, channel, water = grid["dirs"], grid["msk"], grid["q"], grid["channel"], grid["water"]
    lat, res = grid["lat"], grid["res"]
    n = len(r)
    state, km = np.full(n, ACTIVE), np.zeros(n)
    height, width = dirs.shape
    cell_km = res * dis.KM_PER_DEGREE
    while True:
        act = np.flatnonzero(state == ACTIVE)
        if not act.size:
            break
        ra, ca = r[act], c[act]
        at_water = water[ra, ca] > 0
        state[act[at_water]] = AT_WATER
        at_flow = ~at_water & channel[ra, ca] & (q[ra, ca] >= qmin[act])
        state[act[at_flow]] = AT_FLOW
        go = act[~at_water & ~at_flow]
        rg, cg = r[go], c[go]
        d = dirs[rg, cg]
        outlet = d == dis.OUTLET
        state[go[outlet]] = np.where(msk[rg[outlet], cg[outlet]] == dis.MSK_INLAND_SINK, AT_SINK, AT_WATER)
        lost = ~outlet & ~dis.MOVES[d]
        state[go[lost]] = OFF_DATA  # no data and not the sea (the water mask): north of 60°N, the other grid
        move = ~outlet & ~lost
        g, dr, dc = go[move], dis.DR[d[move]], dis.DC[d[move]]
        step = cell_km * np.hypot(dr, dc * np.cos(np.radians(lat[r[g]])))
        over = km[g] + step > cap[g]
        state[g[over]] = AT_CAP  # the last cell within the cap
        g, dr, dc, step = g[~over], dr[~over], dc[~over], step[~over]
        nr, nc = r[g] + dr, c[g] + dc
        inside = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
        state[g[~inside]] = OFF_DATA  # cannot happen: the window reaches beyond every cap
        g, nr, nc, step = g[inside], nr[inside], nc[inside], step[inside]
        r[g], c[g], km[g] = nr, nc, km[g] + step
    return state, r, c, km


def find(lon, lat, inputs, grid, west, north, cfg):
    """Outfalls of the points on one grid (3s or 15s): dict of arrays; OFF_DATA where the grid has no start or
    the path left its data. ``cfg``: section discharge_dilution with discharge as ``cfg["discharge"]``."""
    n = len(lon)
    dcfg, res, upa, water = cfg["discharge"], grid["res"], grid["upa"], grid["water"]
    out = {"state": np.full(n, OFF_DATA), "code": np.full(n, NO_DATA, dtype=object),
           "water": np.full(n, NONE, dtype=object), "r": np.full(n, -1), "c": np.full(n, -1), "km": np.full(n, np.nan)}  # fmt: skip
    r, c = dis.start_cells(lon, lat, west, north, res, grid["dirs"], float(dcfg["max_land_move_m"]))
    todo = []
    for i in np.flatnonzero(r >= 0):
        hit, code = None, None
        if inputs["heavy"][i]:
            hit, code = nearest_ok(r[i], c[i], inputs["foot_km"][i], float(cfg["heavy_km"]),
                                   float(cfg["heavy_q_m3s"]), grid), HEAVY  # fmt: skip
        if hit is None:
            hit, code = (
                nearest_ok(r[i], c[i], inputs["foot_km"][i], float(cfg["bank_km"]), inputs["qmin"][i], grid),
                BANK,
            )
        if hit is not None:
            out["state"][i], out["code"][i] = AT_FLOW, code
            out["r"][i], out["c"][i], out["km"][i] = hit
            continue
        r[i], c[i] = footprint_start(r[i], c[i], inputs["foot_km"][i], upa, grid["lat"], res)
        todo.append(i)
    todo = np.array(todo, dtype=int)
    if todo.size:
        state, er, ec, km = trace(r[todo].copy(), c[todo].copy(), inputs["qmin"][todo], inputs["cap"][todo], grid)
        codes = {AT_FLOW: FLOW, AT_WATER: LAKE_COAST, AT_SINK: SINK, AT_CAP: CAP, OFF_DATA: NO_DATA}
        out["state"][todo] = state
        out["code"][todo] = [codes[s] for s in state]
        out["r"][todo], out["c"][todo], out["km"][todo] = er, ec, km
    done = (out["state"] != OFF_DATA) & (out["r"] >= 0)
    rows, cols = out["r"][done], out["c"][done]
    kinds = water[rows, cols]
    out["water"][done] = np.where(kinds == W_LAKE, LAKE, np.where(kinds == W_SEA, SEA, RIVER))
    out["water"][np.flatnonzero(done)[out["code"][done] == SINK]] = INLAND
    out["water"][np.flatnonzero(done)[out["code"][done] == CAP]] = RIVER
    return out


def window(lon, lat, cfg):
    """Bounds on the 15 arc-second grid around the points that hold every path (largest cap) and every
    footprint search, and with flow_source watergap3 the pins upstream (``halo_deg`` of river_flow)."""
    reach_km = max(float(v) for v in cfg["cap_km"]) + max(float(cfg["heavy_km"]), float(cfg["bank_km"])) + 2
    halo = float(cfg["river_flow"]["halo_deg"]) if cfg["flow_source"] == WATERGAP3 else 0.0
    reach_deg = reach_km / dis.KM_PER_DEGREE + 2 * dis.RES_15S + halo
    top = min(float(np.max(np.abs(lat))) + reach_deg, 89.0)
    reach_lon = min(reach_deg / math.cos(math.radians(top)), 180.0)
    west = math.floor((np.min(lon) - reach_lon) / dis.RES_15S) * dis.RES_15S
    east = math.ceil((np.max(lon) + reach_lon) / dis.RES_15S) * dis.RES_15S
    south = max(math.floor((np.min(lat) - reach_deg) / dis.RES_15S) * dis.RES_15S, -90.0)
    north = min(math.ceil((np.max(lat) + reach_deg) / dis.RES_15S) * dis.RES_15S, 90.0)
    return west, south, east, north


def block(lon, lat, inputs, cfg):
    """OUTPUT_COLUMNS for the points of one block and the counts of its WaterGAP 3 pins; a block that fails gets
    DIL_CODE error (logged)."""
    try:
        return block_window(lon, lat, inputs, cfg)
    except Exception:
        logger.exception("option 3: block around %.3f, %.3f failed", float(np.mean(lon)), float(np.mean(lat)))
        return pd.DataFrame({c: [ERROR if c == "DIL_CODE" else None] * len(lon) for c in OUTPUT_COLUMNS}), []


def flows(dirs, upa, west, north, res, fallback, open_sources, cfg):
    """Mean flow, lowest month (NaN: not known), flag per cell and the window's engine output (None without it):
    WaterGAP 3 pinned on the window (river_flow), or HydroRIVERS (``fallback`` m³/s per km² x upstream area)."""
    if cfg["flow_source"] == WATERGAP3:
        out = rf.flow_window(dirs, upa, west, north, res, _WG, fallback, open_sources, cfg["river_flow"])
        return out["mean"], out["low"], out["flag"], out
    mean = (fallback * upa).astype("float32")
    return mean, np.full(dirs.shape, np.nan, "float32"), np.full(dirs.shape, rf.HYDRORIVERS, "uint8"), None


def frame(lon, lat, cfg):
    """The window around the points on the 15 arc-second grid: bounds, HydroRIVERS reaches (and their rows in
    the reach table), lakes, specific discharge, flow directions and land mask."""
    dcfg, grids, table = cfg["discharge"], _GRIDS, _REACHES
    west, south, east, north = window(lon, lat, cfg)
    col15, row15 = round((west + 180) / dis.RES_15S), round((90 - north) / dis.RES_15S)
    w15, h15 = round((east - west) / dis.RES_15S), round((north - south) / dis.RES_15S)
    bbox = (west, south, east, north)
    rivers = pyogrio.read_dataframe(dcfg["paths"]["rivers"], bbox=bbox, columns=["HYRIV_ID"])
    rows = dis.reach_rows(table, rivers["HYRIV_ID"].to_numpy(dtype="int64"))
    rivers, rows = rivers[rows >= 0].reset_index(drop=True), rows[rows >= 0]
    lakes = pyogrio.read_dataframe(cfg["lakes"], bbox=bbox, columns=["Hylak_id"]) if cfg["lakes"] else None
    return {"west": west, "south": south, "east": east, "north": north, "lat_min": float(np.min(lat)),
            "col15": col15, "row15": row15,
            "w15": w15, "h15": h15, "rivers": rivers, "rows": rows, "lakes": lakes,
            "q15": specific_discharge(w15, h15, west, north, rivers, rows),
            "dir15": grids[("dir", "15s")].read(col15, row15, w15, h15),
            "msk15": grids[("msk", "15s")].read(col15, row15, w15, h15)}  # fmt: skip


def lake_mask(lakes, shape, west, north, res):
    if lakes is None or not len(lakes):
        return np.zeros(shape, bool)
    return rasterize(((g, 1) for g in lakes.geometry), out_shape=shape, transform=from_origin(west, north, res, res),
                     fill=0, dtype="uint8") > 0  # fmt: skip


def hydrosheds_3s(fr, cfg, ocean15):
    """HydroSHEDS at 3 arc-seconds in the window: dirs, msk, upa (km²), sea, missing (land without directions
    north of ``north_from_lat``, or with directions but no accumulation) and the share of the land missing;
    None without any data."""
    f, grids = dis.FACTOR, _GRIDS
    north, h15, w15 = fr["north"], fr["h15"], fr["w15"]
    col, row, width, height = fr["col15"] * f, fr["row15"] * f, w15 * f, h15 * f
    dirs3 = grids[("dir", "3s")].read(col, row, width, height)
    if not (dirs3 != dis.NODATA_DIR).any():
        return None
    msk3 = grids[("msk", "3s")].read(col, row, width, height)
    acc3 = grids[("acc", "3s")].read(col, row, width, height)
    lat3 = north - (np.arange(height) + 0.5) * dis.RES_3S
    cell_km2 = ((dis.RES_3S * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(lat3))).astype("float32")
    no_acc = acc3 == grids[("acc", "3s")].nodata
    upa = np.where(no_acc, 0, acc3).astype("float32") * cell_km2[:, None]
    del acc3
    # the sea: no data at 3 and at 15 arc-seconds (north of 60°N only the 3 arc-second data are missing); land
    # without data: north of north_from_lat (elsewhere a 15 arc-second coast cell holds 3 arc-second sea), and
    # land with directions but no accumulation (Sweden and Norway south of 60°N, north-west Russia: grid_check
    # of 3 Dec 2026)
    nodata = dirs3 == dis.NODATA_DIR
    north_of = (lat3 > float(cfg["river_flow"]["north_from_lat"]))[:, None]
    sea = nodata & ocean15
    missing = (nodata & ~ocean15 & north_of) | (~nodata & no_acc)
    share = float(missing.sum()) / max(int((~ocean15).sum()), 1)
    return {"dirs": dirs3, "msk": msk3, "upa": upa, "sea": sea, "missing": missing, "missing_share": share}


def grid_3s(fr, cfg):
    """The 3 arc-second grid of the window with its flows; None where it has no data. HydroSHEDS, or the tiles
    in river_flow's ``north_dir`` (Hydrography90m, MERIT Hydro) when every point of the block lies north of
    ``north_from_lat`` or more than ``tiles_from_missing_share`` of HydroSHEDS's land is missing there (and a
    tile covers the window). On the tiles the upstream area is the one of their flow directions (river_flow.
    routed_upa): Hydrography90m's own accumulation follows several directions per cell."""
    f = dis.FACTOR
    west, north, h15, w15 = fr["west"], fr["north"], fr["h15"], fr["w15"]
    shape = (h15 * f, w15 * f)
    ocean15 = np.repeat(np.repeat(fr["dir15"] == dis.NODATA_DIR, f, axis=0), f, axis=1)
    rcfg = cfg["river_flow"]
    tiles = _NORTH is not None and _NORTH.covers(fr["west"], fr["south"], fr["east"], fr["north"])
    hs = None
    if not (tiles and fr["lat_min"] >= float(rcfg["north_from_lat"])):
        hs = hydrosheds_3s(fr, cfg, ocean15)
        if hs is None and not tiles:
            return None
        if hs is not None and (not tiles or hs["missing_share"] <= float(rcfg["tiles_from_missing_share"])):
            dirs3, msk3, upa, sea, missing, name = hs["dirs"], hs["msk"], hs["upa"], hs["sea"], hs["missing"], "3s"
        else:
            hs = None
    if hs is None:  # with a ring of one cell: the water coming in
        dirs3, msk3, own, sea, missing, name = _NORTH.read(fr["col15"] * f - 1, fr["row15"] * f - 1, w15 * f + 2,
                                                           h15 * f + 2)  # fmt: skip
        upa = rf.routed_upa(dirs3, own, north + dis.RES_3S, dis.RES_3S)
        inner = (slice(1, -1), slice(1, -1))
        dirs3, msk3, sea, missing = dirs3[inner], msk3[inner], sea[inner], missing[inner]
        del own
    water = np.zeros(shape, "uint8")
    water[sea] = W_SEA
    water[(dirs3 == dis.OUTLET) & (msk3 != dis.MSK_INLAND_SINK)] = W_SEA
    water[lake_mask(fr["lakes"], shape, west, north, dis.RES_3S)] = W_LAKE
    fallback = np.repeat(np.repeat(fr["q15"], f, axis=0), f, axis=1).astype("float32")
    near_missing = ndimage.binary_dilation(missing, np.ones((3, 3), bool)) & (dirs3 != dis.NODATA_DIR)
    q, low, flag, engine = flows(dirs3, upa, west, north, dis.RES_3S, fallback, near_missing, cfg)
    return {"name": name, "res": dis.RES_3S, "dirs": dirs3, "msk": msk3, "upa": upa, "q": q, "low": low,
            "flag": flag, "water": water, "channel": upa >= float(cfg["min_upstream_km2"]),
            "lat": north - (np.arange(shape[0]) + 0.5) * dis.RES_3S, "pins": [engine["pins"]] if engine else [],
            "engine": engine, "fallback": fallback, "open_sources": near_missing, "snap_upa": upa,
            "hydrorivers": fallback * upa, "months": engine["months"] if engine else None}  # fmt: skip


def grid_15s(fr, cfg):
    """The 15 arc-second grid of the window, on which HydroRIVERS was drawn: a channel is a cell with a reach;
    flows: WaterGAP 3 pinned on it (pins on reach cells, their upstream area UPLAND_SKM), or the reach's
    DIS_AV_CMS."""
    table, rows, west, north = _REACHES, fr["rows"], fr["west"], fr["north"]
    shape = (fr["h15"], fr["w15"])
    reach15 = np.zeros(shape, "int32")
    if len(rows):
        order = np.argsort(table["end"][rows], kind="stable")
        reach15 = rasterize(((fr["rivers"].geometry.iloc[k], k + 1) for k in order), out_shape=shape,
                            transform=from_origin(west, north, dis.RES_15S, dis.RES_15S), fill=0, dtype="int32")  # fmt: skip
    on = reach15 > 0
    pick = np.maximum(reach15 - 1, 0)
    water15 = np.zeros(shape, "uint8")
    water15[fr["dir15"] == dis.NODATA_DIR] = W_SEA
    water15[(fr["dir15"] == dis.OUTLET) & (fr["msk15"] != dis.MSK_INLAND_SINK)] = W_SEA
    water15[lake_mask(fr["lakes"], shape, west, north, dis.RES_15S)] = W_LAKE
    upa15 = np.where(on, table["end"][rows][pick] if len(rows) else 0.0, 0.0)
    reach_q = np.where(on, table["dis"][rows][pick] if len(rows) else 0.0, 0.0)
    months = None
    if cfg["flow_source"] == WATERGAP3:
        q, low, flag, engine = flows(fr["dir15"], upa15, west, north, dis.RES_15S, fr["q15"], None, cfg)
        pins, months = [engine["pins"]], engine["months"]
    else:
        q, low, flag, pins = reach_q, np.full(shape, np.nan), np.full(shape, rf.HYDRORIVERS, "uint8"), []
    return {"name": "15s", "res": dis.RES_15S, "dirs": fr["dir15"], "msk": fr["msk15"], "upa": None, "q": q,
            "low": low, "flag": flag, "water": water15, "channel": on,
            "lat": north - (np.arange(shape[0]) + 0.5) * dis.RES_15S, "pins": pins, "snap_upa": upa15,
            "hydrorivers": reach_q, "months": months}  # fmt: skip


def block_window(lon, lat, inputs, cfg):
    fr = frame(lon, lat, cfg)
    west, north = fr["west"], fr["north"]
    n = len(lon)
    found = {"code": np.full(n, NO_DATA, dtype=object), "water": np.full(n, NONE, dtype=object),
             "lon": np.full(n, np.nan), "lat": np.full(n, np.nan), "km": np.full(n, np.nan),
             "q": np.full(n, np.nan), "low": np.full(n, np.nan), "flow": np.full(n, None, dtype=object),
             "upa": np.full(n, np.nan), "grid": np.full(n, None, dtype=object), "wg22": np.full(n, np.nan),
             "months": np.full((n, rf.MONTHS), np.nan)}  # fmt: skip
    pins = []

    def store(idx, out, grid):
        done = np.flatnonzero(out["state"] != OFF_DATA)
        at = idx[done]
        rr, cc = out["r"][done], out["c"][done]
        found["code"][at], found["water"][at], found["km"][at] = out["code"][done], out["water"][done], out["km"][done]
        found["lon"][at] = west + (cc + 0.5) * grid["res"]
        found["lat"][at] = north - (rr + 0.5) * grid["res"]
        found["q"][at], found["low"][at] = grid["q"][rr, cc], grid["low"][rr, cc]
        found["flow"][at] = [rf.FLAGS[int(k)] for k in grid["flag"][rr, cc]]
        found["upa"][at] = grid["upa"][rr, cc] if grid["upa"] is not None else np.nan
        found["grid"][at] = grid["name"]
        found["wg22"][at] = grid["hydrorivers"][rr, cc]
        if grid["months"] is not None:
            found["months"][at] = grid["months"][rr, cc]

    todo = np.arange(n)
    grid = grid_3s(fr, cfg)
    if grid is not None:
        pins += grid["pins"]
        out = find(lon, lat, inputs, grid, west, north, cfg)
        store(np.arange(n), out, grid)
        todo = np.flatnonzero(out["state"] == OFF_DATA)
        del grid
    if todo.size:  # north of 60°N without tiles, or the path left the 3 arc-second data: the 15 arc-second grid
        grid = grid_15s(fr, cfg)
        pins += grid["pins"]
        sub = {k: v[todo] for k, v in inputs.items()}
        out = find(lon[todo], lat[todo], sub, grid, west, north, cfg)
        store(todo, out, grid)
    w, qmin = inputs["w"], inputs["qmin"]
    river = found["water"] == RIVER
    at_water = np.isin(found["water"], [LAKE, SEA])
    reach = reaches_near(found["lon"], found["lat"], river | (found["water"] == LAKE), fr["rivers"],
                         float(cfg["reach_snap_m"]))  # fmt: skip
    months = np.where(at_water[:, None], np.nan, found["months"])
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(river & (w > 0), (np.nan_to_num(found["q"]) + w) / w, np.nan)
        df_low = np.where(river & (w > 0) & np.isfinite(found["low"]), (found["low"] + w) / w, np.nan)
    rows = pd.DataFrame({"DIL_CODE": found["code"], "DIL_WATER": found["water"], "DIL_LON": found["lon"],
                         "DIL_LAT": found["lat"], "DIL_PATH_KM": np.round(found["km"], 3), "DIL_HYRIV_ID": reach,
                         "DIL_Q": np.where(at_water, np.nan, found["q"]),
                         "DIL_Q_LOW": np.where(at_water, np.nan, found["low"]),
                         **{c: months[:, m] for m, c in enumerate(MONTH_COLUMNS)},
                         "DIL_Q_WG22": np.where(at_water, np.nan, found["wg22"]), "DIL_UPA": found["upa"],
                         "DIL_W": w, "DIL_QMIN": qmin, "DIL_DF": df, "DIL_DF_LOW": df_low,
                         "DIL_FLOW": np.where(at_water, None, found["flow"]), "DIL_GRID": found["grid"]})  # fmt: skip
    return rows, pins


def reaches_near(lon, lat, take, rivers, max_m):
    """HYRIV_ID of the HydroRIVERS reach nearest to each point of ``take`` within ``max_m`` (NaN: none)."""
    out = np.full(len(lon), np.nan)
    idx = np.flatnonzero(take & np.isfinite(lon) & np.isfinite(lat))
    if not idx.size or not len(rivers):
        return out
    aeqd = f"+proj=aeqd +lat_0={float(np.mean(lat[idx]))} +lon_0={float(np.mean(lon[idx]))} +datum=WGS84 +units=m"
    lines = rivers.geometry.to_crs(aeqd).to_numpy()
    pts = gpd.GeoSeries(gpd.points_from_xy(lon[idx], lat[idx]), crs=4326).to_crs(aeqd).to_numpy()
    i_pt, i_line = shapely.STRtree(lines).query_nearest(pts, max_distance=max_m, all_matches=False)
    out[idx[i_pt]] = rivers["HYRIV_ID"].to_numpy(dtype=float)[i_line]
    return out


def snap(grid, r, c, lat, area, cfg):
    """The cell a point at (r, c) stands for: with its reach's areas (``area`` = start, end km²) the nearest cell
    within ``snap_reach_m`` whose upstream area fits that reach (as discharge's check: area_low x start to
    area_high x end), else the cell with the largest upstream area within ``snap_cells``; None without data."""
    res, dirs, upa = grid["res"], grid["dirs"], grid["snap_upa"]
    dcfg, rcfg = cfg["discharge"], cfg["river_flow"]
    height, width = dirs.shape
    dy = res * dis.KM_PER_DEGREE * 1000
    dx = dy * max(math.cos(math.radians(lat)), 1e-6)
    if np.isfinite(area).all():
        m = float(rcfg["snap_reach_m"])
        kr, kc = int(math.ceil(m / dy)), int(math.ceil(m / dx))
        r0, r1, c0, c1 = max(r - kr, 0), min(r + kr + 1, height), max(c - kc, 0), min(c + kc + 1, width)
        sub = upa[r0:r1, c0:c1]
        fits = (sub >= float(dcfg["area_low"]) * area[0]) & (sub <= float(dcfg["area_high"]) * area[1])
        fits &= dirs[r0:r1, c0:c1] != dis.NODATA_DIR
        rr, cc = np.nonzero(fits)
        if rr.size:
            dist = np.hypot((rr + r0 - r) * dy, (cc + c0 - c) * dx)
            j = int(np.argmin(dist))
            if dist[j] <= m:
                return int(rr[j] + r0), int(cc[j] + c0)
    k = int(rcfg["snap_cells"])
    r0, r1, c0, c1 = max(r - k, 0), min(r + k + 1, height), max(c - k, 0), min(c + k + 1, width)
    score = np.where(dirs[r0:r1, c0:c1] == dis.NODATA_DIR, -np.inf, upa[r0:r1, c0:c1])
    if not score.size or not np.isfinite(score.max()):
        return None
    pr, pc = np.unravel_index(int(np.argmax(score)), score.shape)
    return int(r0 + pr), int(c0 + pc)


FLOW_MONTHS = [f"m{m:02d}" for m in range(1, 13)]
FLOW_COLUMNS = ["q", "low", *FLOW_MONTHS, "flow", "grid", "upa", "hydrorivers"]


def flows_block(lon, lat, area, cfg):
    """Flow at points of one block (``snap``; ``area``: points x (start, end) km² of their reach, NaN unknown):
    mean, lowest month, the 12 months (WaterGAP 3 only), flag, grid, the cell's upstream area and HydroRIVERS' flow
    at the same cell (DIS_AV_CMS / UPLAND_SKM of the nearest reach x upstream area; 15 arc-seconds: the reach's
    DIS_AV_CMS)."""
    fr = frame(lon, lat, cfg)
    n = len(lon)
    out = {c: np.full(n, np.nan) for c in ("q", "low", *FLOW_MONTHS, "upa", "hydrorivers")}
    out |= {"flow": np.full(n, None, dtype=object), "grid": np.full(n, None, dtype=object)}
    todo = np.arange(n)
    for build in (grid_3s, grid_15s):
        if not todo.size:
            break
        grid = build(fr, cfg)
        if grid is None:
            continue
        r = np.floor((fr["north"] - lat[todo]) / grid["res"]).astype(int)
        c = np.floor((lon[todo] - fr["west"]) / grid["res"]).astype(int)
        done = []
        for j, i in enumerate(todo):
            cell = snap(grid, r[j], c[j], lat[i], area[i], cfg)
            if cell is None:
                continue
            out["q"][i], out["low"][i] = grid["q"][cell], grid["low"][cell]
            out["upa"][i], out["hydrorivers"][i] = grid["snap_upa"][cell], grid["hydrorivers"][cell]
            out["flow"][i], out["grid"][i] = rf.FLAGS[int(grid["flag"][cell])], grid["name"]
            if grid["months"] is not None:
                for m, month in enumerate(FLOW_MONTHS):
                    out[month][i] = grid["months"][cell[0], cell[1], m]
            done.append(j)
        todo = np.delete(todo, done)
    return pd.DataFrame(out)[FLOW_COLUMNS]


# --------------------------------------------------------------------------- #
# Every plant                                                                 #
# --------------------------------------------------------------------------- #
def assign_dilution(plants, cfg):
    """OUTPUT_COLUMNS for every plant (GeoDataFrame with ISO_2 and the ``size_column``, ``category_column``,
    ``footprint_area_column``), index as ``plants``. ``cfg``: section discharge_dilution with the sections
    discharge and river_flow as ``cfg["discharge"]``, ``cfg["river_flow"]``. Blocks of ``block_deg`` degrees run
    in processes."""
    pts = plants.geometry.to_crs(4326)
    inputs = plant_inputs(plants, cfg)
    run_cfg = setup(cfg)
    valid = (pts.notna() & ~pts.is_empty).to_numpy()
    lon, lat = np.full(len(pts), np.nan), np.full(len(pts), np.nan)
    lon[valid], lat[valid] = pts[valid].x.to_numpy(), pts[valid].y.to_numpy()
    positions = blocks(lon, lat, valid, float(cfg["block_deg"]))
    columns = {k: inputs[k].to_numpy() for k in ("w", "qmin", "cap", "heavy", "foot_km")}
    tasks = {
        key: (lon[pos], lat[pos], {k: v[pos] for k, v in columns.items()}, run_cfg) for key, pos in positions.items()
    }
    logger.info("option 3: %d plants in %d blocks of %g degrees (flow: %s, lakes: %s)", int(valid.sum()), len(tasks),
                float(cfg["block_deg"]), cfg["flow_source"], run_cfg["lakes"])  # fmt: skip
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(block, tasks, default_cpu_workers(), "option 3", executor_cls=executor)
    out = pd.DataFrame({c: pd.Series([None] * len(pts), dtype=object) for c in OUTPUT_COLUMNS})
    out["DIL_CODE"], out["DIL_WATER"] = NO_DATA, NONE
    pins = []
    for key, (df, block_pins) in results.items():
        out.iloc[positions[key], :] = df[OUTPUT_COLUMNS].astype(object).to_numpy()
        pins += block_pins
    for c in NUMERIC:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["DIL_W"], out["DIL_QMIN"] = inputs["w"].to_numpy(), inputs["qmin"].to_numpy()
    out.index = plants.index
    logger.info("option 3 codes: %s; flow at the outfalls: %s; grids: %s", out["DIL_CODE"].value_counts().to_dict(),
                out["DIL_FLOW"].value_counts().to_dict(), out["DIL_GRID"].value_counts().to_dict())  # fmt: skip
    if pins:
        logger.info("WaterGAP 3 pins (all windows): %s", rf.pin_summary(pins))
    return out


def setup(cfg):
    """Rasters, reach table, WaterGAP 3 and the 3 arc-second tiles north of 60°N for the worker processes
    (fork); the settings with the lakes file."""
    global _GRIDS, _REACHES, _WG, _NORTH
    dcfg, rcfg = cfg["discharge"], cfg["river_flow"]
    os.environ["GDAL_CACHEMAX"] = str(int(dcfg["gdal_cache_mb"]))
    _GRIDS, _REACHES = dis.lattices(dcfg), dis.reach_table(dcfg)
    _WG = rf.load_watergap(rcfg) if cfg["flow_source"] == WATERGAP3 else None
    _NORTH = rf.NorthTiles(rcfg["paths"]["north_dir"])
    if _NORTH:
        logger.info("north of %g°N: %d tiles (%s) in %s", float(rcfg["north_from_lat"]), len(_NORTH.tiles),
                    ", ".join(_NORTH.kinds), rcfg["paths"]["north_dir"])  # fmt: skip
    else:
        logger.info("north of %g°N: no 3 arc-second tiles in %s; the 15 arc-second grid",
                    float(rcfg["north_from_lat"]), rcfg["paths"]["north_dir"])  # fmt: skip
        _NORTH = None
    return {**cfg, "lakes": lakes_file(cfg)}


def blocks(lon, lat, valid, size):
    """{(x, y): positions} of the valid points by block of ``size`` degrees."""
    where = np.flatnonzero(valid)
    table = pd.DataFrame({"x": np.floor(lon[where] / size), "y": np.floor(lat[where] / size), "pos": where})
    return {key: group["pos"].to_numpy() for key, group in table.groupby(["x", "y"])}


def flows_at(lon, lat, cfg, area=None):
    """Flow at points (arrays; ``area``: points x (start, end) km² of each point's reach, NaN unknown): DataFrame
    FLOW_COLUMNS, NaN / None where no grid has data. ``cfg`` as for assign_dilution; call ``setup`` first."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    area = np.full((lon.size, 2), np.nan) if area is None else np.asarray(area, float)
    valid = np.isfinite(lon) & np.isfinite(lat)
    positions = blocks(lon, lat, valid, float(cfg["block_deg"]))
    tasks = {key: (lon[pos], lat[pos], area[pos], cfg) for key, pos in positions.items()}
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(flows_block_safe, tasks, default_cpu_workers(), "flows at points", executor_cls=executor)
    out = pd.DataFrame({c: np.full(lon.size, None, dtype=object) for c in FLOW_COLUMNS})
    for key, df in results.items():
        out.iloc[positions[key], :] = df[FLOW_COLUMNS].astype(object).to_numpy()
    for c in ("q", "low", *FLOW_MONTHS, "upa", "hydrorivers"):
        out[c] = pd.to_numeric(out[c]).astype(float)
    return out


def flows_block_safe(lon, lat, area, cfg):
    try:
        return flows_block(lon, lat, area, cfg)
    except Exception:
        logger.exception("flows: block around %.3f, %.3f failed", float(np.mean(lon)), float(np.mean(lat)))
        return pd.DataFrame({c: [None] * len(lon) for c in FLOW_COLUMNS})


# --------------------------------------------------------------------------- #
# Release                                                                     #
# --------------------------------------------------------------------------- #
def reach_areas(ids):
    """(start, end) km² of each HydroRIVERS reach (float IDs, NaN none) in the reach table set up by ``setup``."""
    table = _REACHES
    rows = dis.reach_rows(table, np.nan_to_num(ids, nan=-1).astype("int64"))
    ok = (rows >= 0) & ~np.isnan(ids)
    at = np.maximum(rows, 0)
    return np.column_stack([np.where(ok, table["start"][at], np.nan), np.where(ok, table["end"][at], np.nan)])


def release_columns(plants, outfall, cfg):
    """RELEASE_COLUMNS for every plant, index as ``plants`` (ISO_2, ``size_column``, ``category_column``,
    ``footprint_area_column``: the effluent, step 1). ``outfall``: discharge's OUTFALL_INPUTS, one row per plant.
    Where DIS_TYPE is river the flows are read on the 90 m cell of the first river's reach (``snap`` with the
    reach's start and end area); none at the sea, an inland sink or without a river. WaterGAP 3's values (Q_MEAN,
    Q_LOW, Q_LOW_MONTH, Q_M01-12, DF_MEAN, DF_LOW) are NaN where the flow there is not WaterGAP 3's (outside its
    area: Europe so far; Eren, 3 Dec 2026); Q_WG22 and DF_WG22 are there for every plant on a river."""
    w = plant_inputs(plants, cfg)["w"].to_numpy(float)
    run_cfg = setup(cfg)
    lon = pd.to_numeric(outfall["FIRST_LON"], errors="coerce").to_numpy(float)
    lat = pd.to_numeric(outfall["FIRST_LAT"], errors="coerce").to_numpy(float)
    river = (outfall["DIS_TYPE"].astype(str) == dis.RIVER).to_numpy() & np.isfinite(lon) & np.isfinite(lat)
    reach = dis.reach_ids(outfall["FIRST_HYRIV_ID"].to_numpy(dtype=object))
    got = flows_at(np.where(river, lon, np.nan), np.where(river, lat, np.nan), run_cfg, reach_areas(reach))
    wg3 = got["flow"].isin([rf.FLAGS[rf.WG3], rf.FLAGS[rf.OPEN]]).to_numpy()
    out = pd.DataFrame(index=plants.index)
    months = np.where(wg3[:, None], got[FLOW_MONTHS].to_numpy(float), np.nan)
    q = np.where(wg3, got["q"].to_numpy(float), np.nan)
    low = np.where(wg3, got["low"].to_numpy(float), np.nan)
    out["Q_MEAN"], out["Q_LOW"] = q, low
    known = np.isfinite(months).all(axis=1)
    driest = pd.Series(np.argmin(np.where(np.isfinite(months), months, np.inf), axis=1) + 1, index=out.index)
    out["Q_LOW_MONTH"] = driest.astype("Int64").where(known, pd.NA)
    for m, column in enumerate(RELEASE_MONTHS):
        out[column] = months[:, m]
    out["Q_SOURCE"] = got["flow"].to_numpy(object)
    out["Q_GRID"] = got["grid"].to_numpy(object)
    out["UPA_KM2"] = got["upa"].to_numpy(float)
    out["Q_WG22"] = got["hydrorivers"].to_numpy(float)
    out["W_M3S"] = w

    def dilution(flow):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.isfinite(flow) & (w > 0), (flow + w) / w, np.nan)

    out["DF_MEAN"], out["DF_LOW"], out["DF_WG22"] = dilution(q), dilution(low), dilution(out["Q_WG22"].to_numpy(float))
    logger.info("release columns: %d plants on a river; flow at their outfall: %s", int(river.sum()),
                out["Q_SOURCE"].value_counts().to_dict())  # fmt: skip
    return out[RELEASE_COLUMNS]


def release_summary(out, iso2):
    """Counts per Q_SOURCE and Q_GRID, and per country the shares of plants with a dilution factor below 5 and 10
    (WaterGAP 3 mean and lowest month, WaterGAP 2.2)."""
    parts = [out[c].fillna("none").value_counts().rename("plants").rename_axis("value").reset_index().assign(column=c)
             for c in ("Q_SOURCE", "Q_GRID")]  # fmt: skip
    df = out[["DF_MEAN", "DF_LOW", "DF_WG22"]].assign(country=iso2.fillna("none").to_numpy())
    for limit in (5, 10):
        share = df.groupby("country")[["DF_MEAN", "DF_LOW", "DF_WG22"]].agg(lambda v, k=limit: (v.dropna() < k).mean())
        share.columns = [f"{c}_below_{limit}" for c in share.columns]
        parts.append(share.reset_index().assign(column=f"share below {limit}"))
    return pd.concat(parts, ignore_index=True)


def patch_release(cfg, release_cfg, dry_run):
    """RELEASE_COLUMNS added to both layers of the existing release file, in release_export's column order (in
    place; a second run gives the same file): read at the outfall the file's discharge columns hold (FIRST_*,
    DIS_TYPE; stage discharge_release first when those change)."""
    path, layers = release_cfg["paths"]["release_filepath"], release_cfg["layers"]
    needed = ["WASTE_ID", "ISO_2", cfg["size_column"], cfg["category_column"], cfg["footprint_area_column"],
              *OUTFALL_INPUTS]  # fmt: skip
    plants = gpd.read_file(path, layer=layers["points"], columns=needed, engine="pyogrio")
    found = release_columns(plants, plants[OUTFALL_INPUTS], cfg)
    summary = release_summary(found, plants["ISO_2"])
    with pd.option_context("display.width", 200, "display.max_rows", 600, "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))
    if dry_run:
        return found
    order = plants["WASTE_ID"].reset_index(drop=True)
    del plants
    areas = gpd.read_file(path, layer=layers["areas"], engine="pyogrio")
    points = gpd.read_file(path, layer=layers["points"], engine="pyogrio")
    for layer in (areas, points):
        if not layer["WASTE_ID"].reset_index(drop=True).equals(order):
            raise ValueError(f"{path}: the two layers do not hold the same plants in the same order")
    for c in RELEASE_COLUMNS:
        areas[c], points[c] = found[c].set_axis(areas.index), found[c].set_axis(points.index)
    columns = list(release_cfg["columns"])
    areas = areas[[*columns, areas.geometry.name]]
    points = points[[*[c for c in columns if c != "WKT_WWTP"], "WKT_SERVICE_AREA", points.geometry.name]]
    report = cfg["paths"]["release_report"]
    os.makedirs(os.path.dirname(report), exist_ok=True)
    with atomic_output(report) as tmp:
        summary.to_csv(tmp, index=False)
    with atomic_output(path) as tmp:
        areas.to_file(tmp, driver="GPKG", layer=layers["areas"], engine="pyogrio")
        points.to_file(tmp, driver="GPKG", layer=layers["points"], engine="pyogrio", mode="a")
    print(f"written: {path}, {report}")
    return found


def dilution_config():
    """Section discharge_dilution with the sections discharge and river_flow, as assign_dilution takes it."""
    from ..starter import load_config

    return load_config(script_name="discharge_dilution") | {
        "discharge": load_config(script_name="discharge"), "river_flow": load_config(script_name="river_flow")
    }  # fmt: skip


def main():
    import argparse

    from ..starter import load_config

    parser = argparse.ArgumentParser(description="River flow and dilution at the outfall, added to the release file")
    parser.add_argument("command", choices=["release"])
    parser.add_argument("--dry-run", action="store_true", help="the summary only, write nothing")
    args = parser.parse_args()
    patch_release(dilution_config(), load_config(script_name="release_export"), args.dry_run)


if __name__ == "__main__":
    from ..utils import configure_logging

    configure_logging()
    main()
