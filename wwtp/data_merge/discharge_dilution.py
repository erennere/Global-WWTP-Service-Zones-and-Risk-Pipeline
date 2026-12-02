"""Option 3 of the discharge location: where the river is large enough to dilute the plant's effluent.

Settings: config.yaml, section ``discharge_dilution`` (and ``discharge`` for the HydroSHEDS rasters and
HydroRIVERS). Proposed by Sukanya Randhawa (1 Dec 2026, "WWTP Outfall Assignment: Implementation Workflow");
compared with the other options by discharge_validation (candidate ``dilution``).

For every plant:

1. Effluent W (m³/s) = plant size (people, ``size_column``) x wastewater per person and day of its country
   x a factor of its type. The per-person rates are the ones HydroWASTE used (Jones et al. 2021): WASTE_DIS /
   POP_SERVED of HydroWASTE's plants whose discharge it estimated (QUAL_WASTE ``hydrowaste_estimated_quality``),
   the median country rate where a country has none, kept within ``per_capita_l_day_range``.
2. The receiving river needs Q >= Q_min = (``df_min`` - 1) x W (dilution factor at least ``df_min``) and an
   upstream area of at least ``min_upstream_km2`` (a real channel).
3. River flow at 90 m (3 arc-seconds): Q = q x upstream area of the cell, q the specific discharge (m³/s per
   km²). ``flow_source`` hydrorivers: q of the nearest HydroRIVERS reach (DIS_AV_CMS / UPLAND_SKM, WaterGAP 2.2
   downscaled by HydroSHEDS); watergap: Q / upstream area of the WaterGAP cell (rasters ``watergap_q_path``,
   ``watergap_area_path``), nearest cell. The upstream area of a 3 arc-second cell is its flow accumulation
   (cells) x the cell area at its latitude.
4. Heavy industry (``heavy_categories``): a lake, the sea or a river with Q >= ``heavy_q_m3s`` within
   ``heavy_km`` of the plant's footprint (code heavy_adjacent).
5. A qualifying cell (Q >= Q_min, a lake of HydroLAKES of at least ``min_lake_km2``, or the sea) within
   ``bank_km`` of the footprint (code riverbank). The footprint is a disc of the plant's tank area
   (``footprint_area_column``), at least the plant's cell.
6. Otherwise downhill from the footprint cell with the largest upstream area, along the HydroSHEDS flow
   directions, to the first cell with Q >= Q_min (flow_path), a lake or the sea (lake_or_coast), or an inland
   sink (sink), at most the path cap of the plant's size class (``size_breaks``, ``cap_km``); past the cap,
   the last cell (cap_reached: low dilution, not moved to a distant river).
7. North of 60°N and where the 3 arc-second data end: the same on the 15 arc-second grid, on which HydroRIVERS
   was drawn: a channel is a cell with a reach, Q its DIS_AV_CMS (no upstream area there).

Columns (``OUTPUT_COLUMNS``): DIL_CODE (above, no_data without a start cell, error when the block failed),
DIL_WATER (river, lake, sea, sink, none), DIL_LON / DIL_LAT the outfall, DIL_PATH_KM the path (or the distance
from the footprint for heavy_adjacent / riverbank), DIL_Q (m³/s at the outfall; none at a lake or the sea),
DIL_UPA (km²), DIL_W (effluent, m³/s), DIL_QMIN, DIL_DF = (Q + W) / W at a river (none at a lake or the sea),
DIL_GRID (3s or 15s).

Not done: MERIT Hydro (registration needed; HydroSHEDS 3 arc-seconds below 60°N, 15 arc-seconds above), the
flag for industrial plants that may discharge to a sewer (needs GHS-SMOD; it moves no outfall).
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from ..utils import atomic_output, default_cpu_workers, get_iso_codes, run_with_retry
from . import discharge as dis

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = ["DIL_CODE", "DIL_WATER", "DIL_LON", "DIL_LAT", "DIL_PATH_KM", "DIL_Q", "DIL_UPA", "DIL_W",
                  "DIL_QMIN", "DIL_DF", "DIL_GRID"]  # fmt: skip
# DIL_CODE: how the outfall was found
HEAVY, BANK, FLOW, LAKE_COAST, SINK, CAP, NO_DATA, ERROR = (
    "heavy_adjacent", "riverbank", "flow_path", "lake_or_coast", "sink", "cap_reached", "no_data", "error"
)  # fmt: skip
# DIL_WATER: what it discharges into; the water mask holds 1 for a lake, 2 for the sea
RIVER, LAKE, SEA, INLAND, NONE = "river", "lake", "sea", "sink", "none"
W_LAKE, W_SEA = 1, 2
# Path states (as discharge.walk)
ACTIVE, AT_FLOW, AT_WATER, AT_SINK, AT_CAP, OFF_DATA = 0, 1, 2, 3, 4, 5

# Set before the worker processes start (fork): rasters, reach table, the settings
_GRIDS, _REACHES, _CFG = None, None, None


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
def specific_discharge(west, north, w15, h15, rivers, rows, cfg):
    """q (m³/s per km²) on the window's 15 arc-second grid: of the nearest HydroRIVERS reach, or of the
    WaterGAP cell (nearest)."""
    transform = from_origin(west, north, dis.RES_15S, dis.RES_15S)
    if cfg["flow_source"] == "watergap":
        with rasterio.open(cfg["watergap_q_path"]) as qs, rasterio.open(cfg["watergap_area_path"]) as areas:
            q_src, a_src = qs.read(1).astype(float), areas.read(1).astype(float)
            src_transform, src_crs = qs.transform, qs.crs
            for nodata, arr in ((qs.nodata, q_src), (areas.nodata, a_src)):
                if nodata is not None:
                    arr[arr == nodata] = np.nan
        q = np.where(a_src > 0, q_src / a_src, np.nan)
        out = np.full((h15, w15), np.nan)
        reproject(q, out, src_transform=src_transform, src_crs=src_crs, dst_transform=transform, dst_crs="EPSG:4326",
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)  # fmt: skip
        return out
    table = _REACHES
    if not len(rows):
        return np.full((h15, w15), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        q_reach = np.where(table["end"][rows] > 0, table["dis"][rows] / table["end"][rows], np.nan)
    order = np.argsort(table["end"][rows], kind="stable")  # larger reaches last: they win shared cells
    burnt = rasterize(((rivers.geometry.iloc[k], k + 1) for k in order), out_shape=(h15, w15), transform=transform,
                      fill=0, dtype="int32")  # fmt: skip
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
    footprint search."""
    reach_km = max(float(v) for v in cfg["cap_km"]) + max(float(cfg["heavy_km"]), float(cfg["bank_km"])) + 2
    reach_deg = reach_km / dis.KM_PER_DEGREE + 2 * dis.RES_15S
    top = min(float(np.max(np.abs(lat))) + reach_deg, 89.0)
    reach_lon = min(reach_deg / math.cos(math.radians(top)), 180.0)
    west = math.floor((np.min(lon) - reach_lon) / dis.RES_15S) * dis.RES_15S
    east = math.ceil((np.max(lon) + reach_lon) / dis.RES_15S) * dis.RES_15S
    south = max(math.floor((np.min(lat) - reach_deg) / dis.RES_15S) * dis.RES_15S, -90.0)
    north = min(math.ceil((np.max(lat) + reach_deg) / dis.RES_15S) * dis.RES_15S, 90.0)
    return west, south, east, north


def block(lon, lat, inputs, cfg):
    """OUTPUT_COLUMNS for the points of one block; a block that fails gets DIL_CODE error (logged)."""
    try:
        return block_window(lon, lat, inputs, cfg)
    except Exception:
        logger.exception("option 3: block around %.3f, %.3f failed", float(np.mean(lon)), float(np.mean(lat)))
        return pd.DataFrame({c: [ERROR if c == "DIL_CODE" else None] * len(lon) for c in OUTPUT_COLUMNS})


def block_window(lon, lat, inputs, cfg):
    dcfg, grids, table = cfg["discharge"], _GRIDS, _REACHES
    west, south, east, north = window(lon, lat, cfg)
    col15, row15 = round((west + 180) / dis.RES_15S), round((90 - north) / dis.RES_15S)
    w15, h15 = round((east - west) / dis.RES_15S), round((north - south) / dis.RES_15S)
    bbox = (west, south, east, north)
    rivers = pyogrio.read_dataframe(dcfg["paths"]["rivers"], bbox=bbox, columns=["HYRIV_ID"])
    rows = dis.reach_rows(table, rivers["HYRIV_ID"].to_numpy(dtype="int64"))
    rivers, rows = rivers[rows >= 0].reset_index(drop=True), rows[rows >= 0]
    lakes = pyogrio.read_dataframe(cfg["lakes"], bbox=bbox, columns=["Hylak_id"]) if cfg["lakes"] else None
    q15 = specific_discharge(west, north, w15, h15, rivers, rows, cfg)
    dir15 = grids[("dir", "15s")].read(col15, row15, w15, h15)
    msk15 = grids[("msk", "15s")].read(col15, row15, w15, h15)
    lat15 = north - (np.arange(h15) + 0.5) * dis.RES_15S

    n = len(lon)
    found = {"code": np.full(n, NO_DATA, dtype=object), "water": np.full(n, NONE, dtype=object),
             "lon": np.full(n, np.nan), "lat": np.full(n, np.nan), "km": np.full(n, np.nan),
             "q": np.full(n, np.nan), "upa": np.full(n, np.nan), "grid": np.full(n, None, dtype=object)}  # fmt: skip

    def store(idx, out, grid, west_, north_):
        done = np.flatnonzero(out["state"] != OFF_DATA)
        at = idx[done]
        rr, cc = out["r"][done], out["c"][done]
        found["code"][at], found["water"][at], found["km"][at] = out["code"][done], out["water"][done], out["km"][done]
        found["lon"][at] = west_ + (cc + 0.5) * grid["res"]
        found["lat"][at] = north_ - (rr + 0.5) * grid["res"]
        found["q"][at] = grid["q"][rr, cc]
        found["upa"][at] = grid["upa"][rr, cc] if grid["upa"] is not None else np.nan
        found["grid"][at] = grid["name"]

    todo = np.arange(n)
    f = dis.FACTOR
    dirs3 = grids[("dir", "3s")].read(col15 * f, row15 * f, w15 * f, h15 * f)
    if (dirs3 != dis.NODATA_DIR).any():
        msk3 = grids[("msk", "3s")].read(col15 * f, row15 * f, w15 * f, h15 * f)
        acc3 = grids[("acc", "3s")].read(col15 * f, row15 * f, w15 * f, h15 * f)
        lat3 = north - (np.arange(h15 * f) + 0.5) * dis.RES_3S
        cell_km2 = (dis.RES_3S * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(lat3))
        upa = np.where(acc3 == grids[("acc", "3s")].nodata, 0, acc3).astype("float32") * cell_km2[:, None].astype(
            "float32"
        )
        del acc3
        q3 = np.repeat(np.repeat(q15, f, axis=0), f, axis=1).astype("float32") * upa
        # the sea: no data at 3 and at 15 arc-seconds (north of 60°N only the 3 arc-second data are missing)
        ocean15 = np.repeat(np.repeat(dir15 == dis.NODATA_DIR, f, axis=0), f, axis=1)
        water = np.zeros(dirs3.shape, "uint8")
        water[(dirs3 == dis.NODATA_DIR) & ocean15] = W_SEA
        del ocean15
        water[(dirs3 == dis.OUTLET) & (msk3 != dis.MSK_INLAND_SINK)] = W_SEA
        if lakes is not None and len(lakes):
            water[rasterize(((g, 1) for g in lakes.geometry), out_shape=dirs3.shape,
                            transform=from_origin(west, north, dis.RES_3S, dis.RES_3S), fill=0, dtype="uint8") > 0] = W_LAKE  # fmt: skip
        grid = {"name": "3s", "res": dis.RES_3S, "dirs": dirs3, "msk": msk3, "upa": upa, "q": q3, "water": water,
                "channel": upa >= float(cfg["min_upstream_km2"]), "lat": lat3}  # fmt: skip
        out = find(lon, lat, inputs, grid, west, north, cfg)
        store(np.arange(n), out, grid, west, north)
        todo = np.flatnonzero(out["state"] == OFF_DATA)
        del grid, dirs3, msk3, upa, q3, water
    if todo.size:  # north of 60°N, or the path left the 3 arc-second data: the 15 arc-second grid
        reach15 = np.zeros((h15, w15), "int32")
        if len(rows):
            order = np.argsort(table["end"][rows], kind="stable")
            reach15 = rasterize(((rivers.geometry.iloc[k], k + 1) for k in order), out_shape=(h15, w15),
                                transform=from_origin(west, north, dis.RES_15S, dis.RES_15S), fill=0, dtype="int32")  # fmt: skip
        dis15 = np.where(reach15 > 0, table["dis"][rows][np.maximum(reach15 - 1, 0)] if len(rows) else 0, 0.0)
        water15 = np.zeros((h15, w15), "uint8")
        water15[dir15 == dis.NODATA_DIR] = W_SEA
        water15[(dir15 == dis.OUTLET) & (msk15 != dis.MSK_INLAND_SINK)] = W_SEA
        if lakes is not None and len(lakes):
            water15[rasterize(((g, 1) for g in lakes.geometry), out_shape=(h15, w15),
                              transform=from_origin(west, north, dis.RES_15S, dis.RES_15S), fill=0, dtype="uint8") > 0] = W_LAKE  # fmt: skip
        grid = {"name": "15s", "res": dis.RES_15S, "dirs": dir15, "msk": msk15, "upa": None, "q": dis15,
                "water": water15, "channel": reach15 > 0, "lat": lat15}  # fmt: skip
        sub = {k: v[todo] for k, v in inputs.items()}
        out = find(lon[todo], lat[todo], sub, grid, west, north, cfg)
        store(todo, out, grid, west, north)
    w, qmin = inputs["w"], inputs["qmin"]
    river = found["water"] == RIVER
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(river & (w > 0), (np.nan_to_num(found["q"]) + w) / w, np.nan)
    q_out = np.where(np.isin(found["water"], [LAKE, SEA]), np.nan, found["q"])
    return pd.DataFrame({"DIL_CODE": found["code"], "DIL_WATER": found["water"], "DIL_LON": found["lon"],
                         "DIL_LAT": found["lat"], "DIL_PATH_KM": np.round(found["km"], 3), "DIL_Q": q_out,
                         "DIL_UPA": found["upa"], "DIL_W": w, "DIL_QMIN": qmin, "DIL_DF": df,
                         "DIL_GRID": found["grid"]})  # fmt: skip


# --------------------------------------------------------------------------- #
# Every plant                                                                 #
# --------------------------------------------------------------------------- #
def assign_dilution(plants, cfg):
    """OUTPUT_COLUMNS for every plant (GeoDataFrame with ISO_2 and the ``size_column``, ``category_column``,
    ``footprint_area_column``), index as ``plants``. ``cfg``: section discharge_dilution with the section
    discharge as ``cfg["discharge"]``. Blocks of ``block_deg`` degrees run in processes."""
    global _GRIDS, _REACHES
    dcfg = cfg["discharge"]
    os.environ["GDAL_CACHEMAX"] = str(int(dcfg["gdal_cache_mb"]))
    pts = plants.geometry.to_crs(4326)
    inputs = plant_inputs(plants, cfg)
    run_cfg = {**cfg, "lakes": lakes_file(cfg)}
    _GRIDS, _REACHES = dis.lattices(dcfg), dis.reach_table(dcfg)
    valid = (pts.notna() & ~pts.is_empty).to_numpy()
    lon, lat = np.full(len(pts), np.nan), np.full(len(pts), np.nan)
    lon[valid], lat[valid] = pts[valid].x.to_numpy(), pts[valid].y.to_numpy()
    size = float(cfg["block_deg"])
    where = np.flatnonzero(valid)
    blocks = pd.DataFrame({"x": np.floor(lon[where] / size), "y": np.floor(lat[where] / size), "pos": where})
    positions = {key: group["pos"].to_numpy() for key, group in blocks.groupby(["x", "y"])}
    columns = {k: inputs[k].to_numpy() for k in ("w", "qmin", "cap", "heavy", "foot_km")}
    tasks = {
        key: (lon[pos], lat[pos], {k: v[pos] for k, v in columns.items()}, run_cfg) for key, pos in positions.items()
    }
    logger.info("option 3: %d plants in %d blocks of %g degrees (flow: %s, lakes: %s)", len(where), len(tasks), size,
                cfg["flow_source"], run_cfg["lakes"])  # fmt: skip
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(block, tasks, default_cpu_workers(), "option 3", executor_cls=executor)
    out = pd.DataFrame({c: pd.Series([None] * len(pts), dtype=object) for c in OUTPUT_COLUMNS})
    out["DIL_CODE"], out["DIL_WATER"] = NO_DATA, NONE
    for key, df in results.items():
        out.iloc[positions[key], :] = df[OUTPUT_COLUMNS].astype(object).to_numpy()
    for c in ("DIL_LON", "DIL_LAT", "DIL_PATH_KM", "DIL_Q", "DIL_UPA", "DIL_W", "DIL_QMIN", "DIL_DF"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["DIL_W"], out["DIL_QMIN"] = inputs["w"].to_numpy(), inputs["qmin"].to_numpy()
    out.index = plants.index
    logger.info("option 3 codes: %s", out["DIL_CODE"].value_counts().to_dict())
    return out
