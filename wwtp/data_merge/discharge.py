"""Where each plant's wastewater reaches a river or the sea: downhill on HydroSHEDS to HydroRIVERS.

Settings: config.yaml, section ``discharge``. Commands:

- ``python -m wwtp.data_merge.discharge download``: the HydroSHEDS v1.1 rasters into ``paths.hydrosheds_dir``
  (flow directions, flow accumulation and land mask of every ``continents_3s`` at 3 arc-seconds; flow
  directions and land mask of the globe at 15 arc-seconds), as tiled GeoTIFFs so that windows read fast.
  Files already there are kept.
- ``python -m wwtp.data_merge.discharge release [--dry-run]``: the columns added to the existing release file
  (release_export's ``release_filepath``, both layers), in place. HydroWASTE's own HYRIV_ID and RIVER_DIS
  become HW_HYRIV_ID and HW_RIVER_DIS (release_export's ``renames``). A second run gives the same file.
  ``--dry-run`` prints the report and writes nothing.

release_export computes the same columns for every new release (``assign``).

Method, for every plant:

1. Downhill. HydroSHEDS gives every 3 arc-second cell (about 90 m) one flow direction, on an elevation model
   already cleared of pits and flats. The path starts at the plant's cell and follows the directions. A plant
   point in the sea or outside the data moves to the nearest land cell within ``max_land_move_m`` first.
   HydroRIVERS was drawn from HydroSHEDS's 15 arc-second grid, which was made from the 3 arc-second one, so
   the paths meet its rivers.
2. Safety check. At each cell, the HydroRIVERS reaches in the 15 arc-second cell around it and its 8
   neighbours are candidates. A reach is taken only when the land draining to the cell (3 arc-second flow
   accumulation) fits the reach: at least ``area_low`` times the area at its start (the reaches flowing into
   it; ``headwater_start_km2`` for a first reach) and at most ``area_high`` times the area at its end
   (UPLAND_SKM). Otherwise a creek running beside a big river would be given to the big river before it
   joins it. The best fitting reach is taken, the cell's own first.
3. The path ends without a river where its water leaves the land: the sea (``sea``) or an inland sink
   (``inland_sink``). After ``max_path_km`` without a fitting reach: the first reach the path touched (check
   ``failed``), or none.
4. North of 60°N (no 3 arc-second data), and where the 3 arc-second path leaves the data, the same on the
   15 arc-second grid, on which HydroRIVERS was drawn: the first cell with a reach, no check needed.
5. Larger river. From the first river, downstream along HydroRIVERS (NEXT_DOWN) as long as the reach comes
   within ``larger_river_radius_km`` of the plant: the reach with the largest mean discharge (DIS_AV_CMS),
   at its point closest to the plant. This is HydroWASTE's rule (larger rivers first, within a radius,
   downstream, in the same basin), on the river the water reaches. A first river farther than the radius is
   kept.

Columns (``OUTPUT_COLUMNS``): FIRST_* the first river (steps 1-4), LARGE_* the larger river (step 5),
each with its point as longitude, latitude and WKB (hex text; ``shapely.from_wkb`` reads it), DIS_TYPE, DIS_CHECK
and DIS_PATH_KM of the downhill path, and HYRIV_ID / RIVER_DIS = the reach of ``main_option``.
"""

from __future__ import annotations

import argparse
import logging
import math
import multiprocessing
import os
import shutil
import sqlite3
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import rasterio.shutil
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import Window
from shapely import points as make_points
from shapely import to_wkb
from shapely.ops import nearest_points

from ..starter import load_config
from ..utils import atomic_output, configure_logging, default_cpu_workers, requests_session_with_retries, run_with_retry

logger = logging.getLogger(__name__)

# The release columns this module writes, in their order
OUTPUT_COLUMNS = [
    "HYRIV_ID", "RIVER_DIS", "DIS_TYPE", "DIS_CHECK", "DIS_PATH_KM",
    "FIRST_HYRIV_ID", "FIRST_RIVER_DIS", "FIRST_LON", "FIRST_LAT", "FIRST_WKB",
    "LARGE_HYRIV_ID", "LARGE_RIVER_DIS", "LARGE_LON", "LARGE_LAT", "LARGE_WKB", "LARGE_DIST_KM",
]  # fmt: skip
# The two discharge points also as point geometries: WKB (EPSG:4326), hex-encoded text (Eren, 30 Nov 2026)
WKB_POINTS = {"FIRST_WKB": ("FIRST_LON", "FIRST_LAT"), "LARGE_WKB": ("LARGE_LON", "LARGE_LAT")}
# DIS_TYPE: where the downhill path ends
RIVER, SEA, INLAND_SINK, NONE = "river", "sea", "inland_sink", "none"
# DIS_CHECK: the safety check (step 2); error: the block of the plant failed (logged; never stops the others)
PASSED, FAILED, NOT_NEEDED, NO_RIVER, NO_DATA, ERROR = "passed", "failed", "not_needed", "no_river", "no_data", "error"

# HydroSHEDS v1.1 (Technical Documentation v1.4, 2022): flow directions as ESRI codes; 0 marks a cell whose
# water leaves the land (sea outlet or inland sink, told apart by the mask: 3 = inland sink); 255 no data
D8 = {1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1)}
OUTLET, NODATA_DIR, MSK_INLAND_SINK = 0, 255, 3
DR, DC, MOVES = np.zeros(256, np.int64), np.zeros(256, np.int64), np.zeros(256, bool)
for _code, (_dr, _dc) in D8.items():
    DR[_code], DC[_code], MOVES[_code] = _dr, _dc, True
# The layers each resolution needs: flow directions, flow accumulation (cells; 3 arc-seconds only), land mask
LAYERS_3S, LAYERS_15S = ("dir", "acc", "msk"), ("dir", "msk")
RES_3S, RES_15S = 1 / 1200, 1 / 240  # cell sizes in degrees; 15 arc-seconds = 5 x 5 cells of 3
FACTOR = 5
KM_PER_DEGREE = 2 * math.pi * 6371.0088 / 360  # mean Earth radius (IUGG)
# Path states while walking
ACTIVE, AT_RIVER, AT_SEA, AT_SINK, TOO_LONG, OFF_DATA = 0, 1, 2, 3, 4, 5
# The 15 arc-second cell and its 8 neighbours, the cell itself first (it wins a tie)
NEIGHBOURS = [(0, 0), (-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# The reach table (HYRIV_ID order) and the rasters, set before the worker processes start so that they share
# them (fork); open files per process
_REACHES, _GRIDS, _OPEN = None, None, {}


# --------------------------------------------------------------------------- #
# HydroSHEDS rasters                                                          #
# --------------------------------------------------------------------------- #
def raster_path(cfg, region, layer, resolution):
    return os.path.join(cfg["paths"]["hydrosheds_dir"], f"{region}_{layer}_{resolution}.tif")


def raster_files(cfg):
    """{(layer, resolution): [files]} of the rasters ``download`` writes."""
    files = {(layer, "3s"): [raster_path(cfg, c, layer, "3s") for c in cfg["continents_3s"]] for layer in LAYERS_3S}
    files.update({(layer, "15s"): [raster_path(cfg, "glo", layer, "15s")] for layer in LAYERS_15S})
    return files


def download(cfg, layers=None):
    """Every raster of ``raster_files``, unless it is there: zip downloaded, its GeoTIFF tiled, zip removed.

    ``layers``: only these 3 arc-second layers (e.g. ``["dem"]``, the void-filled DEM the service areas'
    connection follows: stage hydrosheds_dem), no 15 arc-second ones.
    """
    session = requests_session_with_retries()
    os.makedirs(cfg["paths"]["hydrosheds_dir"], exist_ok=True)
    if layers:
        jobs = [(c, layer, "3s", cfg["url_3s"]) for layer in layers for c in cfg["continents_3s"]]
    else:
        jobs = [(c, layer, "3s", cfg["url_3s"]) for layer in LAYERS_3S for c in cfg["continents_3s"]]
        jobs += [("glo", layer, "15s", cfg["url_15s"]) for layer in LAYERS_15S]
    for region, layer, resolution, template in jobs:
        target = raster_path(cfg, region, layer, resolution)
        if os.path.exists(target):
            logger.info("%s is there", target)
            continue
        url = template.format(region=region, layer=layer)
        with tempfile.TemporaryDirectory(dir=cfg["paths"]["hydrosheds_dir"]) as tmp:
            archive = os.path.join(tmp, "data.zip")
            logger.info("downloading %s", url)
            with session.get(url, stream=True, timeout=int(cfg["request_timeout_seconds"])) as response:
                response.raise_for_status()
                with open(archive, "wb") as out:
                    for chunk in response.iter_content(chunk_size=1 << 22):
                        out.write(chunk)
            with zipfile.ZipFile(archive) as zf:
                tifs = [n for n in zf.namelist() if n.lower().endswith(".tif")]
                if len(tifs) != 1:
                    raise ValueError(f"{url}: expected one GeoTIFF in the zip, found {tifs}")
                source = zf.extract(tifs[0], tmp)
            os.remove(archive)
            with atomic_output(target) as out:
                tiled_copy(source, out)
        logger.info("written %s", target)


def tiled_copy(source, target):
    """``source`` as a tiled, compressed GeoTIFF (a striped one would be read whole for every window)."""
    with rasterio.Env(GDAL_NUM_THREADS=str(default_cpu_workers())):
        with rasterio.open(source) as src:
            tiled = src.block_shapes[0][1] < src.width
        if tiled:
            shutil.move(source, target)
            return
        rasterio.shutil.copy(source, target, driver="GTiff", tiled=True, blockxsize=512, blockysize=512,
                             compress="deflate", predictor=2, BIGTIFF="YES")  # fmt: skip


class Lattice:
    """One HydroSHEDS layer, one or more GeoTIFFs on one grid: cells of ``res`` degrees counted from 180°W, 90°N.

    Reads a window of that grid from every file it overlaps; a file fills only the cells still without data
    (the continents do not overlap). The files are opened once per process.
    """

    def __init__(self, files, res):
        self.files, self.res, self.offsets, nodata, dtypes = list(files), res, [], set(), set()
        for path in self.files:
            with rasterio.open(path) as src:
                t = src.transform
                if not (math.isclose(t.a, res, rel_tol=1e-6) and math.isclose(-t.e, res, rel_tol=1e-6)):
                    raise ValueError(f"{path}: cell size {t.a}, {-t.e}, expected {res}")
                col, row = (t.c + 180) / res, (90 - t.f) / res
                if abs(col - round(col)) > 1e-3 or abs(row - round(row)) > 1e-3:
                    raise ValueError(f"{path}: cells not on the {res:g}-degree grid from 180°W, 90°N")
                self.offsets.append((round(col), round(row), src.width, src.height))
                nodata.add(src.nodata)
                dtypes.add(src.dtypes[0])
        if len(nodata) != 1 or None in nodata or len(dtypes) != 1:
            raise ValueError(f"{self.files}: one no-data value and one data type expected, found {nodata}, {dtypes}")
        self.nodata, self.dtype = nodata.pop(), dtypes.pop()

    def read(self, col0, row0, width, height):
        out = np.full((height, width), self.nodata, dtype=self.dtype)
        for path, (fc, fr, fw, fh) in zip(self.files, self.offsets):
            c0, c1 = max(col0, fc), min(col0 + width, fc + fw)
            r0, r1 = max(row0, fr), min(row0 + height, fr + fh)
            if c0 >= c1 or r0 >= r1:
                continue
            key = (os.getpid(), path)
            if key not in _OPEN:
                _OPEN[key] = rasterio.open(path)
            part = _OPEN[key].read(1, window=Window(c0 - fc, r0 - fr, c1 - c0, r1 - r0))
            view = out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0]
            empty = view == self.nodata
            view[empty] = part[empty]
        return out


def lattices(cfg):
    """{(layer, resolution): Lattice} of every raster; stops when one is missing or off the grid."""
    files = raster_files(cfg)
    missing = [f for fs in files.values() for f in fs if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"HydroSHEDS rasters missing (python -m wwtp.data_merge.discharge download): {missing}")
    grids = {key: Lattice(fs, RES_3S if key[1] == "3s" else RES_15S) for key, fs in files.items()}
    for resolution in ("3s", "15s"):
        if grids[("dir", resolution)].nodata != NODATA_DIR:
            raise ValueError(
                f"flow directions {resolution}: no-data {grids[('dir', resolution)].nodata}, expected {NODATA_DIR}"
            )
    return grids


# --------------------------------------------------------------------------- #
# HydroRIVERS                                                                 #
# --------------------------------------------------------------------------- #
def reach_table(cfg):
    """Arrays by HYRIV_ID: next reach, area at the start and at the end (km²), mean discharge (m³/s)."""
    path, needed = cfg["paths"]["rivers"], ["HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS"]
    fields = list(pyogrio.read_info(path)["fields"])
    missing = [c for c in needed if c not in fields]
    if missing:
        raise KeyError(f"{path} has no {missing}")
    with sqlite3.connect(path) as con:  # a bounding-box read of a GeoPackage without its R-tree reads every reach
        if not con.execute("SELECT name FROM sqlite_master WHERE name LIKE 'rtree_%'").fetchall():
            raise ValueError(f"{path} has no spatial index")
    df = pyogrio.read_dataframe(path, columns=needed, read_geometry=False)
    df = df.astype({"HYRIV_ID": "int64", "NEXT_DOWN": "int64"}).sort_values("HYRIV_ID", kind="stable")
    inflow = df.groupby("NEXT_DOWN")["UPLAND_SKM"].sum()
    end = df["UPLAND_SKM"].to_numpy(dtype=float, copy=True)
    start = inflow.reindex(df["HYRIV_ID"]).to_numpy(dtype=float, copy=True)
    first = np.isnan(start)
    start[first] = np.minimum(float(cfg["headwater_start_km2"]), end[first])
    return {"id": df["HYRIV_ID"].to_numpy(), "next": df["NEXT_DOWN"].to_numpy(), "start": start, "end": end,
            "dis": df["DIS_AV_CMS"].to_numpy(dtype=float)}  # fmt: skip


def reach_rows(table, ids):
    """Rows of ``ids`` in the reach table (-1 where not there)."""
    rows = np.searchsorted(table["id"], ids)
    rows = np.clip(rows, 0, len(table["id"]) - 1)
    return np.where(table["id"][rows] == ids, rows, -1)


# --------------------------------------------------------------------------- #
# Walking downhill                                                            #
# --------------------------------------------------------------------------- #
def walk(r, c, lat, dirs, msk, reach, reach_start, reach_end, acc, res, factor, cfg):
    """Follow the flow directions from the cells (r, c) of one window.

    ``reach``: 15 arc-second raster of local reach numbers (0 none) with a border of one empty cell; with
    ``acc`` (3 arc-second) the safety check picks among the cell's and its neighbours' reaches; without it
    (15 arc-second grid) the cell's own reach is taken. ``lat``: latitude of every row. Returns per start:
    state, local reach (-1), end cell, first reach touched (-1) and its cell, path length in km.
    """
    n = len(r)
    state, km = np.full(n, ACTIVE), np.zeros(n)
    found, touched = np.full(n, -1), np.full(n, -1)
    end_r, end_c, touch_r, touch_c = r.copy(), c.copy(), r.copy(), c.copy()
    cell_km = res * KM_PER_DEGREE
    cell_km2 = cell_km**2 * np.cos(np.radians(lat))
    height, width = dirs.shape
    low, high, max_km = float(cfg["area_low"]), float(cfg["area_high"]), float(cfg["max_path_km"])
    while True:
        act = np.flatnonzero(state == ACTIVE)
        if not act.size:
            break
        ra, ca = r[act], c[act]
        r15, c15 = ra // factor + 1, ca // factor + 1  # +1: the empty border
        if acc is None:
            pick = reach[r15, c15] - 1
            taken = pick >= 0
            first_seen = pick
        else:
            cand = np.column_stack([reach[r15 + dy, c15 + dx] for dy, dx in NEIGHBOURS]) - 1
            have = cand >= 0
            rows = np.where(have, cand, 0)
            lo, hi = reach_start[rows], reach_end[rows]
            area = np.maximum(acc[ra, ca].astype(float) * cell_km2[ra], 1e-9)[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                misfit = np.maximum(0, np.maximum(np.log(lo / area), np.log(area / hi)))
            order = np.arange(len(NEIGHBOURS)) * 1e-9  # the cell's own reach first, then the neighbours
            fits = have & (area >= low * lo) & (area <= high * hi)
            pick = np.where(
                fits.any(1), cand[np.arange(len(act)), np.argmin(np.where(fits, misfit + order, np.inf), 1)], -1
            )
            taken = pick >= 0
            first_seen = np.where(
                have.any(1), cand[np.arange(len(act)), np.argmin(np.where(have, misfit + order, np.inf), 1)], -1
            )
        new_touch = (touched[act] < 0) & (first_seen >= 0)
        touched[act[new_touch]] = first_seen[new_touch]
        touch_r[act[new_touch]], touch_c[act[new_touch]] = ra[new_touch], ca[new_touch]
        found[act[taken]], state[act[taken]] = pick[taken], AT_RIVER
        end_r[act[taken]], end_c[act[taken]] = ra[taken], ca[taken]

        go = act[~taken]
        rg, cg = r[go], c[go]
        d = dirs[rg, cg]
        out = d == OUTLET
        state[go[out]] = np.where(msk[rg[out], cg[out]] == MSK_INLAND_SINK, AT_SINK, AT_SEA)
        end_r[go[out]], end_c[go[out]] = rg[out], cg[out]
        lost = ~out & ~MOVES[d]
        state[go[lost]] = OFF_DATA
        move = ~out & ~lost
        g, dr, dc = go[move], DR[d[move]], DC[d[move]]
        nr, nc = r[g] + dr, c[g] + dc
        km[g] += cell_km * np.hypot(dr, dc * np.cos(np.radians(lat[r[g]])))
        inside = (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
        state[g[~inside]] = OFF_DATA  # cannot happen: the window reaches max_path_km beyond every plant
        r[g[inside]], c[g[inside]] = nr[inside], nc[inside]
        too_long = (state[g] == ACTIVE) & (km[g] > max_km)
        state[g[too_long]] = TOO_LONG
    return state, found, end_r, end_c, touched, touch_r, touch_c, km


def start_cells(lon, lat, west, north, res, dirs, max_move_m):
    """Cells of the points in a window; a point off the data moves to the nearest data cell within
    ``max_move_m`` (-1 where there is none)."""
    r = np.floor((north - lat) / res).astype(int)
    c = np.floor((lon - west) / res).astype(int)
    off = np.flatnonzero(dirs[r, c] == NODATA_DIR)
    for i in off:
        cell_m = res * KM_PER_DEGREE * 1000
        k = int(math.ceil(max_move_m / (cell_m * max(math.cos(math.radians(lat[i])), 1e-6))))
        r0, r1 = max(r[i] - k, 0), min(r[i] + k + 1, dirs.shape[0])
        c0, c1 = max(c[i] - k, 0), min(c[i] + k + 1, dirs.shape[1])
        rr, cc = np.nonzero(dirs[r0:r1, c0:c1] != NODATA_DIR)
        if not rr.size:
            r[i] = c[i] = -1
            continue
        rows, cols = rr + r0, cc + c0
        dy = ((rows + 0.5) * -res + north - lat[i]) * cell_m / res
        dx = ((cols + 0.5) * res + west - lon[i]) * cell_m / res * math.cos(math.radians(lat[i]))
        dist = np.hypot(dx, dy)
        j = int(np.argmin(dist))
        if dist[j] > max_move_m:
            r[i] = c[i] = -1
        else:
            r[i], c[i] = rows[j], cols[j]
    return r, c


# --------------------------------------------------------------------------- #
# One window                                                                  #
# --------------------------------------------------------------------------- #
def window_around(lon, lat, cfg):
    """Bounds on the 15 arc-second grid of a window around the points that holds every path of up to
    max_path_km (a path never ends farther from its plant than its length)."""
    reach_deg = float(cfg["max_path_km"]) / KM_PER_DEGREE + 2 * RES_15S
    top = min(float(np.max(np.abs(lat))) + reach_deg, 89.0)
    reach_lon = min(reach_deg / math.cos(math.radians(top)), 180.0)
    west = math.floor((np.min(lon) - reach_lon) / RES_15S) * RES_15S
    east = math.ceil((np.max(lon) + reach_lon) / RES_15S) * RES_15S
    south = max(math.floor((np.min(lat) - reach_deg) / RES_15S) * RES_15S, -90.0)
    north = min(math.ceil((np.max(lat) + reach_deg) / RES_15S) * RES_15S, 90.0)
    return west, south, east, north


def trace_block(lon, lat, cfg):
    """``trace_window``; a block that fails gets DIS_CHECK error (logged) instead of stopping every other block."""
    try:
        return trace_window(lon, lat, cfg)
    except Exception:
        logger.exception(
            "block around %.3f, %.3f (%d plants) failed", float(np.mean(lon)), float(np.mean(lat)), len(lon)
        )
        out = pd.DataFrame({c: [None] * len(lon) for c in OUTPUT_COLUMNS})
        out["DIS_TYPE"], out["DIS_CHECK"] = NONE, ERROR
        return out


def trace_window(lon, lat, cfg):
    """The columns of OUTPUT_COLUMNS for points that share one window (the points of one block)."""
    table, grids = _REACHES, _GRIDS
    west, south, east, north = window_around(lon, lat, cfg)
    col15, row15 = round((west + 180) / RES_15S), round((90 - north) / RES_15S)
    w15, h15 = round((east - west) / RES_15S), round((north - south) / RES_15S)
    lat15 = north - (np.arange(h15) + 0.5) * RES_15S
    lat3 = north - (np.arange(h15 * FACTOR) + 0.5) * RES_3S

    rivers = pyogrio.read_dataframe(cfg["paths"]["rivers"], bbox=(west, south, east, north), columns=["HYRIV_ID"])
    rivers = rivers.to_crs(4326) if rivers.crs is not None and rivers.crs.to_epsg() != 4326 else rivers
    rows = reach_rows(table, rivers["HYRIV_ID"].to_numpy(dtype="int64"))
    rivers, rows = rivers[rows >= 0].reset_index(drop=True), rows[rows >= 0]
    order = np.argsort(table["end"][rows], kind="stable")  # larger reaches burnt last: they win shared cells
    reach = np.zeros((h15 + 2, w15 + 2), dtype="int32")
    if len(rivers):
        reach[1:-1, 1:-1] = rasterize(
            ((rivers.geometry.iloc[k], k + 1) for k in order), out_shape=(h15, w15),
            transform=from_origin(west, north, RES_15S, RES_15S), fill=0, dtype="int32",
        )  # fmt: skip
    start_km2, end_km2 = table["start"][rows], table["end"][rows]
    if not len(rows):  # no reach in the window: one unused entry, so that empty candidates can be looked up
        start_km2, end_km2 = np.ones(1), np.ones(1)

    n = len(lon)
    out = {
        "state": np.full(n, OFF_DATA), "found": np.full(n, -1), "lon": np.full(n, np.nan), "lat": np.full(n, np.nan),
        "km": np.full(n, np.nan), "checked": np.zeros(n, bool),
    }  # fmt: skip
    dirs3 = grids[("dir", "3s")].read(col15 * FACTOR, row15 * FACTOR, w15 * FACTOR, h15 * FACTOR)
    todo = np.arange(n)
    if (dirs3 != NODATA_DIR).any():
        r, c = start_cells(lon, lat, west, north, RES_3S, dirs3, float(cfg["max_land_move_m"]))
        ok = r >= 0
        if ok.any():
            msk3 = grids[("msk", "3s")].read(col15 * FACTOR, row15 * FACTOR, w15 * FACTOR, h15 * FACTOR)
            acc3 = grids[("acc", "3s")].read(col15 * FACTOR, row15 * FACTOR, w15 * FACTOR, h15 * FACTOR)
            res = walk(r[ok], c[ok], lat3, dirs3, msk3, reach, start_km2, end_km2, acc3, RES_3S, FACTOR, cfg)
            keep(out, np.flatnonzero(ok), res, west, north, RES_3S, checked=True)
            del msk3, acc3
        todo = np.flatnonzero(out["state"] == OFF_DATA)
    del dirs3
    if todo.size:  # north of 60°N, or the path left the 3 arc-second data: the 15 arc-second grid
        dirs15 = grids[("dir", "15s")].read(col15, row15, w15, h15)
        msk15 = grids[("msk", "15s")].read(col15, row15, w15, h15)
        r, c = start_cells(lon[todo], lat[todo], west, north, RES_15S, dirs15, float(cfg["max_land_move_m"]))
        ok = r >= 0
        if ok.any():
            res = walk(r[ok], c[ok], lat15, dirs15, msk15, reach, start_km2, end_km2, None, RES_15S, 1, cfg)
            keep(out, todo[ok], res, west, north, RES_15S, checked=False)
    return columns(out, lon, lat, rivers, rows, table, cfg)


def keep(out, idx, res, west, north, cell, checked):
    """Results of ``walk`` into ``out`` at ``idx`` (a path that ended at a reach, the sea or a sink, or too long)."""
    state, found, end_r, end_c, touched, touch_r, touch_c, km = res
    too_long = state == TOO_LONG
    found = np.where(too_long, touched, found)  # too long: the first reach the path touched, if any
    er, ec = np.where(too_long, touch_r, end_r), np.where(too_long, touch_c, end_c)
    done = state != OFF_DATA
    point = done & ~(too_long & (touched < 0))  # a path too long that touched no reach has no end point
    out["state"][idx[done]], out["found"][idx[done]], out["km"][idx[done]] = state[done], found[done], km[done]
    out["lon"][idx[point]] = west + (ec[point] + 0.5) * cell
    out["lat"][idx[point]] = north - (er[point] + 0.5) * cell
    out["checked"][idx[done]] = checked


def columns(out, lon, lat, rivers, rows, table, cfg):
    """OUTPUT_COLUMNS from the walks; the larger river (step 5) from the first one."""
    n = len(lon)
    state, found = out["state"], out["found"]
    river = found >= 0
    dis_type = np.select([river, state == AT_SEA, state == AT_SINK], [RIVER, SEA, INLAND_SINK], NONE).astype(object)
    check = np.select(
        [state == OFF_DATA, (state == AT_SEA) | (state == AT_SINK), state == TOO_LONG, ~out["checked"]],
        [NO_DATA, NO_RIVER, FAILED, NOT_NEEDED], PASSED,
    ).astype(object)  # fmt: skip
    first_rows = rows[found[river]]
    reach_id = pd.Series(pd.NA, index=range(n), dtype="Int64")
    reach_id[river] = table["id"][first_rows]
    reach_dis = np.full(n, np.nan)
    reach_dis[river] = table["dis"][first_rows]
    df = pd.DataFrame({
        "DIS_TYPE": dis_type, "DIS_CHECK": check, "DIS_PATH_KM": np.round(out["km"], 3),
        "FIRST_HYRIV_ID": reach_id, "FIRST_RIVER_DIS": reach_dis, "FIRST_LON": out["lon"], "FIRST_LAT": out["lat"],
    })  # fmt: skip
    large = larger_rivers(lon, lat, found, out["lon"], out["lat"], rivers, rows, table, cfg)
    df = pd.concat([df, large], axis=1)
    main = {"first_river": "FIRST", "larger_river": "LARGE"}[cfg["main_option"]]
    df["HYRIV_ID"], df["RIVER_DIS"] = df[f"{main}_HYRIV_ID"], df[f"{main}_RIVER_DIS"]
    return with_wkb(df)[OUTPUT_COLUMNS]


def with_wkb(df):
    """The WKB_POINTS columns from their longitude and latitude (none where there is no point)."""
    for column, (x, y) in WKB_POINTS.items():
        lon = pd.to_numeric(df[x], errors="coerce").to_numpy(float)
        lat = pd.to_numeric(df[y], errors="coerce").to_numpy(float)
        has = ~np.isnan(lon) & ~np.isnan(lat)
        values = np.full(len(df), None, dtype=object)
        values[has] = to_wkb(make_points(lon[has], lat[has]), hex=True)
        df[column] = values
    return df


def larger_rivers(lon, lat, found, first_lon, first_lat, rivers, rows, table, cfg):
    """Step 5: from each first reach downstream while the reach comes within the radius of the plant; the
    one with the largest discharge, at its point closest to the plant (a first reach beyond the radius: kept)."""
    n = len(lon)
    out = pd.DataFrame({"LARGE_HYRIV_ID": pd.array([pd.NA] * n, dtype="Int64"), "LARGE_RIVER_DIS": np.nan,
                        "LARGE_LON": np.nan, "LARGE_LAT": np.nan, "LARGE_DIST_KM": np.nan})  # fmt: skip
    has = np.flatnonzero(found >= 0)
    if not has.size:
        return out
    radius_m = float(cfg["larger_river_radius_km"]) * 1000
    centre_lon, centre_lat = float(np.mean(lon[has])), float(np.mean(lat[has]))
    aeqd = f"+proj=aeqd +lat_0={centre_lat} +lon_0={centre_lon} +datum=WGS84 +units=m"
    lines = rivers.geometry.to_crs(aeqd).to_numpy()
    plants = gpd.GeoSeries(gpd.points_from_xy(lon[has], lat[has]), crs=4326).to_crs(aeqd).to_numpy()
    firsts = gpd.GeoSeries(gpd.points_from_xy(first_lon[has], first_lat[has]), crs=4326).to_crs(aeqd).to_numpy()
    local = {int(table["id"][row]): k for k, row in enumerate(rows)}
    picks, points = [], []
    for j, i in enumerate(has):
        k = int(found[i])
        best, best_key, seen = k, None, set()
        while k >= 0 and k not in seen:
            seen.add(k)
            dist = plants[j].distance(lines[k])
            if dist > radius_m:
                break
            key = (table["dis"][rows[k]], -dist)
            if best_key is None or key > best_key:
                best, best_key = k, key
            k = local.get(int(table["next"][rows[k]]), -1)
        picks.append(best)
        points.append(firsts[j] if best_key is None else nearest_points(plants[j], lines[best])[1])
    pts = gpd.GeoSeries(points, crs=aeqd)
    dist_km = pts.distance(gpd.GeoSeries(plants, crs=aeqd)).to_numpy() / 1000
    pts = pts.to_crs(4326)
    picked_rows = rows[np.array(picks)]
    out.loc[has, "LARGE_HYRIV_ID"] = table["id"][picked_rows]
    out.loc[has, "LARGE_RIVER_DIS"] = table["dis"][picked_rows]
    out.loc[has, "LARGE_LON"], out.loc[has, "LARGE_LAT"] = pts.x.to_numpy(), pts.y.to_numpy()
    out.loc[has, "LARGE_DIST_KM"] = np.round(dist_km, 3)
    return out


# --------------------------------------------------------------------------- #
# Every plant                                                                 #
# --------------------------------------------------------------------------- #
def assign(points, cfg):
    """OUTPUT_COLUMNS for every point (EPSG:4326 GeoSeries), index as ``points``.

    Points are grouped in blocks of ``block_deg`` degrees; every block is one window, the blocks run in
    processes (one per CPU of the job). Points without a location get empty columns (DIS_CHECK no_data).
    """
    global _REACHES, _GRIDS
    # GDAL's raster block cache, per process (default: a share of the node's memory in every worker)
    os.environ["GDAL_CACHEMAX"] = str(int(cfg["gdal_cache_mb"]))
    points = points.to_crs(4326)
    _GRIDS, _REACHES = lattices(cfg), reach_table(cfg)
    valid = (points.notna() & ~points.is_empty).to_numpy()
    lon, lat = np.full(len(points), np.nan), np.full(len(points), np.nan)
    lon[valid], lat[valid] = points[valid].x.to_numpy(), points[valid].y.to_numpy()
    size = float(cfg["block_deg"])
    where = np.flatnonzero(valid)
    blocks = pd.DataFrame({"x": np.floor(lon[where] / size), "y": np.floor(lat[where] / size), "pos": where})
    positions = {key: group["pos"].to_numpy() for key, group in blocks.groupby(["x", "y"])}
    tasks = {key: (lon[pos], lat[pos], cfg) for key, pos in positions.items()}
    logger.info("%d plants in %d blocks of %g degrees", len(where), len(tasks), size)
    executor = partial(ProcessPoolExecutor, mp_context=multiprocessing.get_context("fork"))
    results = run_with_retry(trace_block, tasks, default_cpu_workers(), "discharge", executor_cls=executor)
    out = pd.DataFrame({c: pd.Series([pd.NA] * len(points), dtype=object) for c in OUTPUT_COLUMNS})
    out["DIS_TYPE"], out["DIS_CHECK"] = NONE, NO_DATA
    for key, df in results.items():
        out.iloc[positions[key], :] = df[OUTPUT_COLUMNS].astype(object).to_numpy()
    out = typed(out)
    out.index = points.index
    return out


def typed(df):
    """The column types of the release: reach IDs integers, numbers floats, labels text."""
    df = df.copy()
    for c in ("HYRIV_ID", "FIRST_HYRIV_ID", "LARGE_HYRIV_ID"):
        df[c] = pd.array(pd.to_numeric(df[c], errors="coerce"), dtype="Int64")
    for c in ("RIVER_DIS", "DIS_PATH_KM", "FIRST_RIVER_DIS", "FIRST_LON", "FIRST_LAT", "LARGE_RIVER_DIS",
              "LARGE_LON", "LARGE_LAT", "LARGE_DIST_KM"):  # fmt: skip
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in ("DIS_TYPE", "DIS_CHECK"):
        df[c] = df[c].astype(str)
    return with_wkb(df)


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #
def reach_ids(values):
    """Reach IDs as floats (NaN where none), from numbers or text ('20863803.0', '<NA>': HydroWASTE's in the release)."""
    return pd.to_numeric(pd.Series(np.asarray(values, dtype=object)).astype(str), errors="coerce").to_numpy(float)


def relation(ours, theirs, table, max_hops):
    """How our reach lies to HydroWASTE's: same, downstream (ours below theirs), upstream, other, or none."""
    ours, theirs = reach_ids(ours), reach_ids(theirs)
    out = np.full(len(ours), "no HydroWASTE reach", dtype=object)
    have = ~np.isnan(theirs)
    out[have & np.isnan(ours)] = "ours none"
    both = np.flatnonzero(have & ~np.isnan(ours))
    a, b = ours[both].astype("int64"), theirs[both].astype("int64")
    rel = np.where(a == b, "same reach", "other river").astype(object)

    def below(start, target):  # target reached from start going downstream
        cur, hit = start.copy(), np.zeros(len(start), bool)
        for _ in range(max_hops):
            rows = reach_rows(table, cur)
            cur = np.where(rows >= 0, table["next"][np.maximum(rows, 0)], 0)
            hit |= (cur == target) & (cur != 0)
            if not (cur != 0).any():
                break
        return hit

    differ = a != b
    rel[differ & below(b, a)] = "ours downstream"
    rel[differ & (rel == "other river") & below(a, b)] = "ours upstream"
    out[both] = rel
    return out


def report(df, iso2, hw_reach, cfg):
    """Counts per DIS_TYPE and DIS_CHECK, per country, and both options against HydroWASTE's reach."""
    table = _REACHES
    parts = [df.groupby(["DIS_TYPE", "DIS_CHECK"]).size().rename("plants").reset_index().assign(table="type and check")]
    by_country = pd.crosstab(iso2.fillna("none").to_numpy(), df["DIS_CHECK"].to_numpy())
    by_country = by_country.stack().rename("plants").reset_index()
    by_country.columns = ["country", "DIS_CHECK", "plants"]
    parts.append(by_country.assign(table="country and check"))
    for option in ("FIRST", "LARGE"):
        rel = relation(df[f"{option}_HYRIV_ID"].to_numpy(dtype=object), np.asarray(hw_reach, dtype=object), table,
                       int(cfg["report_max_hops"]))  # fmt: skip
        counts = pd.Series(rel).value_counts().rename("plants").rename_axis("vs_hydrowaste").reset_index()
        parts.append(counts.assign(table=f"{option} vs HydroWASTE"))
    out = pd.concat(parts, ignore_index=True)
    return out[["table", *[c for c in out.columns if c not in ("table", "plants")], "plants"]]


# --------------------------------------------------------------------------- #
# The existing release file                                                   #
# --------------------------------------------------------------------------- #
def patch_release(cfg, release_cfg, dry_run):
    """The columns added to both layers of the release file; HydroWASTE's moved to the HW_ names."""
    path, layers = release_cfg["paths"]["release_filepath"], release_cfg["layers"]
    hw = {old: new for old, new in release_cfg["renames"].items() if old in OUTPUT_COLUMNS}
    fields = list(pyogrio.read_info(path, layer=layers["points"])["fields"])
    already = [new for new in hw.values() if new in fields]
    if already and len(already) != len(hw):
        raise ValueError(f"{path}: only some of {list(hw.values())} are there")
    hw_reach = hw["HYRIV_ID"] if already else "HYRIV_ID"  # first run: HydroWASTE's reach is still HYRIV_ID
    # only the points and three columns while tracing: the worker processes start as copies of this one
    plants = gpd.read_file(path, layer=layers["points"], columns=["WASTE_ID", "ISO_2", hw_reach], engine="pyogrio")
    found = assign(plants.geometry, cfg)
    table = report(found, plants["ISO_2"], plants[hw_reach], cfg)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(table.to_string(index=False))
    ok = found["DIS_CHECK"].isin([PASSED, NOT_NEEDED, NO_RIVER]).mean()
    if ok < float(cfg["min_share_ok"]):  # stop before anything is written
        raise SystemExit(f"only {ok:.1%} of the plants reached a river that passed the check, the sea or a sink "
                         f"(min_share_ok {cfg['min_share_ok']}): nothing written")  # fmt: skip
    if dry_run:
        return
    order = plants["WASTE_ID"].reset_index(drop=True)
    del plants
    areas = gpd.read_file(path, layer=layers["areas"], engine="pyogrio")
    points = gpd.read_file(path, layer=layers["points"], engine="pyogrio")
    for layer in (areas, points):
        if not layer["WASTE_ID"].reset_index(drop=True).equals(order):
            raise ValueError(f"{path}: the two layers do not hold the same plants in the same order")
    if not already:  # first run: HydroWASTE's values keep their HW_ names
        areas, points = areas.rename(columns=hw), points.rename(columns=hw)
    for c in OUTPUT_COLUMNS:
        areas[c], points[c] = found[c].set_axis(areas.index), found[c].set_axis(points.index)
    from .outfall import COLUMNS as OUTFALL_COLUMNS  # here: that module imports this one

    # the outfall's columns (stage outfall_release) only once a file has them; they were read at the discharge
    # columns of before (and HYRIV_ID / RIVER_DIS name the outfall's reach): outfall_release must run again
    columns = [c for c in release_cfg["columns"] if c not in OUTFALL_COLUMNS or c in areas.columns]
    if OUTFALL_COLUMNS[0] in areas.columns:
        logger.warning("%s has the outfall columns: run outfall_release again (they and HYRIV_ID / RIVER_DIS follow "
                       "the discharge columns written now)", path)  # fmt: skip
    areas = areas[[*columns, areas.geometry.name]]
    points = points[[*[c for c in columns if c != "WKT_WWTP"], "WKT_SERVICE_AREA", points.geometry.name]]
    with atomic_output(cfg["paths"]["report"]) as tmp:
        table.to_csv(tmp, index=False)
    with atomic_output(path) as tmp:
        areas.to_file(tmp, driver="GPKG", layer=layers["areas"], engine="pyogrio")
        points.to_file(tmp, driver="GPKG", layer=layers["points"], engine="pyogrio", mode="a")
    print(f"written: {path}, {cfg['paths']['report']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["download", "release"])
    parser.add_argument("--dry-run", action="store_true", help="release: report only, write nothing")
    parser.add_argument("--layers", default="", help="download: only these 3 arc-second layers (comma-separated)")
    args = parser.parse_args()
    cfg = load_config(script_name="discharge")
    if args.command == "download":
        download(cfg, [x.strip() for x in args.layers.split(",") if x.strip()] or None)
    else:
        patch_release(cfg, load_config(script_name="release_export"), args.dry_run)


if __name__ == "__main__":
    configure_logging()
    main()
