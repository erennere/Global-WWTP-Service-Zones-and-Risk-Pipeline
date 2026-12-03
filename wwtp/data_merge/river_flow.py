"""River flow on the HydroSHEDS network from WaterGAP 3: each 5 arc-minute cell's discharge pinned on our rivers.

Settings: config.yaml, section ``river_flow``. Used by option 3 of the discharge location (discharge_dilution,
``flow_source`` watergap3) and by discharge_validation (flows at the real outfalls and at every candidate).

WaterGAP 3 (the WaterGAP 3 team's runs, ``paths.watergap3``: NetCDF with ``discharge`` (year, month, cell) and
the cells' centres ``lat`` / ``lon``; Europe so far) gives the monthly river discharge leaving each 5′ cell
(about 9 km). A 5′ cell holds 100 x 100 cells of the 3 arc-second network (about 90 m) or 20 x 20 of the 15
arc-second one. No runoff, flow directions or upstream areas of WaterGAP 3 are needed. In a window of the network:

1. Pins. In every 5′ cell with WaterGAP 3 data that lies wholly in the window: the cell whose water leaves the 5′
   cell (or the land) with the largest upstream area, at least ``min_anchor_km2``. Its flow is WaterGAP 3's (the
   monthly means over ``years``, times ``to_m3s``).
2. Zones. The land draining to a pin without passing another pin. Its gain per month = the pin's flow minus the
   flow of the pins just upstream, spread evenly over the zone (m³/s per km², never below 0). A zone that takes
   water from outside the window, from land without data (north of 60°N at 3 arc-seconds; ``open_sources``) or
   from land outside WaterGAP 3 is open: its gain is not known.
3. Checks. A pin is dropped (its zone joins the one downstream) when its annual flow is below ``keep_loss_share``
   of the flow of the pins just upstream (WaterGAP 3's river leaves through another 5′ cell than ours), or when
   its zone gains more than ``max_runoff_mm_year`` (WaterGAP 3's large river in a 5′ cell where ours has a
   creek); again until no pin is dropped, at most ``max_rounds`` times. Open zones are not checked.
4. Gain of a 5′ cell: that of its pin's zone; for a 5′ cell without a kept pin or with an open zone the median
   of the 5′ cells around it (3 x 3), else of the window, else the caller's ``fallback`` (HydroRIVERS).
5. Flow at every cell: the gains of the cells upstream added downhill, set to WaterGAP 3's flow at every kept
   pin (open or not). Mean of the months, and the lowest month of that flow (the river's driest month, not the
   sum of the driest months of its tributaries).

North of 60°N (no HydroSHEDS at 3 arc-seconds), and where HydroSHEDS lacks its 3 arc-second accumulation (Sweden
and Norway south of 60°N, north-west Russia), option 3 reads 3 arc-second tiles (``NorthTiles``): Hydrography90m,
downloaded for the release's plants there (``python -m wwtp.data_merge.river_flow download``, rule hydrography90m on
the login node), or MERIT Hydro tiles put into ``paths.north_dir`` by hand. Their upstream area is routed along
their own flow directions (``routed_upa``). ``python -m wwtp.data_merge.river_flow check`` compares the grids'
directions with their accumulation around ``check_points``.

Outside WaterGAP 3 the caller's specific discharge (``fallback``, m³/s per km²: HydroRIVERS) times the cell's
upstream area (``upa``), passed on downhill into WaterGAP 3's land; no low flow there. Flag per cell (``FLAGS``): watergap3, watergap3_open (water from land
without a known gain upstream before the next pin: likely too low), hydrorivers. Every window stands alone (the
pins cut the river into pieces), so windows run in parallel and the whole world is the same as the outfalls.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import warnings

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

from . import discharge as dis

logger = logging.getLogger(__name__)

# Flag per cell
WG3, OPEN, HYDRORIVERS = 0, 1, 2
FLAGS = {WG3: "watergap3", OPEN: "watergap3_open", HYDRORIVERS: "hydrorivers"}
CELLS_PER_DEGREE_5M = 12  # 5 arc-minute cells per degree (the WaterGAP 3 grid)
SECONDS_PER_YEAR = 365.25 * 86400
MONTHS = 12


# --------------------------------------------------------------------------- #
# WaterGAP 3                                                                  #
# --------------------------------------------------------------------------- #
def load_watergap(cfg):
    """The WaterGAP 3 cells: their 5′ row and column from 90°N, 180°W, the monthly means of their discharge over
    ``years`` (m³/s, January first) and a lookup grid (row, column) -> cell. Cells without data are left out."""
    import netCDF4  # only this stage reads NetCDF

    path = cfg["paths"]["watergap3"]
    with netCDF4.Dataset(path) as ds:
        missing = [v for v in ("discharge", "lat", "lon", "year", "month") if v not in ds.variables]
        if missing:
            raise KeyError(f"{path} has no {missing}")
        dims = ds["discharge"].dimensions
        if tuple(dims) != ("year", "month", "cell"):
            raise ValueError(f"{path}: discharge has dimensions {dims}, expected ('year', 'month', 'cell')")
        years, months = np.asarray(ds["year"][:]).astype(int), np.asarray(ds["month"][:]).astype(int)
        lat = np.ma.filled(ds["lat"][:].astype(float), np.nan)
        lon = np.ma.filled(ds["lon"][:].astype(float), np.nan)
        chosen = [int(y) for y in cfg["years"]] if cfg["years"] else years.tolist()  # empty: every year
        unknown = sorted(set(chosen) - set(years.tolist()))
        if unknown:
            raise ValueError(f"{path} has no years {unknown} (it has {years.tolist()})")
        if sorted(months.tolist()) != list(range(1, MONTHS + 1)):
            raise ValueError(f"{path}: months {months.tolist()}, expected 1-12")
        q = np.ma.filled(ds["discharge"][np.flatnonzero(np.isin(years, chosen))].astype("float64"), np.nan)
    clim = np.nanmean(q, axis=0)[np.argsort(months)].T * float(cfg["to_m3s"])  # (cell, month)
    ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(clim).all(axis=1) & (clim >= 0).all(axis=1)
    row5 = np.floor((90 - lat[ok]) * CELLS_PER_DEGREE_5M).astype(np.int64)
    col5 = np.floor((lon[ok] + 180) * CELLS_PER_DEGREE_5M).astype(np.int64)
    r0, c0 = int(row5.min()), int(col5.min())
    grid = np.full((int(row5.max()) - r0 + 1, int(col5.max()) - c0 + 1), -1, np.int64)
    grid[row5 - r0, col5 - c0] = np.arange(row5.size)
    if (np.bincount(grid[grid >= 0], minlength=row5.size) != 1).any():
        raise ValueError(f"{path}: two cells share one 5 arc-minute cell")
    logger.info("WaterGAP 3: %d cells with data (%d without), years %s; mean discharge of the largest %.0f m³/s",
                row5.size, int((~ok).sum()), chosen, float(clim[ok].mean(axis=1).max()))  # fmt: skip
    return {"row5": row5, "col5": col5, "q": clim[ok].astype("float32"), "grid": grid, "r0": r0, "c0": c0,
            "years": chosen}  # fmt: skip


def cells_in_window(wg, north, west, res, height, width):
    """For every cell of the window: the WaterGAP 3 cell it lies in (-1: none), and its 5′ row and column."""
    lat = north - (np.arange(height) + 0.5) * res
    lon = west + (np.arange(width) + 0.5) * res
    r5 = np.floor((90 - lat) * CELLS_PER_DEGREE_5M).astype(np.int64)
    c5 = np.floor((lon + 180) * CELLS_PER_DEGREE_5M).astype(np.int64)
    out = np.full((height, width), -1, np.int32)
    if wg is None:
        return out, r5, c5
    gr, gc = r5 - wg["r0"], c5 - wg["c0"]
    rows, cols = (gr >= 0) & (gr < wg["grid"].shape[0]), (gc >= 0) & (gc < wg["grid"].shape[1])
    if rows.any() and cols.any():
        out[np.ix_(rows, cols)] = wg["grid"][np.ix_(gr[rows], gc[cols])]
    return out, r5, c5


# --------------------------------------------------------------------------- #
# 3 arc-second grids north of 60°N: Hydrography90m (downloaded), MERIT Hydro   #
# --------------------------------------------------------------------------- #
# Hydrography90m (Amatulli et al. 2022, ESSD 14: 4525; CC BY-NC 4.0; from the MERIT Hydro DEM, 85°N-60°S):
# 20° tiles direction_<tile>.tif (GRASS r.watershed: 1 northeast, 2 north, ... counterclockwise ... 8 east;
# negative: the water leaves the computed region, mostly into the sea) and accumulation_<tile>.tif (km²,
# float32; negative where water may come from outside the region). Public download (``download``).
# MERIT Hydro v1.0.1 (Yamazaki et al. 2019): 5° tiles <tile>_dir.tif (int8 ESRI codes, northeast 128 reads -128;
# 0 river mouth, -1 inland depression, -9 ocean) and <tile>_upa.tif (km², float32, -9999 ocean); behind a
# password page, so only used when its tiles have been put into the folder.
GRASS_TO_ESRI = np.zeros(9, np.uint8)
GRASS_TO_ESRI[1:] = [128, 64, 32, 16, 8, 4, 2, 1]
MERIT_OCEAN, MERIT_DEPRESSION = 247, 255  # as unsigned bytes
H90_TILE = re.compile(r"(direction|accumulation)_(h\d{2}v\d{2})\.tif")
MERIT_TILE = re.compile(r"([ns]\d{2}[ew]\d{3})_(dir|upa)\.tif")
NO_TILE = 254  # a cell of the window without a tile (internal; not a code of either grid)


class NorthTiles:
    """The 3 arc-second tiles (Hydrography90m, MERIT Hydro) under a folder (any subfolders): windows of the 3
    arc-second grid from 180°W, 90°N in HydroSHEDS codes. Tiles are placed by their own georeferencing; the
    files are opened once per process."""

    def __init__(self, folder):
        pairs = {}
        if os.path.isdir(folder):
            for root, _, files in os.walk(folder):
                for name in files:
                    h, m = H90_TILE.fullmatch(name), MERIT_TILE.fullmatch(name)
                    if h:
                        pairs.setdefault(("hydrography90m", h[2]), {})[h[1]] = os.path.join(root, name)
                    elif m:
                        layer = {"dir": "direction", "upa": "accumulation"}[m[2]]
                        pairs.setdefault(("merit", m[1]), {})[layer] = os.path.join(root, name)
        self.tiles, self._open = [], {}
        for (kind, name), files in sorted(pairs.items()):
            if {"direction", "accumulation"} <= set(files):
                with rasterio.open(files["direction"]) as src:
                    if not math.isclose(src.transform.a, dis.RES_3S, rel_tol=1e-6):
                        raise ValueError(f"{files['direction']}: cell size {src.transform.a}, expected 3 arc-seconds")
                    b = src.bounds
                self.tiles.append({"kind": kind, "name": name, "files": files,
                                   "bounds": (b.left, b.bottom, b.right, b.top)})  # fmt: skip
        self.kinds = sorted({t["kind"] for t in self.tiles})

    def __bool__(self):
        return bool(self.tiles)

    def overlapping(self, west, south, east, north):
        return [t for t in self.tiles if t["bounds"][0] < east and t["bounds"][2] > west
                and t["bounds"][1] < north and t["bounds"][3] > south]  # fmt: skip

    def covers(self, west, south, east, north):
        """Whether a tile overlaps the window (else the window is not theirs)."""
        return bool(self.overlapping(west, south, east, north))

    def _part(self, tile, layer, col0, row0, width, height):
        path = tile["files"][layer]
        key = (os.getpid(), path)
        if key not in self._open:
            self._open[key] = rasterio.open(path)
        src = self._open[key]
        fc, fr = round((src.transform.c + 180) / dis.RES_3S), round((90 - src.transform.f) / dis.RES_3S)
        c0, c1 = max(col0, fc), min(col0 + width, fc + src.width)
        r0, r1 = max(row0, fr), min(row0 + height, fr + src.height)
        if c0 >= c1 or r0 >= r1:
            return None
        part = src.read(1, window=Window(c0 - fc, r0 - fr, c1 - c0, r1 - r0))
        return part, src.nodata, (slice(r0 - row0, r1 - row0), slice(c0 - col0, c1 - col0))

    def read(self, col0, row0, width, height, grass=GRASS_TO_ESRI):
        """Flow directions (HydroSHEDS codes: 0 leaves the land, 255 no data), land mask (3 an inland sink),
        upstream area (km², 0 off the land), the sea (no data of a tile), land without a tile, and the kind of
        the tiles read. ``grass``: the HydroSHEDS code of each Hydrography90m code (0-8; check tries others)."""
        dirs = np.full((height, width), NO_TILE, np.uint8)
        msk = np.ones((height, width), np.uint8)
        upa = np.zeros((height, width), np.float32)
        north, west = 90 - row0 * dis.RES_3S, col0 * dis.RES_3S - 180
        south, east = north - height * dis.RES_3S, west + width * dis.RES_3S
        tiles = self.overlapping(west, south, east, north)
        for tile in tiles:
            got = self._part(tile, "direction", col0, row0, width, height)
            if got is None:
                continue
            part, nodata, at = got
            empty = dirs[at] == NO_TILE
            if tile["kind"] == "merit":
                raw = part.astype(np.int8).view(np.uint8)
                code = raw.copy()
                code[raw == MERIT_OCEAN] = dis.NODATA_DIR
                code[raw == MERIT_DEPRESSION] = dis.OUTLET
                sink = raw == MERIT_DEPRESSION
            else:
                v = part.astype(np.int64)
                off = (v == nodata) if nodata is not None else np.zeros(v.shape, bool)
                a = np.abs(np.where(off, 0, v))
                code = np.where(a <= 8, grass[np.minimum(a, 8)], 0).astype(np.uint8)
                sink = ~off & (a == 0)  # no direction: the water stays (a depression)
                code[sink] = dis.OUTLET
                code[off] = dis.NODATA_DIR
            dirs[at][empty] = code[empty]
            msk[at][empty & sink] = dis.MSK_INLAND_SINK
            got = self._part(tile, "accumulation", col0, row0, width, height)
            if got is not None:
                area, nodata, at2 = got
                area = np.abs(np.nan_to_num(area.astype(np.float32), nan=0.0))
                if nodata is not None:
                    area[part_nodata(area, nodata)] = 0
                upa[at2][empty] = area[empty]
        missing = dirs == NO_TILE
        sea = (dirs == dis.NODATA_DIR) & ~missing
        dirs[missing] = dis.NODATA_DIR
        upa[dirs == dis.NODATA_DIR] = 0
        return dirs, msk, upa, sea, missing, "+".join(sorted({t["kind"] for t in tiles})) or "none"


def part_nodata(values, nodata):
    """Cells holding the no-data value (also -9999 for MERIT's ocean, which abs() turned positive)."""
    return np.isclose(values, abs(float(nodata))) | np.isclose(values, float(nodata))


# --------------------------------------------------------------------------- #
# Hydrography90m download (rule hydrography90m, login node)                   #
# --------------------------------------------------------------------------- #
def h90_guess(tile):
    """The extent a Hydrography90m tile ID most likely stands for (10° steps from 180°W and 85°N, 20° tiles):
    only the order of the downloads depends on it; tiles are placed by their own georeferencing."""
    h, v = int(tile[1:3]), int(tile[4:6])
    west, north = -180 + 10 * h, 85 - 10 * v
    return west, north - 20, west + 20, north


def lacks_3s(lon, lat, dcfg):
    """Whether HydroSHEDS has flow directions but no accumulation at 3 arc-seconds at each point (Sweden and
    Norway south of 60°N, north-west Russia: grid_check of 3 Dec 2026)."""
    grids = dis.lattices(dcfg)
    out = np.zeros(len(lon), bool)
    cols = np.floor((np.asarray(lon) + 180) / dis.RES_3S).astype(np.int64)
    rows = np.floor((90 - np.asarray(lat)) / dis.RES_3S).astype(np.int64)
    for i, (c, r) in enumerate(zip(cols, rows)):
        if grids[("dir", "3s")].read(c, r, 1, 1)[0, 0] != dis.NODATA_DIR:
            out[i] = grids[("acc", "3s")].read(c, r, 1, 1)[0, 0] == grids[("acc", "3s")].nodata
    return out


def needed_windows(points, cfg, lacking=None):
    """Windows (west, south, east, north) around the plants at or north of ``north_from_lat`` and those of
    ``lacking`` (bool per point: HydroSHEDS lacks data there): what option 3 reads around them (cap, bank, halo)."""
    lat_min = float(cfg["north_from_lat"])
    take = points.y.to_numpy() >= lat_min
    if lacking is not None:
        take |= lacking
    pts = points[take]
    reach = float(cfg["north_window_deg"])
    out = []
    for x, y in zip(pts.x.to_numpy(), pts.y.to_numpy()):
        dx = reach / max(math.cos(math.radians(min(abs(y) + reach, 89.0))), 1e-6)
        out.append((x - dx, y - reach, x + dx, y + reach))
    return out


def download(cfg, release_cfg, dcfg):
    """The Hydrography90m tiles (direction, accumulation) that the plants north of ``north_from_lat`` and those
    where HydroSHEDS lacks the 3 arc-second accumulation (lacks_3s) need, into ``paths.north_dir``/hydrography90m/.
    Tiles already there are kept; every failure is logged and listed in manifest.json there (the plants then stay
    on the 15 arc-second grid, or on HydroSHEDS without its accumulation); nothing stops the run."""
    import geopandas as gpd

    from ..utils import atomic_output, requests_session_with_retries

    h = cfg["hydrography90m"]
    folder = os.path.join(cfg["paths"]["north_dir"], "hydrography90m")
    os.makedirs(folder, exist_ok=True)
    manifest_path = os.path.join(folder, "manifest.json")
    points = gpd.read_file(release_cfg["paths"]["release_filepath"], layer=release_cfg["layers"]["points"],
                           columns=["WASTE_ID"], engine="pyogrio").geometry.to_crs(4326)  # fmt: skip
    points = points[points.notna() & ~points.is_empty]
    south = points.y.to_numpy() < float(cfg["north_from_lat"])
    lacking = np.zeros(len(points), bool)
    lacking[south] = lacks_3s(points.x.to_numpy()[south], points.y.to_numpy()[south], dcfg)
    logger.info("%d plants south of %g°N where HydroSHEDS has no 3 arc-second accumulation", int(lacking.sum()),
                float(cfg["north_from_lat"]))  # fmt: skip
    windows = needed_windows(points, cfg, lacking)
    manifest = {"windows": len(windows), "files": {}, "errors": {}}
    if not windows:
        logger.info(
            "no plant north of %g°N or without HydroSHEDS data: nothing to download", float(cfg["north_from_lat"])
        )
    session = requests_session_with_retries()
    session.headers.update({"User-Agent": h["user_agent"]})
    timeout = (int(h["connect_timeout_seconds"]), int(h["request_timeout_seconds"]))

    def get(layer, tile):
        name = f"{layer}_{tile}.tif"
        target = os.path.join(folder, name)
        if os.path.exists(target) and os.path.getsize(target) > 0:
            manifest["files"][name] = os.path.getsize(target)
            return target
        url = h["url"].format(folder=f"{layer}_tiles20d", file=name)
        try:
            with atomic_output(target) as tmp:
                with session.get(url, timeout=timeout, stream=True) as response:
                    response.raise_for_status()
                    with open(tmp, "wb") as fh:
                        for chunk in response.iter_content(chunk_size=1 << 22):
                            fh.write(chunk)
                with rasterio.open(tmp) as src:  # a page instead of a tile fails here
                    if not math.isclose(src.transform.a, dis.RES_3S, rel_tol=1e-6):
                        raise ValueError(f"cell size {src.transform.a}, expected 3 arc-seconds")
            manifest["files"][name] = os.path.getsize(target)
            logger.info("%s: %d MB", name, os.path.getsize(target) // 2**20)
            return target
        except Exception as err:
            manifest["errors"][name] = f"{type(err).__name__}: {err}"[:500]
            logger.warning("%s not downloaded: %s", name, manifest["errors"][name])
            return None

    def overlaps(bounds):
        return [w for w in windows if bounds[0] < w[2] and bounds[2] > w[0] and bounds[1] < w[3] and bounds[3] > w[1]]

    if windows:
        try:
            listing = session.get(h["tile_list_url"], timeout=timeout)
            listing.raise_for_status()
            tiles = re.findall(r"h\d{2}v\d{2}", listing.text)
        except Exception as err:
            manifest["errors"]["tile_list"] = f"{type(err).__name__}: {err}"[:500]
            logger.warning("tile list not downloaded (%s): trying every tile ID", manifest["errors"]["tile_list"])
            tiles = [f"h{x:02d}v{y:02d}" for y in range(0, 15, 2) for x in range(0, 37, 2)]
        # the likely tiles first; stop once every window's plant lies in a downloaded tile
        tiles = sorted(dict.fromkeys(tiles), key=lambda t: (not overlaps(h90_guess(t)), t))
        centres = [((w[0] + w[2]) / 2, (w[1] + w[3]) / 2) for w in windows]
        covered = np.zeros(len(windows), bool)
        for tile in tiles:
            if covered.all() and not overlaps(h90_guess(tile)):
                break
            path = get("direction", tile)
            if path is None:
                continue
            with rasterio.open(path) as src:
                b = src.bounds
            bounds = (b.left, b.bottom, b.right, b.top)
            manifest.setdefault("bounds", {})[tile] = bounds
            if not overlaps(bounds):
                continue
            get("accumulation", tile)
            for i, (x, y) in enumerate(centres):
                covered[i] |= bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]
        manifest["windows_covered"] = int(covered.sum())
        logger.info("Hydrography90m: %d of %d plant windows in downloaded tiles", int(covered.sum()), len(windows))
    with atomic_output(manifest_path) as tmp, open(tmp, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
    return manifest


# --------------------------------------------------------------------------- #
# Downhill order                                                              #
# --------------------------------------------------------------------------- #
def downstream(dirs):
    """Flat index of the cell each cell drains to (-1: it leaves the window or the land, or has no data)."""
    height, width = dirs.shape
    idx = np.int64 if dirs.size >= 2**31 else np.int32
    rr = np.repeat(np.arange(height, dtype=idx), width)
    nr = rr + dis.DR[dirs.ravel()].astype(idx)
    del rr
    cc = np.tile(np.arange(width, dtype=idx), height)
    nc = cc + dis.DC[dirs.ravel()].astype(idx)
    del cc
    ok = dis.MOVES[dirs.ravel()] & (nr >= 0) & (nr < height) & (nc >= 0) & (nc < width)
    ds = np.full(dirs.size, -1, idx)
    ds[ok] = nr[ok] * width + nc[ok]
    del nr, nc
    into = ds[ok]
    ds[np.flatnonzero(ok)[dirs.ravel()[into] == dis.NODATA_DIR]] = -1  # into a cell without data: it leaves
    return ds


def levels(ds, valid):
    """The cells in downhill order, level by level (a cell comes after every cell draining to it), each level as
    (cells, the cells of it that drain to another, where they drain to). Cells in a loop are left out."""
    n = ds.size
    has = valid & (ds >= 0)
    indeg = np.bincount(ds[has], minlength=n)
    frontier = np.flatnonzero(valid & (indeg == 0))
    out, seen = [], 0
    while frontier.size:
        target = ds[frontier]
        moving = target >= 0
        src, dst = frontier[moving], target[moving]
        out.append((frontier, src, dst))
        seen += frontier.size
        if not dst.size:
            break
        np.subtract.at(indeg, dst, 1)
        cand = np.unique(dst)
        frontier = cand[indeg[cand] == 0]
    if seen < int(valid.sum()):
        logger.warning("%d cells in flow-direction loops left out", int(valid.sum()) - seen)
    return out


def accumulate(order, values, pins=None, pin_values=None):
    """Adds ``values`` (cells x layers) downhill in place. At the ``pins`` (flat cells) the value arriving there
    (with the pin's own) is returned and replaced by ``pin_values`` before it moves on."""
    arriving = None
    if pins is not None:
        slot = np.full(values.shape[0], -1, np.int64)
        slot[pins] = np.arange(pins.size)
        arriving = np.zeros((pins.size, values.shape[1]), values.dtype)
    for cells, src, dst in order:
        if pins is not None:
            here = cells[slot[cells] >= 0]
            if here.size:
                arriving[slot[here]] = values[here]
                values[here] = pin_values[slot[here]]
        if src.size:
            np.add.at(values, dst, values[src])
    return arriving


# --------------------------------------------------------------------------- #
# Flow in a window                                                            #
# --------------------------------------------------------------------------- #
def cell_areas(north, res, height):
    """km² of the window's cells by row (as discharge: the cell's size at its latitude)."""
    lat = north - (np.arange(height) + 0.5) * res
    return (res * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(lat))


def routed_upa(dirs, own_km2, north, res):
    """Upstream area (km²) of every cell of a window along ``dirs``. ``dirs`` and ``own_km2`` (the tiles' own
    upstream area) hold a ring of one cell around the window (``north``: the ring's north edge); a ring cell
    draining into the window brings its own upstream area, nothing else from the ring counts. Returns the
    window's cells. Hydrography90m's accumulation follows several directions per cell (MD8; Amatulli et al.
    2022), its directions one: the pins and the snapping need the area of the directions (grid_check of 3 Dec
    2026: on catchments of 1-50 km² within x2 of each other for 47-85 % of the cells only)."""
    height, width = dirs.shape
    valid = (dirs != dis.NODATA_DIR).ravel()
    ring = np.ones((height, width), bool)
    ring[1:-1, 1:-1] = False
    ring = ring.ravel()
    ds = downstream(dirs)
    to = np.maximum(ds, 0)
    enters = ring & valid & (ds >= 0) & ~ring[to]
    ds[(ring & ~enters) | (~ring & (ds >= 0) & ring[to])] = -1  # the ring passes nothing on; leaving the window
    order = levels(ds, valid)
    values = np.where(valid & ~ring, np.repeat(cell_areas(north, res, height), width), 0.0)
    values[enters] = np.nan_to_num(own_km2.ravel()[enters].astype("float64"))
    values = values[:, None]
    accumulate(order, values)
    return values[:, 0].reshape(height, width)[1:-1, 1:-1].astype("float32")


def zones(order, area, unknown, pins, pin_q):
    """At each pin: the area of its zone (km²), whether water of unknown gain reaches it, and the flow of the
    pins just upstream of it (pins x the columns of ``pin_q``)."""
    base = np.column_stack([area, unknown.astype("float64")])
    arriving = accumulate(order, base, pins, np.zeros((pins.size, 2)))
    dtype = "float32" if pin_q.shape[1] > 1 else "float64"  # monthly layers: float32 (memory)
    upstream = accumulate(order, np.zeros((area.size, pin_q.shape[1]), dtype), pins, pin_q.astype(dtype))
    return arriving[:, 0], arriving[:, 1] > 0, upstream.astype("float64")


def choose_pins(cells, ds, upa, wg_cell, r5, c5, width, full, min_km2):
    """Per WaterGAP 3 cell wholly in the window: the cell leaving it (or the land) with the largest upstream
    area. ``r5`` / ``c5``: the 5′ row of every window row, the 5′ column of every window column."""
    cand = np.flatnonzero(cells & (wg_cell >= 0) & (upa >= min_km2))
    cand = cand[full[wg_cell[cand]]]
    to = ds[cand]
    gone = to < 0
    there = np.where(gone, 0, to)
    leaves = gone | (r5[there // width] != r5[cand // width]) | (c5[there % width] != c5[cand % width])
    cand = cand[leaves]
    if not cand.size:
        return cand, cand
    cand = cand[np.lexsort((-upa[cand], wg_cell[cand]))]
    first = np.r_[True, wg_cell[cand][1:] != wg_cell[cand][:-1]]
    return cand[first], wg_cell[cand[first]]


def fill_gains(gain, local_r5, local_c5):
    """Gains (5′ cells of the window x months, NaN unknown) filled from the 3 x 3 cells around, then the window
    median (still NaN where the window has none)."""
    if not np.isnan(gain).any():
        return gain
    r, c = local_r5 - local_r5.min(), local_c5 - local_c5.min()
    grid = np.full((r.max() + 3, c.max() + 3, gain.shape[1]), np.nan)
    grid[r + 1, c + 1] = gain
    around = np.stack([grid[r + 1 + dr, c + 1 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN neighbourhoods
        near = np.nanmedian(around, axis=0)
        window = np.nanmedian(gain, axis=0)
    out = np.where(np.isnan(gain), near, gain)
    return np.where(np.isnan(out), window[None, :], out)


def flow_window(dirs, upa, west, north, res, wg, fallback, open_sources, cfg, pin_q=None):
    """Monthly flows on a window of the network: dict ``mean``, ``low`` (m³/s; low NaN outside WaterGAP 3),
    ``months`` (rows x columns x 12, m³/s; None without WaterGAP 3 in the window), ``flag`` (FLAGS) per cell,
    ``pins`` (counts: in the window, kept, dropped for a loss, dropped for a high gain, open) and the kept pins
    (``pin_cells`` flat cells, ``pin_mean``, ``pin_low``).

    dirs: flow directions (ESRI D8, 0 leaves the land, 255 no data); upa: upstream area (km²; 0 where not known)
    for choosing the pins; west, north: the window's corner; res: cell size (degrees); wg: load_watergap's cells
    (None: none); fallback: m³/s per km² for cells outside WaterGAP 3 (None: 0); open_sources: cells next to land
    without data (None: none); pin_q: the pins' flow from another source (m³/s per cell, the same in every
    month; None: WaterGAP 3's), the same pins (flow_comparison's check of the method on WaterGAP 2.2).
    """
    height, width = dirs.shape
    n = height * width
    valid = (dirs != dis.NODATA_DIR).ravel()
    stats = {"pins": 0, "kept": 0, "dropped_loss": 0, "dropped_high": 0, "open": 0}
    wg_cell, r5, c5 = cells_in_window(wg, north, west, res, height, width)
    wg_cell = wg_cell.ravel()
    inside = wg_cell >= 0
    other = np.zeros(n, "float32") if fallback is None else np.nan_to_num(fallback.ravel() * upa.ravel())
    if not (inside & valid).any():  # no WaterGAP 3 here: the fallback's flow
        shape = (height, width)
        return {"mean": np.where(valid, other, np.nan).reshape(shape).astype("float32"),
                "low": np.full(shape, np.nan, "float32"), "months": None,
                "flag": np.full(shape, HYDRORIVERS, "uint8"),
                "pins": stats, "pin_cells": np.zeros(0, np.int64), "pin_mean": np.zeros(0),
                "pin_low": np.zeros(0)}  # fmt: skip
    ds = downstream(dirs)
    order = levels(ds, valid)
    area = np.repeat(cell_areas(north, res, height), width).astype("float64")
    per_5m = round(1 / CELLS_PER_DEGREE_5M / res)
    local, local_cell = np.unique(wg_cell[inside], return_inverse=True)  # the window's WaterGAP 3 cells
    full = np.zeros(int(wg_cell.max()) + 1, bool)
    full[local] = np.bincount(local_cell, minlength=local.size) == per_5m**2
    # where water of unknown gain comes from: the window's edge, land without data, land outside WaterGAP 3
    edge = np.zeros((height, width), bool)
    edge[0, :], edge[-1, :], edge[:, 0], edge[:, -1] = True, True, True, True
    unknown = edge.ravel() | ~inside
    if open_sources is not None:
        unknown |= open_sources.ravel()
    unknown &= valid

    pins, pin_wg = choose_pins(valid, ds, upa.ravel(), wg_cell, r5, c5, width, full, float(cfg["min_anchor_km2"]))
    gain = np.full((local.size, MONTHS), np.nan)
    if pins.size:
        if pin_q is None:
            q_pin = wg["q"][pin_wg].astype("float64")
        else:
            q_pin = np.repeat(np.nan_to_num(pin_q.ravel()[pins]).astype("float64")[:, None], MONTHS, axis=1)
        stats["pins"] = int(pins.size)
        kept = np.ones(pins.size, bool)
        r_max = float(cfg["max_runoff_mm_year"]) / 1000 * 1e6 / SECONDS_PER_YEAR  # m³/s per km²
        keep_loss = float(cfg["keep_loss_share"])
        for _ in range(int(cfg["max_rounds"])):
            at = np.flatnonzero(kept)
            zone, is_open, upstream = zones(order, area, unknown, pins[at], q_pin[at].mean(axis=1)[:, None])
            own = q_pin[at].mean(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                runoff = np.maximum(own - upstream[:, 0], 0) / zone
            loss = ~is_open & (upstream[:, 0] > 0) & (own < keep_loss * upstream[:, 0])
            high = ~is_open & (runoff > r_max)
            if not (loss | high).any():
                break
            stats["dropped_loss"] += int(loss.sum())
            stats["dropped_high"] += int((high & ~loss).sum())
            kept[at[loss | high]] = False
        at = np.flatnonzero(kept)
        zone, is_open, upstream = zones(order, area, unknown, pins[at], q_pin[at])
        stats["kept"], stats["open"] = int(at.size), int(is_open.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            g = np.maximum(q_pin[at] - upstream, 0) / zone[:, None]
        good = ~is_open & (zone > 0)
        gain[np.searchsorted(local, pin_wg[at][good])] = g[good]
        pins, pin_q = pins[at], q_pin[at]
    else:
        pin_q = np.zeros((0, MONTHS))
    months = np.zeros((n, MONTHS), "float32")  # local gain per cell (m³/s), then the flow
    gain = fill_gains(gain, wg["row5"][local], wg["col5"][local]).astype("float32")
    area_in = area[inside].astype("float32")
    spec = np.zeros(area_in.size, "float32") if fallback is None else np.nan_to_num(fallback.ravel()[inside])
    for m in range(MONTHS):  # no gain known in the window: the fallback's
        g = gain[local_cell, m]
        months[inside, m] = np.where(np.isnan(g), spec, g) * area_in
    # fixed: WaterGAP 3 at the pins, the fallback's flow (with its own upstream area) outside WaterGAP 3
    outside = np.flatnonzero(valid & ~inside)
    fixed = np.concatenate([pins, outside])
    fixed_q = np.vstack([pin_q.astype("float32"), np.repeat(other[outside].astype("float32")[:, None], MONTHS, 1)])
    accumulate(order, months, fixed, fixed_q)
    reached = unknown.astype("float64")[:, None]  # water of unknown gain, until the next pin
    accumulate(order, reached, pins, np.zeros((pins.size, 1)))
    flag = np.where(~inside, HYDRORIVERS, np.where(reached[:, 0] > 0, OPEN, WG3)).astype("uint8")
    mean = np.where(valid, months.mean(axis=1), np.nan)
    low = np.where(valid & inside, months.min(axis=1), np.nan)
    shape = (height, width)
    return {"mean": mean.reshape(shape).astype("float32"), "low": low.reshape(shape).astype("float32"),
            "months": months.reshape(height, width, MONTHS), "flag": flag.reshape(shape), "pins": stats,
            "pin_cells": pins.astype(np.int64),
            "pin_mean": pin_q.mean(axis=1), "pin_low": pin_q.min(axis=1)}  # fmt: skip


# --------------------------------------------------------------------------- #
# Check of the 3 arc-second grids (python -m wwtp.data_merge.river_flow check)  #
# --------------------------------------------------------------------------- #
# Hydrography90m direction codes read other ways (the HydroSHEDS code of codes 1-8): which one routes the water
# to the tiles' own accumulation
GRASS_VARIANTS = {
    "r.watershed (1 NE, counterclockwise)": [128, 64, 32, 16, 8, 4, 2, 1],
    "1 E, counterclockwise": [1, 128, 64, 32, 16, 8, 4, 2],
    "1 NE, clockwise": [128, 1, 2, 4, 8, 16, 32, 64],
    "north and south swapped": [2, 4, 8, 16, 32, 64, 128, 1],
}


def routed_check(dirs, own_km2, north, res, max_km2=50.0, margin=0.25):
    """The area routed through ``dirs`` against the grid's own upstream area ``own_km2``, on the cells of 1 to
    ``max_km2`` km² away from the window's edge (``margin`` of each side): their catchments lie in the window."""
    height, width = dirs.shape
    valid = (dirs != dis.NODATA_DIR).ravel()
    ds = downstream(dirs)
    order = levels(ds, valid)
    seen = sum(cells.size for cells, _, _ in order)
    routed = np.repeat(cell_areas(north, res, height), width)[:, None].astype("float64")
    routed[~valid] = 0
    accumulate(order, routed)
    rr, cc = np.divmod(np.arange(dirs.size), width)
    inner = (
        (rr >= margin * height) & (rr < (1 - margin) * height) & (cc >= margin * width) & (cc < (1 - margin) * width)
    )
    own = own_km2.ravel().astype("float64")
    sel = valid & inner & (own >= 1) & (own <= max_km2)
    ratio = routed[sel, 0] / own[sel]
    out = {"land_cells": int(valid.sum()), "loop_cells": int(valid.sum()) - seen, "cells_checked": int(sel.sum())}
    if sel.any():
        out |= {"median_routed_over_own": float(np.median(ratio)),
                "within_10pct": float((np.abs(ratio - 1) <= 0.1).mean()),
                "within_x2": float(((ratio >= 0.5) & (ratio <= 2)).mean())}  # fmt: skip
    return out


def check(cfg, dcfg):
    """Around every ``check_points``: HydroSHEDS at 3 arc-seconds (land at 15 arc-seconds without 3 arc-second
    directions or accumulation, which files hold data there, routed area against its accumulation) and the
    Hydrography90m tiles (raw direction values, routed area against the tiles' accumulation for every
    GRASS_VARIANTS). One row per place and grid into ``paths.check_csv``; printed."""
    grids = dis.lattices(dcfg)
    tiles = NorthTiles(cfg["paths"]["north_dir"])
    half = float(cfg["check_window_deg"])
    rows = []
    for name, (lon, lat) in cfg["check_points"].items():
        dlon = half / max(math.cos(math.radians(abs(lat))), 1e-6)
        col0 = math.floor((lon - dlon + 180) / dis.RES_3S / dis.FACTOR) * dis.FACTOR
        row0 = math.floor((90 - lat - half) / dis.RES_3S / dis.FACTOR) * dis.FACTOR
        width = math.ceil(2 * dlon / dis.RES_3S / dis.FACTOR) * dis.FACTOR
        height = math.ceil(2 * half / dis.RES_3S / dis.FACTOR) * dis.FACTOR
        north = 90 - row0 * dis.RES_3S
        base = {"place": name, "lon": lon, "lat": lat}
        # HydroSHEDS, 3 arc-seconds
        f = dis.FACTOR
        dir15 = grids[("dir", "15s")].read(col0 // f, row0 // f, width // f, height // f)
        land = np.repeat(np.repeat(dir15 != dis.NODATA_DIR, f, axis=0), f, axis=1)
        dirs = grids[("dir", "3s")].read(col0, row0, width, height)
        acc = grids[("acc", "3s")].read(col0, row0, width, height)
        has_dir, has_acc = dirs != dis.NODATA_DIR, acc != grids[("acc", "3s")].nodata
        by_file = []
        for layer in ("dir", "acc"):
            lattice = grids[(layer, "3s")]
            for path in lattice.files:
                part = dis.Lattice([path], dis.RES_3S).read(col0, row0, width, height)
                k = int((part != lattice.nodata).sum())
                if k:
                    by_file.append(f"{layer}:{os.path.basename(path)}={k}")
        row = base | {"grid": "hydrosheds 3s", "land15_cells": int(land.sum()),
                      "land15_without_dir3": float((land & ~has_dir).sum() / max(land.sum(), 1)),
                      "dir3_without_acc3": float((has_dir & ~has_acc).sum() / max(has_dir.sum(), 1)),
                      "files_with_data": " ".join(by_file) or "none"}  # fmt: skip
        if has_dir.any():
            lat3 = north - (np.arange(height) + 0.5) * dis.RES_3S
            cell_km2 = (dis.RES_3S * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(lat3))
            own = np.where(has_acc, acc, 0).astype("float64") * cell_km2[:, None]
            row |= routed_check(dirs, own, north, dis.RES_3S)
        rows.append(row)
        # Hydrography90m / MERIT tiles
        west, south = col0 * dis.RES_3S - 180, north - height * dis.RES_3S
        over = tiles.overlapping(west, south, west + width * dis.RES_3S, north) if tiles else []
        if not over:
            rows.append(base | {"grid": "north tiles", "files_with_data": "no tile"})
            continue
        values = []
        for tile in over:
            got = tiles._part(tile, "direction", col0, row0, width, height)
            if got is not None:
                part, nodata, _ = got
                v, k = np.unique(part, return_counts=True)
                top = np.argsort(-k)[:14]
                values.append(f"{tile['name']} {part.dtype} nodata={nodata}: "
                              + " ".join(f"{v[i]}:{k[i]}" for i in sorted(top)))  # fmt: skip
        for variant, codes in GRASS_VARIANTS.items():
            grass = np.zeros(9, np.uint8)
            grass[1:] = codes
            d, _, upa, sea, missing, kind = tiles.read(col0, row0, width, height, grass=grass)
            rows.append(base | {"grid": f"{kind}: {variant}", "files_with_data": " | ".join(values),
                                "land15_cells": int(land.sum()),
                                "land15_without_dir3": float((land & missing).sum() / max(land.sum(), 1))}
                        | routed_check(d, upa, north, dis.RES_3S))  # fmt: skip
    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print(table.drop(columns=["files_with_data"]).round(3).to_string(index=False))
    path = cfg["paths"]["check_csv"]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    table.to_csv(path, index=False)
    print(f"written: {path}")
    return table


def pin_summary(stats):
    """One line for the log from the pins counts of many windows."""
    total = pd.DataFrame(stats).sum() if len(stats) else pd.Series(dtype=float)
    return ", ".join(f"{k} {int(v)}" for k, v in total.items())


def main():
    parser = argparse.ArgumentParser(description="River flow: download the 3 arc-second tiles north of 60°N")
    parser.add_argument("command", choices=["download", "check"])
    args = parser.parse_args()
    from ..starter import load_config

    if args.command == "check":
        check(load_config(script_name="river_flow"), load_config(script_name="discharge"))
        return
    download(load_config(script_name="river_flow"), load_config(script_name="release_export"),
             load_config(script_name="discharge"))  # fmt: skip


if __name__ == "__main__":
    from ..utils import configure_logging

    configure_logging()
    main()
