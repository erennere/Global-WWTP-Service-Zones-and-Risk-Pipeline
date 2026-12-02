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

Outside WaterGAP 3 the caller's specific discharge (``fallback``, m³/s per km²: HydroRIVERS) times the cell's
upstream area (``upa``), passed on downhill into WaterGAP 3's land; no low flow there. Flag per cell (``FLAGS``): watergap3, watergap3_open (water from land
without a known gain upstream before the next pin: likely too low), hydrorivers. Every window stands alone (the
pins cut the river into pieces), so windows run in parallel and the whole world is the same as the outfalls.
"""

from __future__ import annotations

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
# MERIT Hydro (north of 60°N)                                                 #
# --------------------------------------------------------------------------- #
# MERIT Hydro v1.0.1 (global-hydrodynamics.github.io/MERIT_Hydro): 5° tiles of 6000 x 6000 cells named by their
# lower-left corner (n60e010_dir.tif); flow directions int8 with the ESRI codes (northeast 128 reads -128), 0 a
# river mouth, -1 an inland depression, -9 the ocean; upstream area float32 in km², -9999 the ocean. As unsigned
# bytes: ocean 247, depression 255.
MERIT_OCEAN, MERIT_DEPRESSION, MERIT_MISSING = 247, 255, 250  # 250: no tile there (not a MERIT code)
MERIT_TILE = re.compile(r"([ns]\d{2}[ew]\d{3})_(dir|upa)\.tif")


class Merit:
    """The MERIT Hydro tiles under a folder (any subfolders): windows of the 3 arc-second grid from 180°W, 90°N as
    HydroSHEDS codes. The files are opened once per process."""

    def __init__(self, folder):
        self.tiles, self._open = {}, {}
        if os.path.isdir(folder):
            for root, _, files in os.walk(folder):
                for name in files:
                    m = MERIT_TILE.fullmatch(name)
                    if m:
                        self.tiles[(m[1], m[2])] = os.path.join(root, name)
        self.names = {name for name, layer in self.tiles if layer == "dir" and (name, "upa") in self.tiles}

    @staticmethod
    def tile(lat, lon):
        b, a = 5 * math.floor(lat / 5), 5 * math.floor(lon / 5)
        return f"{'n' if b >= 0 else 's'}{abs(b):02d}{'e' if a >= 0 else 'w'}{abs(a):03d}"

    def covers(self, west, south, east, north):
        """Whether a tile of the window's area is there (else the window is not MERIT's)."""
        return any(self.tile(la, lo) in self.names for la in np.arange(5 * math.floor(south / 5), north, 5)
                   for lo in np.arange(5 * math.floor(west / 5), east, 5))  # fmt: skip

    def _read(self, layer, col0, row0, width, height, fill, dtype):
        out = np.full((height, width), fill, dtype)
        north, west = 90 - row0 * dis.RES_3S, col0 * dis.RES_3S - 180
        south, east = north - height * dis.RES_3S, west + width * dis.RES_3S
        for la in np.arange(5 * math.floor(south / 5), north, 5):
            for lo in np.arange(5 * math.floor(west / 5), east, 5):
                name = self.tile(la, lo)
                if name not in self.names:
                    continue
                path = self.tiles[(name, layer)]
                key = (os.getpid(), path)
                if key not in self._open:
                    self._open[key] = rasterio.open(path)
                src = self._open[key]
                fc, fr = round((src.transform.c + 180) / dis.RES_3S), round((90 - src.transform.f) / dis.RES_3S)
                c0, c1 = max(col0, fc), min(col0 + width, fc + src.width)
                r0, r1 = max(row0, fr), min(row0 + height, fr + src.height)
                if c0 < c1 and r0 < r1:
                    part = src.read(1, window=Window(c0 - fc, r0 - fr, c1 - c0, r1 - r0))
                    out[r0 - row0 : r1 - row0, c0 - col0 : c1 - col0] = part.astype(dtype, copy=False)
        return out

    def read(self, col0, row0, width, height):
        """Flow directions (HydroSHEDS codes: 0 leaves the land, 255 no data), land mask (3 an inland
        depression), upstream area (km², 0 off the land), the sea, and land without a tile."""
        raw = self._read("dir", col0, row0, width, height, -6, "int8").view(np.uint8)  # -6: 250, no tile
        sea, missing = raw == MERIT_OCEAN, raw == MERIT_MISSING
        dirs = raw.copy()
        dirs[sea | missing] = dis.NODATA_DIR
        dirs[raw == MERIT_DEPRESSION] = dis.OUTLET
        msk = np.where(raw == MERIT_DEPRESSION, dis.MSK_INLAND_SINK, 1).astype(np.uint8)
        upa = self._read("upa", col0, row0, width, height, 0, "float32")
        upa[upa < 0] = 0
        return dirs, msk, upa, sea, missing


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


def flow_window(dirs, upa, west, north, res, wg, fallback, open_sources, cfg):
    """Monthly flows on a window of the network: dict ``mean``, ``low`` (m³/s; low NaN outside WaterGAP 3),
    ``flag`` (FLAGS) per cell, and ``pins`` (counts: in the window, kept, dropped for a loss, dropped for a high
    gain, open).

    dirs: flow directions (ESRI D8, 0 leaves the land, 255 no data); upa: upstream area (km²; 0 where not known)
    for choosing the pins; west, north: the window's corner; res: cell size (degrees); wg: load_watergap's cells
    (None: none); fallback: m³/s per km² for cells outside WaterGAP 3 (None: 0); open_sources: cells next to land
    without data (None: none).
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
                "low": np.full(shape, np.nan, "float32"), "flag": np.full(shape, HYDRORIVERS, "uint8"),
                "pins": stats}  # fmt: skip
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
        q_pin = wg["q"][pin_wg].astype("float64")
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
            "flag": flag.reshape(shape), "pins": stats}  # fmt: skip


def pin_summary(stats):
    """One line for the log from the pins counts of many windows."""
    total = pd.DataFrame(stats).sum() if len(stats) else pd.Series(dtype=float)
    return ", ".join(f"{k} {int(v)}" for k, v in total.items())
