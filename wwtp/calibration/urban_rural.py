"""Urban and rural served shares of the service-area stand-in, and calibrations that use JMP's urban and rural values.

The radius rule of ``connection_radius`` is tuned so that each country's served share equals JMP's share
of people whose sewage reaches treatment (``san_sew_sm_t``). JMP gives that share also for urban and for
rural people (``san_sew_sm_u``, ``san_sew_sm_r``; national urban definitions, urban share ``prop_u``). Where
few people are connected, nearly all of them live in towns, so a radius that only matches the total can
serve the wrong people: rural people around the plants in place of the town people the plants serve. This
module measures how the stand-in splits its served people into urban and rural, and fits and checks
calibrations that use the split.

**Urban cells.** National urban definitions differ, so a country's 1 km cells are ranked from the most
urban down and the cells that hold JMP's urban share of its people are urban ("harmonised" with the
national definition). Two rankings: ``density`` (people per km2) and ``smod`` (GHS-SMOD class first:
urban centre, dense, semi-dense and suburban urban cluster, rural cluster, low and very low density rural;
density within a class). GHS-SMOD's own urban class (code >= 21, not harmonised) is kept as a check.

**Thresholds.** The stand-in of ``connection_radius`` (1 km cells, each to the plant with the smallest
distance / sqrt(size), served inside that plant's circle ``min(r10k * (k * size / 10,000) ** e, max_buffer)``)
serves a cell exactly when ``r10k * k ** e >= t``, with the cell's threshold ``t = distance / (size /
10,000) ** e`` (km; none beyond max_buffer). So the people per rank and threshold give every served share
of every rule, national scale k and urban cut without another pass over the cells.

Commands (``python -m wwtp.calibration.urban_rural <command>``; settings: section ``urban_rural``)::

    fetch       GHS-SMOD: the zip ``smod_url``, its GeoTIFF named like the zip (1 km Mollweide) -> paths.smod_dir
    histograms  per country with plants and a WorldPop raster of ``year``: people by rank percentile and
                threshold bin, for both rankings and by SMOD class, and the density of every rank bin
                (ur_histograms.npz, ur_countries.csv); the
                cells of the plants in real catchments with plant_check's units (ur_plant_cells.npz,
                ur_units.csv, ur_matches.csv); the census localities of ``district_references`` with their
                thresholds (ur_localities.csv.gz); connection_radius' reference_table.csv; all in
                urban_rural_results.zip
    fit         the calibrations of ``fit_methods`` for every ranking of ``fit_rankings`` (fit on all
                countries and with each SDG region left out), their errors against JMP total, urban and rural
                (ur_fit_countries.csv, ur_fit_summary.csv), on the real catchments (ur_fit_plants.csv) and
                the census localities (ur_fit_districts.csv), and the served urban and rural shares of the
                released rule (ur_released.csv)

Methods of ``fit``: per country the r10k it needs (divided by k ** e, k the national size scale), then
``log r10k = a + b logit(C) + c log(A)`` by least squares (A the settled area, capped at ``cap_km``):

    total       served share = JMP total; C = total (the released calibration)
    urban       urban served share = JMP urban; C = urban
    joint       one r10k for the least squares of urban and rural served people against JMP; C = total
    two_reach   urban cells with r10k from urban served share = JMP urban (C = urban), rural cells with
                their own r10k from rural served share = JMP rural (C = rural)
    fringe      one r10k from urban served share = JMP urban (C = urban); inside the circle a rural cell is
                served only within the fringe width g of the urban fabric or of its own plant, g from rural
                served share = JMP rural (log g = a + b logit(C rural) + c log(A)). A town's plant thus serves
                the peri-urban fringe on every side of the town, not only the rural cells near the plant
                (two_reach measures the rural reach from the plant), and a village plant its village.
    total_trim, joint_trim
                the r10k of total or joint; where it serves more of a country's rural people than JMP
                reports, rural cells are served only within a fringe width solved for that country from JMP
                rural (as k is solved from JMP total); elsewhere every cell of the circle
    country     no rule: each country's own r10k from JMP urban (JMP total without the split), capped at
                ``cap_km``; the released rule where that r10k lies outside the grid (``fit_grid_km``)
    country_trim
                country, with the trim of total_trim (the calibration of the service areas of
                create_voronoi.radius_calibration.combined_25_ur, Eren 9 Dec 2026)

Countries without JMP's urban and rural values use the total in every method. ``country`` and the trims
set values per country from JMP, so JMP cannot test them; the real catchments and the census localities
can (``ur_fit_plants.csv``, ``ur_fit_districts.csv``).

``fit`` also writes the per-country r10k and fringe width of ``country_method`` (ranking ``country_ranking``):
ur_country_radius.csv, and ur_country_radius.yaml in the form of create_voronoi.radius_calibration
(``by_country``, ``rural_fringe_km``).

    masks       per country of create_voronoi.radius_calibration[mask_size_measure].rural_fringe_km: the
                land a rural service area may keep, the urban cells (ranking ``country_ranking``, JMP's urban
                share of the people) and every 1 km block whose centre lies within the fringe width of an
                urban cell's centre, as polygons (paths.near_town; near_town_status.csv). create_voronoi
                adds the plant's own disc of that width.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.windows import Window
from scipy.spatial import cKDTree

from ..pop_validation_scripts.national_data import source_path
from ..starter import load_config
from ..utils import atomic_output, configure_logging, get_iso_codes, requests_session_with_retries
from .connection_radius import (
    EARTH_RADIUS_M,
    aggregate_cells,
    block_area_km2,
    block_grid,
    fit_linear,
    load_plants,
    logit,
    raster_for_year,
    read_references,
    sphere_xyz,
    weighted_nearest,
)
from .service_radius import class_balanced_error

logger = logging.getLogger(__name__)

HISTOGRAMS = "ur_histograms.npz"
PLANT_CELLS = "ur_plant_cells.npz"
RESULT_FILES = (
    HISTOGRAMS,
    "ur_countries.csv",
    "ur_plants.csv",
    PLANT_CELLS,
    "ur_units.csv",
    "ur_matches.csv",
    "ur_reference_status.csv",
    "ur_localities.csv.gz",
    "reference_table.csv",
)
RANKINGS = ("density", "smod")
METHODS = ("total", "urban", "joint", "two_reach", "fringe", "total_trim", "joint_trim", "country", "country_trim")


# --------------------------------------------------------------------------- #
# GHS-SMOD                                                                    #
# --------------------------------------------------------------------------- #
def smod_member(names, zip_url):
    """The settlement-model GeoTIFF of the zip: the one named like the zip (the zip also holds other files)."""
    stem = os.path.splitext(os.path.basename(zip_url))[0]
    tifs = [m for m in names if m.lower().endswith(".tif")]
    named = [m for m in tifs if os.path.splitext(os.path.basename(m))[0] == stem]
    if len(named) == 1:
        return named[0]
    if len(tifs) == 1:
        return tifs[0]
    raise ValueError(f"{zip_url}: no single GeoTIFF named {stem}.tif in the zip; its files: {names}")


def check_smod(path):
    """Stop unless ``path`` is a 1 km projected raster of integer classes (GHS-SMOD)."""
    with rasterio.open(path) as src:
        res = (abs(src.transform.a), abs(src.transform.e))
        if src.crs is None or src.crs.is_geographic or not all(abs(r - 1000.0) < 1.0 for r in res):
            raise ValueError(f"{path}: expected a 1 km projected raster (World Mollweide), got {src.crs} at {res}")
        if not np.issubdtype(np.dtype(src.dtypes[0]), np.integer):
            raise ValueError(f"{path}: expected integer settlement classes, got {src.dtypes[0]}")
        logger.info("GHS-SMOD raster: %d x %d cells, %s, nodata %s", src.width, src.height, src.dtypes[0], src.nodata)


def fetch_smod(cfg):
    """Download the GHS-SMOD zip ``smod_url`` (kept in smod_dir) and extract its GeoTIFF.

    Every step is logged, so a failure shows how far it got.
    """
    folder = cfg["paths"]["smod_dir"]
    os.makedirs(folder, exist_ok=True)
    session = requests_session_with_retries()
    timeout = int(cfg["request_timeout_seconds"])
    url = cfg["smod_url"]
    zip_path = os.path.join(folder, os.path.basename(url))
    if os.path.exists(zip_path) and zipfile.is_zipfile(zip_path):
        logger.info("zip already downloaded: %s", zip_path)
    else:
        logger.info("downloading %s", url)
        with session.get(url, timeout=timeout, stream=True) as response:
            response.raise_for_status()
            logger.info(
                "content type %s", response.headers["Content-Type"] if "Content-Type" in response.headers else "-"
            )
            with atomic_output(zip_path) as tmp:
                with open(tmp, "wb") as f:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                if not zipfile.is_zipfile(tmp):  # not kept: a rerun downloads again
                    with open(tmp, "rb") as f:
                        head = f.read(300)
                    raise ValueError(
                        f"{url}: the download is not a zip ({os.path.getsize(tmp)} bytes), it begins {head!r}"
                    )
        logger.info("downloaded %d bytes", os.path.getsize(zip_path))
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        logger.info("zip holds: %s", names)
        member = smod_member(names, url)
        with atomic_output(smod_path(cfg)) as tmp, open(tmp, "wb") as f:
            f.write(archive.read(member))
    check_smod(smod_path(cfg))
    logger.info("GHS-SMOD: %s -> %s", member, smod_path(cfg))


def smod_path(cfg):
    return os.path.join(cfg["paths"]["smod_dir"], "ghs_smod.tif")


def smod_at(path, lon, lat, strip_rows):
    """GHS-SMOD class at each point (0 where the raster has no value or the point lies outside it).

    The raster is read in strips of ``strip_rows`` rows over the points' columns, so a wide country never
    loads the whole band.
    """
    out = np.zeros(len(lon), dtype=np.int16)
    if len(lon) == 0:
        return out
    with rasterio.open(path) as src:
        x, y = Transformer.from_crs("EPSG:4326", src.crs.to_wkt(), always_xy=True).transform(
            np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        )
        # the inverse transform written out: `~t * (x, y)` and `~t @ (x, y)` each fail on one affine release
        inv = ~src.transform
        x, y = np.asarray(x), np.asarray(y)
        col, row = inv.a * x + inv.b * y + inv.c, inv.d * x + inv.e * y + inv.f
        row, col = np.floor(row).astype(np.int64), np.floor(col).astype(np.int64)
        inside = (row >= 0) & (row < src.height) & (col >= 0) & (col < src.width)
        nodata = src.nodata
        idx = np.flatnonzero(inside)
        if len(idx) == 0:
            return out
        c0, c1 = int(col[idx].min()), int(col[idx].max()) + 1
        for r0 in range(int(row[idx].min()), int(row[idx].max()) + 1, strip_rows):
            pick = idx[(row[idx] >= r0) & (row[idx] < r0 + strip_rows)]
            if len(pick) == 0:
                continue
            band = src.read(1, window=Window(c0, r0, c1 - c0, min(strip_rows, src.height - r0)))
            values = band[row[pick] - r0, col[pick] - c0].astype(np.int16)
            if nodata is not None:
                values[values == nodata] = 0
            out[pick] = np.maximum(values, 0)
    return out


# --------------------------------------------------------------------------- #
# Histograms                                                                  #
# --------------------------------------------------------------------------- #
def threshold_edges(spec):
    """Bin edges (km) of the thresholds: geometric from start to stop."""
    return np.geomspace(float(spec["start"]), float(spec["stop"]), int(spec["count"]))


def rank_share(people, order):
    """Each cell's position in ``order`` (most urban first) as the share of people up to its middle."""
    sorted_people = people[order]
    cum = np.cumsum(sorted_people)
    q = np.empty(len(people))
    q[order] = (cum - sorted_people / 2.0) / cum[-1]
    return q


def cell_ranks(people, density, smod, smod_classes):
    """Rank shares q (0 most urban, 1 least) by density and by SMOD class first, then density."""
    by_density = np.argsort(-density, kind="stable")
    class_rank = np.full(len(smod), len(smod_classes), dtype=np.int64)
    for i, code in enumerate(smod_classes):
        class_rank[smod == code] = i
    by_smod = np.lexsort((-density, class_rank))
    return {"density": rank_share(people, by_density), "smod": rank_share(people, by_smod)}


def thresholds(dist_m, size, winner, exponent, max_buffer_m):
    """Threshold r10k (km) of each cell: served when r10k * k ** e >= t; inf beyond max_buffer."""
    t = dist_m / 1000.0 / (size[winner] / 1e4) ** exponent
    return np.where(dist_m <= max_buffer_m, t, np.inf)


def histogram(index, bins_index, t, people, edges):
    """People per (index, threshold bin): index in [0, bins_index), threshold bins [0, len(edges)]."""
    t_bin = np.searchsorted(edges, t, side="right")
    n_t = len(edges) + 1
    flat = np.bincount(index * n_t + t_bin, weights=people, minlength=bins_index * n_t)
    return flat.reshape(bins_index, n_t)


def urban_distance_km(cells, urban, points):
    """Distance (km) from each of ``points`` to the nearest urban cell centre; inf without urban cells."""
    if not urban.any():
        return np.full(len(points), np.inf)
    return cKDTree(cells[urban]).query(points)[0] / 1000.0


def country_histograms(iso2, raster, plants, settings, keep_uids, localities, urban_share):
    """One country's histograms, summary, the cells of the plants in ``keep_uids`` and its localities.

    With JMP's ``urban_share`` (NaN: no split) also, per ranking, the rural cells (rank >= urban share) by
    fringe distance and threshold: fringe distance = the smaller of the distance to the nearest urban cell
    and to the cell's own plant, so a rural cell next to the town, on any side of it, or next to a village
    plant counts as near.
    """
    lon, lat, people = aggregate_cells(raster, settings["aggregate_cells"])
    area = block_area_km2(raster, settings["aggregate_cells"], lat)
    density = people / area
    smod = smod_at(settings["smod_path"], lon, lat, settings["smod_strip_rows"])
    q = cell_ranks(people, density, smod, settings["smod_classes"])
    n_q, edges = settings["rank_bins"], settings["edges"]
    q_bin = {name: np.minimum((value * n_q).astype(np.int64), n_q - 1) for name, value in q.items()}
    class_index = np.full(len(smod), len(settings["smod_classes"]), dtype=np.int64)
    for i, code in enumerate(settings["smod_classes"]):
        class_index[smod == code] = i
    cells = sphere_xyz(lon, lat)
    tree = cKDTree(sphere_xyz(plants["lon"], plants["lat"]))
    split = bool(np.isfinite(urban_share))
    fringe_edges = settings["fringe_edges"]
    n_g = len(fringe_edges) + 1
    urban_of = {name: q[name] < (urban_share if split else 1.0) for name in RANKINGS}
    # distance of every cell to the urban fabric (0 for the urban cells themselves)
    to_urban = {}
    for name in RANKINGS:
        d = np.zeros(len(people))
        rural = ~urban_of[name]
        if split and rural.any():
            d[rural] = urban_distance_km(cells, urban_of[name], cells[rural])
        to_urban[name] = d
    summary = {
        "iso2": iso2,
        "urban_share": float(urban_share),
        **{f"urban_people_{name}": float(people[urban_of[name]].sum()) for name in RANKINGS},
        "total_people": float(people.sum()),
        "n_cells": int(len(people)),
        "settled_km2": float(area.sum()),
        **{f"people_smod_{code}": float(people[smod == code].sum()) for code in [*settings["smod_classes"], 0]},
    }
    hist = {"density": [], "smod": [], "smod_class": [], "fringe_density": [], "fringe_smod": []}
    uids = plants["SITE_UID"].to_numpy()
    keep = np.isin(uids, keep_uids)
    kept, keep_cells = {}, None
    point_rows = None
    if localities is not None:
        point_xyz = sphere_xyz(localities["lon"], localities["lat"])
        nearest_cell = cKDTree(cells).query(point_xyz)[1]
        point_rows = {
            "q_density": q["density"][nearest_cell],
            "q_smod": q["smod"][nearest_cell],
            "smod": smod_at(settings["smod_path"], localities["lon"], localities["lat"], settings["smod_strip_rows"]),
        }
        for name in RANKINGS:  # 0 where the locality's cell is urban
            point_rows[f"f_{name}"] = np.where(
                urban_of[name][nearest_cell], 0.0, urban_distance_km(cells, urban_of[name], point_xyz) if split else 0.0
            )
    for measure in settings["size_measures"]:
        size = plants[f"size_{measure}"].to_numpy(dtype=float)
        winner, dist = weighted_nearest(tree, cells, size, settings["candidate_plants"])
        t = thresholds(dist, size, winner, settings["radius_exponent"], settings["max_buffer"])
        hist["density"].append(histogram(q_bin["density"], n_q, t, people, edges))
        hist["smod"].append(histogram(q_bin["smod"], n_q, t, people, edges))
        hist["smod_class"].append(histogram(class_index, len(settings["smod_classes"]) + 1, t, people, edges))
        for name in RANKINGS:
            rural = ~urban_of[name]
            fringe = np.minimum(to_urban[name][rural], dist[rural] / 1000.0)
            g_bin = np.searchsorted(fringe_edges, fringe, side="right")
            hist[f"fringe_{name}"].append(histogram(g_bin, n_g, t[rural], people[rural], edges))
        if keep.any():
            if keep_cells is None:  # the cells the kept plants win under the first measure
                keep_cells = np.flatnonzero(keep[winner] & np.isfinite(t))
                kept = {
                    "people": people[keep_cells],
                    "q_density": q["density"][keep_cells],
                    "q_smod": q["smod"][keep_cells],
                    "smod": smod[keep_cells],
                    **{f"f_{name}": to_urban[name][keep_cells] for name in RANKINGS},
                }
            kept[f"t_{measure}"] = t[keep_cells]
            kept[f"d_{measure}"] = dist[keep_cells] / 1000.0
            kept[f"uid_{measure}"] = uids[winner[keep_cells]]
        if point_rows is not None:
            p_winner, p_dist = weighted_nearest(tree, point_xyz, size, settings["candidate_plants"])
            point_rows[f"t_{measure}"] = thresholds(
                p_dist, size, p_winner, settings["radius_exponent"], settings["max_buffer"]
            )
            point_rows[f"d_{measure}"] = p_dist / 1000.0
    out_hist = {name: np.stack(values).astype(np.float32) for name, values in hist.items()}
    # people-weighted density (people per km2) of every rank bin: lets a later fit try a reach that grows
    # or shrinks with density instead of a step at the urban cut
    out_hist["density_by_rank"] = np.stack(
        [
            np.bincount(q_bin[name], weights=people * density, minlength=n_q)
            / np.maximum(np.bincount(q_bin[name], weights=people, minlength=n_q), 1e-12)
            for name in RANKINGS
        ]
    ).astype(np.float32)
    points = None if localities is None else localities.assign(**point_rows)
    return summary, out_hist, kept, points


def compute_histograms(cfg):
    """All outputs of ``histograms`` (see module docstring) and urban_rural_results.zip."""
    from .plant_check import build_references, plant_points, read_localities

    out_dir = cfg["paths"]["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    plants = load_plants(cfg)
    plants["SITE_UID"] = np.arange(len(plants))
    _, alpha_2_to_3, _, _ = get_iso_codes()
    measures = list(cfg["size_measures"])
    edges = threshold_edges(cfg["threshold_edges_km"])
    settings = {
        "aggregate_cells": int(cfg["aggregate_cells"]),
        "candidate_plants": int(cfg["candidate_plants"]),
        "size_measures": measures,
        "radius_exponent": float(cfg["radius_exponent"]),
        "max_buffer": float(cfg["max_buffer"]),
        "rank_bins": int(cfg["rank_bins"]),
        "edges": edges,
        "smod_path": smod_path(cfg),
        "smod_classes": [int(c) for c in cfg["smod_classes"]],
        "smod_strip_rows": int(cfg["smod_strip_rows"]),
        "fringe_edges": np.asarray(cfg["fringe_edges_km"], dtype=float),
    }
    jmp = read_jmp_urban_rural(
        cfg["paths"]["jmp"], cfg["jmp_series"], int(cfg["year"]), int(cfg["reference_max_year_gap"])
    )
    urban_share = jmp[jmp["has_split"]].set_index("iso3")["urban_share"]

    units, matches, status = build_references(cfg, load_config(script_name="sweep_validation"), plant_points(plants))
    keep_uids = matches["SITE_UID"].unique()
    localities = {}
    for name, spec in cfg["district_references"].items():
        path = source_path(cfg, spec["source"], spec["file"])
        if not os.path.exists(path):  # as in plant_check: a missing census file is listed, not fatal
            status = pd.concat(
                [
                    status,
                    pd.DataFrame([{"reference": name, "iso2": spec["iso2"], "status": f"not downloaded: {path}"}]),
                ],
                ignore_index=True,
            )
            logger.warning("%s: not downloaded: %s", name, path)
            continue
        localities[spec["iso2"]] = read_localities(path, spec).assign(reference=name, iso2=spec["iso2"])

    jobs, rows = {}, []
    for iso2, group in plants.groupby("iso2"):
        raster = raster_for_year(iso2, cfg["paths"]["pop_tif_dir"], cfg["year"])
        rows.append(
            {
                "iso2": iso2,
                "iso3": alpha_2_to_3[iso2] if iso2 in alpha_2_to_3 else "",
                "n_plants": int(len(group)),
                **{f"sum_size_{m}": float(group[f"size_{m}"].sum()) for m in measures},
                "status": "ok" if raster else "no raster",
            }
        )
        if raster:
            jobs[iso2] = (raster, group.reset_index(drop=True))
    by_size = sorted(jobs, key=lambda iso: -os.path.getsize(jobs[iso][0]))  # largest first
    summaries, hists, cells, points = {}, {}, [], []
    with ProcessPoolExecutor(max_workers=int(cfg["max_workers"])) as pool:
        futures = {
            pool.submit(
                country_histograms,
                iso,
                *jobs[iso],
                settings,
                keep_uids,
                localities[iso] if iso in localities else None,
                float(urban_share[alpha_2_to_3[iso]])
                if iso in alpha_2_to_3 and alpha_2_to_3[iso] in urban_share.index
                else np.nan,
            ): iso
            for iso in by_size
        }
        for done, future in enumerate(as_completed(futures), start=1):
            iso = futures[future]
            summary, hist, kept, pts = future.result()
            summaries[iso], hists[iso] = summary, hist
            if kept:
                cells.append(kept)
            if pts is not None:
                points.append(pts)
            logger.info("[%d/%d] %s: %.0f people", done, len(futures), iso, summary["total_people"])

    countries = pd.DataFrame(rows)
    countries = countries.merge(pd.DataFrame(list(summaries.values())), on="iso2", how="left")
    countries["settled_km2_per_1000"] = countries["settled_km2"] / countries["total_people"] * 1000.0
    order = [iso for iso in countries["iso2"] if iso in hists]
    with atomic_output(os.path.join(out_dir, HISTOGRAMS)) as tmp:
        np.savez_compressed(
            tmp,
            iso2=np.array(order),
            size_measures=np.array(measures),
            threshold_edges_km=edges,
            rank_bins=np.array(settings["rank_bins"]),
            smod_classes=np.array(settings["smod_classes"]),
            radius_exponent=np.array(settings["radius_exponent"]),
            **{
                f"h_{name}": np.stack([hists[iso][name] for iso in order]) for name in ("density", "smod", "smod_class")
            },
            density_by_rank=np.stack([hists[iso]["density_by_rank"] for iso in order]),
            rankings=np.array(RANKINGS),
            fringe_edges_km=settings["fringe_edges"],
            **{f"h_fringe_{name}": np.stack([hists[iso][f"fringe_{name}"] for iso in order]) for name in RANKINGS},
        )
    if cells:
        with atomic_output(os.path.join(out_dir, PLANT_CELLS)) as tmp:
            np.savez_compressed(
                tmp,
                size_measures=np.array(measures),
                **{
                    key: np.concatenate([c[key] for c in cells]).astype(
                        np.int64 if key.startswith("uid_") else np.int16 if key == "smod" else np.float32
                    )
                    for key in cells[0]
                },
            )
    tables = {
        "ur_countries.csv": countries,
        "ur_plants.csv": plants[["SITE_UID", "iso2", "lon", "lat", *[f"size_{m}" for m in measures]]],
        "ur_units.csv": units,
        "ur_matches.csv": matches,
        "ur_reference_status.csv": status,
        "reference_table.csv": read_references(load_config(script_name="connection_radius")),
    }
    for name, frame in tables.items():
        with atomic_output(os.path.join(out_dir, name)) as tmp:
            frame.to_csv(tmp, index=False)
    loc = pd.concat(points, ignore_index=True) if points else pd.DataFrame()
    with atomic_output(os.path.join(out_dir, "ur_localities.csv.gz")) as tmp:
        loc.to_csv(tmp, index=False, compression="gzip")
    pack(out_dir)


def pack(out_dir):
    """urban_rural_results.zip: every output of ``histograms`` that exists (the plant cells only with references)."""
    with atomic_output(os.path.join(out_dir, "urban_rural_results.zip")) as tmp:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in RESULT_FILES:
                path = os.path.join(out_dir, name)
                if os.path.exists(path):
                    archive.write(path, name)


# --------------------------------------------------------------------------- #
# Fit: inputs                                                                 #
# --------------------------------------------------------------------------- #
def read_jmp_urban_rural(path, series, year, max_gap):
    """Per country (iso3): JMP's total, urban and rural shares (0-1), urban share of people and SDG region.

    The row of the year nearest ``year`` (the later one on a tie, at most ``max_gap`` years away) among
    those with a total; its urban and rural values may be missing.
    """
    jmp = pd.read_excel(path, sheet_name="san")
    cols = {series[k]: k for k in ("total", "urban", "rural", "urban_share")}
    jmp = jmp[["iso3", "year", "region_sdg", *cols]].rename(columns=cols).dropna(subset=["iso3", "total"])
    jmp = jmp.assign(_d=(jmp["year"] - year).abs(), _neg=-jmp["year"])
    jmp = jmp[jmp["_d"] <= max_gap].sort_values(["iso3", "_d", "_neg"]).drop_duplicates("iso3")
    for k in ("total", "urban", "rural", "urban_share"):
        jmp[k] = jmp[k] / 100.0
    jmp["has_split"] = jmp["urban"].notna() & jmp["rural"].notna() & jmp["urban_share"].notna()
    return jmp.drop(columns=["_d", "_neg"]).reset_index(drop=True)


def load_histograms(path, measure):
    """{iso2: {name: people by (bin, threshold bin)}} of one size measure, and the bin edges.

    Names: the rankings ('density', 'smod': rank percentile bins), 'smod_class', and 'fringe_<ranking>'
    (the rural cells of that ranking by fringe distance bin).
    """
    z = np.load(path)
    m = list(z["size_measures"]).index(measure)
    names = (*RANKINGS, "smod_class", *[f"fringe_{name}" for name in RANKINGS])
    out = {str(iso): {name: z[f"h_{name}"][i, m].astype(float) for name in names} for i, iso in enumerate(z["iso2"])}
    meta = {
        "edges": z["threshold_edges_km"],
        "fringe_edges": z["fringe_edges_km"],
        "rank_bins": int(z["rank_bins"]),
        "smod_classes": [int(c) for c in z["smod_classes"]],
        "radius_exponent": float(z["radius_exponent"]),
    }
    return out, meta


def served_at(edges, h, r10k):
    """People with threshold below ``r10k`` (one value or an array), log-linear within a bin."""
    cum = np.cumsum(h)[: len(edges)]  # people with t < edges[j]
    return np.interp(np.log(np.asarray(r10k, dtype=float)), np.log(edges), cum)


def served_rural(edges, fringe_edges, h_fringe, r10k, fringe_km):
    """Rural people within threshold ``r10k`` and fringe distance ``fringe_km`` (inf: any distance).

    Log-linear in the fringe distance between bin edges, linear from 0 below the first edge; a finite
    ``fringe_km`` beyond the last edge counts up to the last edge.
    """
    per_bin = np.array([served_at(edges, row, r10k) for row in h_fringe])
    if not np.isfinite(fringe_km):
        return float(per_bin.sum())
    cum = np.cumsum(per_bin)[: len(fringe_edges)]  # people with fringe distance < fringe_edges[j]
    if fringe_km <= fringe_edges[0]:
        return float(cum[0] * fringe_km / fringe_edges[0])
    return float(np.interp(np.log(fringe_km), np.log(fringe_edges), cum))


def needed_value(values, served, people, target):
    """The value (on the grid ``values``) at which served / people first reaches ``target``, and where."""
    if people <= 0:
        return np.nan, "no people"
    share = served / people
    if target <= share[0]:
        return float(values[0]), "below grid"
    if target > share[-1]:
        return float(values[-1]), "above grid"
    j = int(np.argmax(share >= target))
    if j == 0:
        return float(values[0]), "below grid"
    s0, s1 = share[j - 1], share[j]
    w = 0.0 if s1 == s0 else (target - s0) / (s1 - s0)
    return float(np.exp(np.log(values[j - 1]) + w * (np.log(values[j]) - np.log(values[j - 1])))), "ok"


def needed_r10k(edges, h, people, target, grid):
    """r10k at which the served share of ``people`` reaches ``target`` (first crossing on ``grid``) and where."""
    return needed_value(grid, served_at(edges, h, grid), people, target)


def country_table(hists, meta, ranking, countries, jmp, measure, limits, grid, fringe_grid):
    """Per country: people, urban and rural curves (ranking), JMP shares, national scale k and needed values.

    Urban cells are those the histogram job counted as urban (rank < JMP's urban share); countries without
    JMP's split are all urban. Radii are r10k, i.e. the threshold radius divided by k ** e (k = JMP total x
    people / sum of sizes, within ``limits``); the fringe width is in km.
    """
    e, edges, fringe_edges = meta["radius_exponent"], meta["edges"], meta["fringe_edges"]
    info = countries.set_index("iso2")
    ref = jmp.set_index("iso3")
    rows = []
    for iso2, h in hists.items():
        iso3 = info.loc[iso2, "iso3"]
        if iso3 not in ref.index:
            continue
        r = ref.loc[iso3]
        split = bool(r["has_split"])
        if split and not math.isclose(float(info.loc[iso2, "urban_share"]), float(r["urban_share"]), abs_tol=1e-9):
            raise ValueError(f"{iso2}: urban share of the histograms differs from JMP's; rerun histograms")
        h_total = h[ranking].sum(axis=0)
        h_fringe = h[f"fringe_{ranking}"]
        h_r = h_fringe.sum(axis=0)
        h_u = h_total - h_r
        people = float(h_total.sum())
        # k from JMP's own total also where the targets are scaled (scale_targets keeps it as k_total)
        k_total = r["k_total"] if "k_total" in r.index and pd.notna(r["k_total"]) else r["total"]
        k = float(np.clip(k_total * people / info.loc[iso2, f"sum_size_{measure}"], limits["min"], limits["max"]))
        factor = k**e
        row = {
            "iso2": iso2,
            "iso3": iso3,
            "region": r["region_sdg"],
            "people": people,
            "people_urban": float(h_u.sum()),
            "people_rural": float(h_r.sum()),
            "settled": float(info.loc[iso2, "settled_km2_per_1000"]),
            "C_total": float(r["total"]),
            "C_urban": float(r["urban"]) if split else float(r["total"]),
            "C_rural": float(r["rural"]) if split else float(r["total"]),
            "urban_share": float(r["urban_share"]) if split else np.nan,
            "has_split": split,
            "k": k,
            "factor": factor,
            "h_total": h_total,
            "h_urban": h_u,
            "h_rural": h_r,
            "h_fringe": h_fringe,
        }
        need = {"total": needed_r10k(edges, h_total, people, row["C_total"], grid)}
        if split:
            need["urban"] = needed_r10k(edges, h_u, row["people_urban"], row["C_urban"], grid)
            need["rural"] = needed_r10k(edges, h_r, row["people_rural"], row["C_rural"], grid)
        else:
            need["urban"] = need["rural"] = need["total"]
        su, sr = served_at(edges, h_u, grid), served_at(edges, h_r, grid)
        loss = (su - row["C_urban"] * row["people_urban"]) ** 2 + (sr - row["C_rural"] * row["people_rural"]) ** 2
        best = int(np.argmin(loss))
        need["joint"] = (float(grid[best]), "ok" if 0 < best < len(grid) - 1 else "edge")
        for name, (value, where) in need.items():
            row[f"needed_{name}"] = value / factor
            row[f"inside_{name}"] = where == "ok"
        # fringe width that serves JMP's rural people within the urban reach
        reach = need["urban"][0]
        served = np.array([served_rural(edges, fringe_edges, h_fringe, reach, g) for g in fringe_grid])
        value, where = needed_value(fringe_grid, served, row["people_rural"], row["C_rural"]) if split else (np.nan, "")
        row["needed_fringe"] = value
        row["inside_fringe"] = where == "ok" and row["inside_urban"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Fit: rules                                                                  #
# --------------------------------------------------------------------------- #
METHOD_PARTS = {  # per method: (needed radius column, connected share predictor) of the urban and rural reach
    "total": (("total", "C_total"), ("total", "C_total")),
    "urban": (("urban", "C_urban"), ("urban", "C_urban")),
    "joint": (("joint", "C_total"), ("joint", "C_total")),
    "two_reach": (("urban", "C_urban"), ("rural", "C_rural")),
    # one reach from the urban share; rural cells served within it only near the urban fabric or their plant
    "fringe": (("urban", "C_urban"), ("urban", "C_urban")),
}
FRINGE_METHODS = ("fringe",)
# the reach of another method; rural cells then served only within a fringe width set per country, in the
# countries where that reach serves more of the rural people than JMP reports (as k is set from JMP's total)
TRIM_METHODS = {"total_trim": "total", "joint_trim": "joint"}
METHOD_PARTS.update({name: METHOD_PARTS[base] for name, base in TRIM_METHODS.items()})
# no rule: each country's own r10k from JMP (urban, else total); True: with the trim
COUNTRY_METHODS = {"country": False, "country_trim": True}


def scale_targets(jmp, alpha_3_by_2, ratio, limit=0.999):
    """JMP's total, urban and rural shares divided by each country's pipeline ratio (``ratio``, by iso2).

    The ratio is the share the pipeline's service areas serve over the share the stand-in serves with the
    same radii (``pipeline_ratio``): basin boundaries and the split between neighbouring plants make the
    pipeline serve fewer people. Dividing the targets by it asks the stand-in for the radii at which the
    pipeline serves JMP's shares. Shares are kept at most ``limit``; countries without a ratio unchanged.
    """
    out = jmp.copy()
    out["k_total"] = jmp["total"]  # the national scale k stays JMP's own (country_table)
    by_iso3 = {alpha_3_by_2.get(iso2): float(r) for iso2, r in (ratio or {}).items() if alpha_3_by_2.get(iso2)}
    rho = out["iso3"].map(by_iso3).fillna(1.0).to_numpy(dtype=float)
    for col in ("total", "urban", "rural"):
        values = out[col].to_numpy(dtype=float)
        scaled = np.where(values > 0, np.minimum(values / rho, limit), values)
        out[col] = np.where(np.isfinite(values), scaled, values)
    return out


def pipeline_ratio(national, candidate, country_radius, clip=(0.67, 1.5)):
    """Per country the pipeline ratio: the share served by ``candidate``'s layer (national_countries.csv of
    the size-measure validation) over the stand-in's served share at the same radii (``served_total`` of
    ur_country_radius.csv), clipped; only countries with their own radius and both shares above 0."""
    layer = national[national["candidate"] == candidate].groupby("iso2")["served_share"].first()
    stand = country_radius.set_index("iso2")
    stand = stand[stand["r10k_source"] != "rule"]
    joined = stand.join(layer.rename("layer_share"), how="inner")
    joined = joined[(joined["served_total"] > 0) & (joined["layer_share"] > 0)]
    ratio = np.clip(joined["layer_share"] / joined["served_total"], *clip)
    return {iso2: round(float(r), 3) for iso2, r in ratio.sort_index().items()}


def country_reach(t, fallback, cap):
    """Each country's own r10k (urban served share = JMP urban; JMP total without the split), at most ``cap``.

    Above the grid (no radius serves that much) the cap; ``fallback`` (one value per row) below the grid
    (the smallest radius already serves more). Also returns where each value comes from: ``jmp_urban``,
    ``jmp_total`` or ``rule``.
    """
    split = t["has_split"].to_numpy(dtype=bool)
    own = np.where(split, t["needed_urban"].to_numpy(dtype=float), t["needed_total"].to_numpy(dtype=float))
    inside = np.where(split, t["inside_urban"].to_numpy(dtype=bool), t["inside_total"].to_numpy(dtype=bool))
    inside = inside | (own >= cap)  # above the grid: needed_value gives the grid's end, beyond any cap
    r10k = np.where(inside, np.minimum(own, cap), np.asarray(fallback, dtype=float))
    source = np.where(inside, np.where(split, "jmp_urban", "jmp_total"), "rule")
    return r10k, source


def trim_width(t, meta, r10k, fringe_grid):
    """Per country the fringe width (km) at which reach ``r10k`` serves JMP's rural share.

    Infinite (no trim) without JMP's split, without rural people, and where the reach serves no more of the
    rural people than JMP reports; the smallest grid value where even that serves too many.
    """
    edges, fringe_edges = meta["edges"], meta["fringe_edges"]
    out = np.full(len(t), np.inf)
    for i, (split, h, pr, target, r, f) in enumerate(
        zip(t["has_split"], t["h_fringe"], t["people_rural"], t["C_rural"], r10k, t["factor"])
    ):
        if not split or pr <= 0:
            continue
        reach = r * f
        if served_rural(edges, fringe_edges, h, reach, np.inf) / pr <= target:
            continue
        served = np.array([served_rural(edges, fringe_edges, h, reach, g) for g in fringe_grid])
        out[i] = needed_value(fringe_grid, served, pr, target)[0]
    return out


def fit_reach(t, needed, predictor, cap, train):
    """(a, b, c) of log value = a + b logit(C) + c log(A) on the ``train`` countries whose value is inside the grid."""
    ok = train & t[f"inside_{needed}"].to_numpy()
    x = [logit(t.loc[ok, predictor]), np.log(t.loc[ok, "settled"])]
    return fit_linear(x, np.log(np.minimum(t.loc[ok, f"needed_{needed}"], cap)))


def predict_reach(t, coefficients, predictor, cap):
    a, b, c = coefficients
    share, settled = t[predictor].to_numpy(dtype=float), t["settled"].to_numpy(dtype=float)
    return np.minimum(np.exp(a + b * logit(share) + c * np.log(settled)), cap)


def served_shares(t, meta, r_urban, r_rural, fringe_km):
    """Urban, rural and total served shares of every country at the given r10k (times its k ** e) and fringe width."""
    edges, fringe_edges = meta["edges"], meta["fringe_edges"]
    su = np.array([served_at(edges, h, r * f) for h, r, f in zip(t["h_urban"], r_urban, t["factor"])])
    sr = np.array(
        [
            served_rural(edges, fringe_edges, h, r * f, g)
            for h, r, f, g in zip(t["h_fringe"], r_rural, t["factor"], fringe_km)
        ]
    )
    pu, pr = t["people_urban"].to_numpy(), t["people_rural"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return su / pu, np.where(pr > 0, sr / pr, np.nan), (su + sr) / (pu + pr)


def fit_methods(t, meta, methods, cap, fringe_cap, fringe_grid=None, fallback=None, reach_table=None):
    """Per method: coefficients on all countries and the served shares with each SDG region left out.

    Trim methods (``TRIM_METHODS``, ``country_trim``) need ``fringe_grid``: their widths are solved per
    country, with the left-out reach for the left-out shares and with the reach fitted on all countries for
    ``fringe_km``. ``COUNTRY_METHODS`` need ``fallback``, the r10k of each row where its own one is outside
    the grid; their values are each country's own, so the left-out values are the same. Their radii and
    widths come from ``reach_table`` (``country_table`` with the targets of ``scale_targets``) where given;
    the served shares are always those of ``t`` (JMP's own targets).
    """
    if any(m in TRIM_METHODS or COUNTRY_METHODS.get(m) for m in methods) and fringe_grid is None:
        raise ValueError("trim methods need the fringe grid")
    if any(m in COUNTRY_METHODS for m in methods) and fallback is None:
        raise ValueError("country methods need the fallback r10k")
    out, regions = {}, t["region"].to_numpy()
    all_rows = np.ones(len(t), dtype=bool)
    split = t["has_split"].to_numpy()
    for method in methods:
        if method in COUNTRY_METHODS:
            reach = t if reach_table is None else reach_table
            if not np.array_equal(reach["iso2"].to_numpy(), t["iso2"].to_numpy()):
                raise ValueError("reach_table must have the rows of t")
            r10k, _ = country_reach(reach, fallback, cap)
            g = trim_width(reach, meta, r10k, fringe_grid) if COUNTRY_METHODS[method] else np.full(len(t), np.inf)
            su, sr, st = served_shares(t, meta, r10k, r10k, g)
            none = (np.nan,) * 3
            out[method] = {
                "coef_urban": none, "coef_rural": none, "coef_fringe": none,
                "r10k_urban_left_out": r10k, "r10k_rural_left_out": r10k, "fringe_km_left_out": g,
                "r10k_urban": r10k, "r10k_rural": r10k, "fringe_km": g,
                "served_urban": su, "served_rural": sr, "served_total": st,
            }  # fmt: skip
            continue
        (need_u, pred_u), (need_r, pred_r) = METHOD_PARTS[method]
        coef_u = fit_reach(t, need_u, pred_u, cap, all_rows)
        coef_r = fit_reach(t, need_r, pred_r, cap, all_rows)
        fringe = method in FRINGE_METHODS
        coef_g = fit_reach(t, "fringe", "C_rural", fringe_cap, all_rows) if fringe else (np.nan,) * 3
        r_u, r_r, g = np.zeros(len(t)), np.zeros(len(t)), np.full(len(t), np.inf)
        for region in np.unique(regions):
            test = regions == region
            r_u[test] = predict_reach(t[test], fit_reach(t, need_u, pred_u, cap, ~test), pred_u, cap)
            r_r[test] = predict_reach(t[test], fit_reach(t, need_r, pred_r, cap, ~test), pred_r, cap)
            if fringe:
                cg = fit_reach(t, "fringe", "C_rural", fringe_cap, ~test)
                g[test & split] = predict_reach(t[test & split], cg, "C_rural", fringe_cap)
        g_all = np.full(len(t), np.inf)
        if fringe:
            g_all[split] = predict_reach(t[split], coef_g, "C_rural", fringe_cap)
        if method in TRIM_METHODS:
            g = trim_width(t, meta, r_r, fringe_grid)
            g_all = trim_width(t, meta, predict_reach(t, coef_r, pred_r, cap), fringe_grid)
        su, sr, st = served_shares(t, meta, r_u, r_r, g)
        out[method] = {
            "coef_urban": coef_u,
            "coef_rural": coef_r,
            "coef_fringe": coef_g,
            "r10k_urban_left_out": r_u,
            "r10k_rural_left_out": r_r,
            "fringe_km_left_out": g,
            "r10k_urban": predict_reach(t, coef_u, pred_u, cap),
            "r10k_rural": predict_reach(t, coef_r, pred_r, cap),
            "fringe_km": g_all,
            "served_urban": su,
            "served_rural": sr,
            "served_total": st,
        }
    return out


def error_rows(t, fits, ranking, checks):
    """Summary per method: errors (pp) of urban, rural and total served shares, left-out region."""
    rows = []
    split = t["has_split"].to_numpy()
    rural = split & (t["people_rural"].to_numpy() > 0)
    for method, f in fits.items():
        eu = (f["served_urban"] - t["C_urban"].to_numpy()) * 100
        er = (f["served_rural"] - t["C_rural"].to_numpy()) * 100
        et = (f["served_total"] - t["C_total"].to_numpy()) * 100
        wu, wr, wt = t["people_urban"].to_numpy(), t["people_rural"].to_numpy(), t["people"].to_numpy()
        row = {
            "ranking": ranking,
            "method": method,
            "n_countries": len(t),
            "n_split": int(split.sum()),
            "urban_mean_abs_pp": float(np.mean(np.abs(eu[split]))),
            "urban_bias_pp": float(np.mean(eu[split])),
            "urban_people_weighted_pp": float(np.sum(np.abs(eu[split]) * wu[split]) / wu[split].sum()),
            "rural_mean_abs_pp": float(np.mean(np.abs(er[rural]))),
            "rural_bias_pp": float(np.mean(er[rural])),
            "rural_people_weighted_pp": float(np.sum(np.abs(er[rural]) * wr[rural]) / wr[rural].sum()),
            "total_mean_abs_pp": float(np.mean(np.abs(et))),
            "total_bias_pp": float(np.mean(et)),
            "total_people_weighted_pp": float(np.sum(np.abs(et) * wt) / wt.sum()),
            "urban_part_mean_abs_pp": float(np.nanmean(np.abs(urban_part(f, t)[rural] - jmp_urban_part(t)[rural])) * 100),
            "fringe_countries": int(np.isfinite(g := f["fringe_km_left_out"][split]).sum()),
            "fringe_km_median": float(np.median(g[np.isfinite(g)])) if np.isfinite(g).any() else np.nan,
            **{f"coef_urban_{n}": v for n, v in zip("abc", f["coef_urban"])},
            **{f"coef_rural_{n}": v for n, v in zip("abc", f["coef_rural"])},
            **{f"coef_fringe_{n}": v for n, v in zip("abc", f["coef_fringe"])},
        }
        for source in checks:
            value = t[f"check_{source}"].to_numpy(dtype=float)
            known = np.isfinite(value)
            row[f"{source}_n"] = int(known.sum())
            row[f"{source}_mean_abs_pp"] = float(np.mean(np.abs(f["served_total"][known] - value[known])) * 100)
        rows.append(row)
    return rows


def urban_part(f, t):
    """Share of the served people who are urban."""
    su = f["served_urban"] * t["people_urban"].to_numpy()
    sr = np.nan_to_num(f["served_rural"]) * t["people_rural"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return su / (su + sr)


def jmp_urban_part(t):
    cu = t["C_urban"].to_numpy() * t["people_urban"].to_numpy()
    cr = t["C_rural"].to_numpy() * t["people_rural"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return cu / (cu + cr)


# --------------------------------------------------------------------------- #
# Fit: plants in real catchments and census localities                        #
# --------------------------------------------------------------------------- #
def served_flag(urban, t_cell, near_km, reach_urban, reach_rural, fringe_km):
    """Served cells or points: urban ones within the urban reach, rural ones within the rural reach and fringe width."""
    rural_ok = (t_cell <= reach_rural) & (near_km <= fringe_km)
    return np.where(urban, t_cell <= reach_urban, rural_ok)


def plant_rows(cells, units, matches, plants, t, fits, ranking, measure, samples, seed):
    """Class-balanced error per method and reference on the real catchments, and the paired bootstrap."""
    from .plant_check import bootstrap_errors

    info = t.set_index("iso2")
    site_iso = plants.set_index("SITE_UID")["iso2"]
    uid = cells[f"uid_{measure}"]
    iso = site_iso.reindex(uid).to_numpy()
    share = info["urban_share"].fillna(1.0)  # no split: every cell is urban (the total)
    urban = cells[f"q_{ranking}"] < share.reindex(iso).to_numpy()
    near = np.minimum(cells[f"f_{ranking}"], cells[f"d_{measure}"])
    thr = cells[f"t_{measure}"]
    rows, preds = [], []
    methods = list(fits)
    for conf, method in enumerate(methods):
        f = fits[method]

        def by_cell(values):
            return pd.Series(values, index=t["iso2"]).reindex(iso).to_numpy()

        served = served_flag(
            urban,
            thr,
            near,
            by_cell(f["r10k_urban"] * t["factor"].to_numpy()),
            by_cell(f["r10k_rural"] * t["factor"].to_numpy()),
            by_cell(f["fringe_km"]),
        )
        per_plant = pd.Series(cells["people"][served], index=uid[served]).groupby(level=0).sum()
        for name, u in units.groupby("reference"):
            m = matches[matches["reference"] == name]
            pred = (
                pd.Series(
                    per_plant.reindex(m["SITE_UID"]).fillna(0.0).to_numpy(), index=m["unit"].astype(str).to_numpy()
                )
                .groupby(level=0)
                .sum()
                .reindex(u["unit"].astype(str))
                .fillna(0.0)
                .to_numpy()
            )
            truth = u["ref"].to_numpy(dtype=float)
            preds.append(pd.DataFrame({"conf": conf, "reference": name, "unit": u["unit"].astype(str), "pred": pred}))
            rows.append(
                {
                    "ranking": ranking,
                    "method": method,
                    "reference": name,
                    "iso2": u["iso2"].iloc[0],
                    "n_units": len(u),
                    "class_balanced_error_x": 10 ** class_balanced_error(pred, truth),
                    "total_ratio": float(pred.sum() / truth.sum()),
                }
            )
    out = pd.DataFrame(rows)
    units = units.assign(unit=units["unit"].astype(str))
    boot, names = bootstrap_errors(units, pd.concat(preds, ignore_index=True), len(methods), samples, seed)
    country_of = units.drop_duplicates("reference").set_index("reference")["iso2"]
    countries = sorted(set(country_of))
    per_country = np.stack(
        [boot[:, :, [names.index(n) for n in names if country_of[n] == c]].mean(axis=2) for c in countries], axis=2
    ).mean(axis=2)  # (samples, methods): mean over countries of the mean over their references
    base = methods.index("total")
    worse = (per_country > per_country[:, [base]]).mean(axis=0)
    log_err = np.log10(out["class_balanced_error_x"])
    point = out.assign(log_err=log_err).groupby(["method", "iso2"])["log_err"].mean().groupby(level=0).mean()
    summary = pd.DataFrame(
        {
            "ranking": ranking,
            "method": methods,
            "plant_error_x": [10 ** point[m] for m in methods],
            "worse_than_total_share": worse,
        }
    )
    return out, summary


def district_rows(loc, t, fits, ranking, measure, urban_min_people):
    """Census localities: served share of people in urban and rural localities against the drainage share."""
    rows = []
    for spec_name, l in loc.groupby("reference"):
        iso2 = l["iso2"].iloc[0]
        if iso2 not in set(t["iso2"]):
            continue
        i = int(np.flatnonzero(t["iso2"].to_numpy() == iso2)[0])
        c = t.iloc[i]
        share = c["urban_share"] if c["has_split"] else 1.0
        urban_cell = l[f"q_{ranking}"].to_numpy() < share
        near = np.minimum(l[f"f_{ranking}"].to_numpy(), l[f"d_{measure}"].to_numpy())
        town = l["people"].to_numpy() >= urban_min_people
        dwellings = l["dwellings"].to_numpy(dtype=float)
        has_dwellings = dwellings > 0  # the drainage share only where there are dwellings
        drained = np.minimum(l["drainage"].to_numpy(dtype=float) / np.where(has_dwellings, dwellings, 1.0), 1.0)
        people = l["people"].to_numpy(dtype=float)
        for method, f in fits.items():
            served = served_flag(
                urban_cell,
                l[f"t_{measure}"].to_numpy(),
                near,
                f["r10k_urban"][i] * c["factor"],
                f["r10k_rural"][i] * c["factor"],
                f["fringe_km"][i],
            )
            for label, mask in (("urban localities", town), ("rural localities", ~town), ("all", np.ones_like(town))):
                w = people[mask]
                rows.append(
                    {
                        "ranking": ranking,
                        "method": method,
                        "reference": spec_name,
                        "localities": label,
                        "people": float(w.sum()),
                        "served_share": float((served[mask] * w).sum() / w.sum()),
                        "drainage_share": float(
                            (drained * people)[mask & has_dwellings].sum() / people[mask & has_dwellings].sum()
                        ),
                        "urban_cells_share": float((urban_cell[mask] * w).sum() / w.sum()),
                    }
                )
    return rows


# --------------------------------------------------------------------------- #
# Fit: run                                                                    #
# --------------------------------------------------------------------------- #
def run_fit(cfg, results_dir):
    """Every table of ``fit`` from the outputs of ``histograms`` in ``results_dir`` (see module docstring)."""
    out_dir = cfg["paths"]["output_dir"]
    measure = cfg["fit_size_measure"]
    hists, meta = load_histograms(os.path.join(results_dir, HISTOGRAMS), measure)
    countries = pd.read_csv(os.path.join(results_dir, "ur_countries.csv"), keep_default_na=False, na_values=[""])
    jmp = read_jmp_urban_rural(
        cfg["paths"]["jmp"], cfg["jmp_series"], int(cfg["year"]), int(cfg["reference_max_year_gap"])
    )
    refs = pd.read_csv(os.path.join(results_dir, "reference_table.csv")).set_index("iso3")
    grid = np.geomspace(
        float(cfg["fit_grid_km"]["start"]), float(cfg["fit_grid_km"]["stop"]), int(cfg["fit_grid_km"]["count"])
    )
    fringe_grid = np.geomspace(
        float(cfg["fringe_grid_km"]["start"]), float(cfg["fringe_grid_km"]["stop"]), int(cfg["fringe_grid_km"]["count"])
    )
    limits = cfg["size_scale_limits"]
    voronoi = load_config(script_name="create_voronoi")
    released = voronoi["radius_calibration"][cfg["released_size_measure"]]["by_connection"]
    summary, per_country, plants_out, plants_sum, districts, released_rows = [], [], [], [], [], []
    cells_path = os.path.join(results_dir, PLANT_CELLS)
    loc_path = os.path.join(results_dir, "ur_localities.csv.gz")
    for ranking in cfg["fit_rankings"]:
        t = country_table(hists, meta, ranking, countries, jmp, measure, limits, grid, fringe_grid)
        for source in cfg["check_references"]:
            t[f"check_{source}"] = refs[f"{source}_share"].reindex(t["iso3"]).to_numpy(dtype=float)
        # the released rule (fitted on all countries with the total, the shares here are in sample)
        rel = predict_reach(
            t, (released["intercept"], released["slope"], released["spread_slope"]), "C_total", released["max_km"]
        )
        # the country methods aim at JMP divided by the pipeline ratio (pipeline_ratio; empty: JMP itself)
        reach_table = None
        if cfg.get("pipeline_ratio"):
            scaled = scale_targets(jmp, get_iso_codes()[1], cfg["pipeline_ratio"])
            reach_table = country_table(
                hists, meta, ranking, countries, scaled, measure, limits, grid, fringe_grid
            )
        fits = fit_methods(
            t, meta, cfg["fit_methods"], float(cfg["cap_km"]), float(cfg["fringe_cap_km"]), fringe_grid, rel,
            reach_table,
        )
        if ranking == cfg["country_ranking"]:
            country_out = country_table_out(
                t, fits[cfg["country_method"]], rel, float(cfg["cap_km"]), reach_table, cfg.get("pipeline_ratio")
            )
        su, sr, st = served_shares(t, meta, rel, rel, np.full(len(t), np.inf))
        released_rows.append(
            t[["iso2", "iso3", "region", "people", "has_split", "urban_share", "C_total", "C_urban", "C_rural", "k"]].assign(
                ranking=ranking, r10k=rel, served_urban=su, served_rural=sr, served_total=st,
                served_urban_part=urban_part({"served_urban": su, "served_rural": sr}, t), jmp_urban_part=jmp_urban_part(t),
            )
        )  # fmt: skip
        summary.extend(error_rows(t, fits, ranking, cfg["check_references"]))
        for method, f in fits.items():
            per_country.append(
                t[["iso2", "iso3", "region", "people", "has_split", "urban_share", "C_total", "C_urban", "C_rural", "k"]
                  + [c for c in t.columns if c.startswith(("needed_", "inside_"))]].assign(
                    ranking=ranking, method=method, **{k: v for k, v in f.items() if not k.startswith("coef")},
                )
            )  # fmt: skip
        if os.path.exists(cells_path):
            cells = dict(np.load(cells_path))
            units = pd.read_csv(os.path.join(results_dir, "ur_units.csv"), dtype={"unit": str})
            matches = pd.read_csv(os.path.join(results_dir, "ur_matches.csv"), dtype={"unit": str})
            plants = pd.read_csv(os.path.join(results_dir, "ur_plants.csv"), keep_default_na=False, na_values=[""])
            rows, sums = plant_rows(
                cells, units, matches, plants, t, fits, ranking, measure,
                int(cfg["plant_bootstrap_samples"]), int(cfg["plant_bootstrap_seed"]),
            )  # fmt: skip
            plants_out.append(rows)
            plants_sum.append(sums)
        if os.path.exists(loc_path) and os.path.getsize(loc_path) > 64:
            loc = pd.read_csv(loc_path)
            districts.extend(district_rows(loc, t, fits, ranking, measure, float(cfg["urban_locality_min_people"])))
    tables = {
        "ur_country_radius.csv": country_out,
        "ur_fit_summary.csv": pd.DataFrame(summary),
        "ur_fit_countries.csv": pd.concat(per_country, ignore_index=True),
        "ur_released.csv": pd.concat(released_rows, ignore_index=True),
    }
    if plants_out:
        tables["ur_fit_plants.csv"] = pd.concat(plants_out, ignore_index=True)
        tables["ur_fit_plant_summary.csv"] = pd.concat(plants_sum, ignore_index=True)
    if districts:
        tables["ur_fit_districts.csv"] = pd.DataFrame(districts)
    os.makedirs(out_dir, exist_ok=True)
    for name, frame in tables.items():
        with atomic_output(os.path.join(out_dir, name)) as tmp:
            frame.to_csv(tmp, index=False)
    with atomic_output(os.path.join(out_dir, "ur_country_radius.yaml")) as tmp, open(tmp, "w") as fh:
        fh.write(country_yaml(country_out))
    return tables


def country_table_out(t, fit, fallback, cap, reach_table=None, ratio=None):
    """Per country the r10k (km) and fringe width (km; empty: no cut) of a country method, and its shares
    (stand-in served shares against JMP's own targets; ``pipeline_ratio`` the ratio the targets were divided by)."""
    _, source = country_reach(t if reach_table is None else reach_table, fallback, cap)
    g = np.asarray(fit["fringe_km"], dtype=float)
    return t[["iso2", "iso3", "region", "people", "has_split", "urban_share", "C_total", "C_urban", "C_rural", "k"]].assign(
        pipeline_ratio=t["iso2"].map(ratio or {}).fillna(1.0),
        r10k_km=np.round(fit["r10k_urban"], 3), r10k_source=source,
        fringe_km=np.where(np.isfinite(g), np.round(g, 2), np.nan),
        served_urban=fit["served_urban"], served_rural=fit["served_rural"], served_total=fit["served_total"],
    )  # fmt: skip


def country_yaml(table):
    """``by_country`` and ``rural_fringe_km`` of create_voronoi.radius_calibration, from ``country_table_out``."""

    def block(name, values, digits):
        items = [f"'{k}': {v:.{digits}f}" for k, v in values.items()]
        lines = [", ".join(items[i : i + 8]) for i in range(0, len(items), 8)]
        return f"{name}: {{\n  " + ",\n  ".join(lines) + "\n}\n"

    own = table[table["r10k_source"] != "rule"].sort_values("iso2")
    cut = table[np.isfinite(table["fringe_km"])].sort_values("iso2")
    return block("by_country", dict(zip(own["iso2"], own["r10k_km"])), 3) + block(
        "rural_fringe_km", dict(zip(cut["iso2"], cut["fringe_km"])), 2
    )


# --------------------------------------------------------------------------- #
# Masks: the near-town land of the rural cut                                  #
# --------------------------------------------------------------------------- #
def distance_to_true_km(grid, lat_rows, dy_km, dx_km_equator, max_km, band_rows=120):
    """Distance (km) of every block of ``grid`` to the nearest True block (centre to centre), up to ``max_km``.

    The grid is in degrees: blocks are ``dy_km`` high and ``dx_km_equator * cos(lat)`` wide. It is cut into
    bands of ``band_rows`` rows (each with its own block width), each with a margin of rows that covers
    ``max_km``; beyond ``max_km`` from every True block the distance is inf.
    """
    from scipy.ndimage import distance_transform_edt

    n_rows = grid.shape[0]
    out = np.full(grid.shape, np.inf, dtype=np.float32)
    margin = int(math.ceil(max_km / dy_km)) + 1
    for r0 in range(0, n_rows, band_rows):
        r1 = min(n_rows, r0 + band_rows)
        a0, a1 = max(0, r0 - margin), min(n_rows, r1 + margin)
        sub = grid[a0:a1]
        if not sub.any():
            continue
        dx = dx_km_equator * math.cos(math.radians(float(np.mean(lat_rows[r0:r1]))))
        d = distance_transform_edt(~sub, sampling=(dy_km, dx)).astype(np.float32)
        band = d[r0 - a0 : r1 - a0]
        out[r0:r1] = np.where(band <= max_km + max(dy_km, dx), band, np.inf)
    return out


def urban_blocks(raster, settings, urban_share):
    """The 1 km blocks of ``raster`` and which are urban, as in ``histograms``: blocks ranked by
    ``settings['ranking']`` (most urban first), the first ``urban_share`` of the people urban.

    Returns (people per block, block-row latitudes, block transform, urban grid, people and rank of the
    populated blocks), or a status string ("no people", "no JMP urban share").
    """
    factor = settings["aggregate_cells"]
    sums, lon_cols, lat_rows, block_transform = block_grid(raster, factor)
    r_idx, c_idx = np.nonzero(sums)
    if len(r_idx) == 0:
        return "no people"
    if not np.isfinite(urban_share):
        return "no JMP urban share"
    lon, lat, people = lon_cols[c_idx], lat_rows[r_idx], sums[r_idx, c_idx]
    density = people / block_area_km2(raster, factor, lat)
    smod = (
        smod_at(settings["smod_path"], lon, lat, settings["smod_strip_rows"])
        if settings["ranking"] == "smod"
        else np.zeros(len(people), dtype=np.int16)
    )
    q = cell_ranks(people, density, smod, settings["smod_classes"])[settings["ranking"]]
    urban = np.zeros(sums.shape, dtype=bool)
    urban[r_idx, c_idx] = q < urban_share
    return sums, lat_rows, block_transform, urban, people, q


def layer_country_shares(iso2, raster, settings, urban_share, geoms_wkb):
    """People and served people, urban and rural, of ``iso2`` in a service-area layer (its polygons as WKB).

    On the 100 m raster itself (a cell is served when its centre lies in a service area, as add_pop counts
    whole cells); urban and rural from the 1 km blocks (``urban_blocks``). Without JMP's urban share every
    block counts as urban.
    """
    import shapely
    from rasterio.features import rasterize
    from rasterio.windows import Window
    from shapely.strtree import STRtree

    row = {"iso2": iso2, "urban_share": urban_share}
    blocks = urban_blocks(raster, settings, urban_share if np.isfinite(urban_share) else 1.0)
    if isinstance(blocks, str):
        return {**row, "status": blocks}
    _, _, _, urban, _, _ = blocks
    if not np.isfinite(urban_share):
        urban = np.ones_like(urban)
    factor = settings["aggregate_cells"]
    geoms = shapely.from_wkb(geoms_wkb) if len(geoms_wkb) else np.array([], dtype=object)
    tree = STRtree(geoms) if len(geoms) else None
    totals = dict.fromkeys(("people_urban", "people_rural", "served_urban", "served_rural"), 0.0)
    with rasterio.open(raster) as src:
        height, width = src.height, src.width
        strip = factor * max(1, 512 // factor)
        for row0 in range(0, height, strip):
            rows = min(strip, height - row0)
            window = Window(0, row0, width, rows)
            pop = src.read(1, window=window, masked=True).filled(0).astype(float)
            pop = np.where(np.isfinite(pop) & (pop > 0), pop, 0.0)
            if not pop.any():
                continue
            u = np.repeat(np.repeat(urban[row0 // factor : row0 // factor + math.ceil(rows / factor)], factor, 0), factor, 1)
            u = u[:rows, :width]
            totals["people_urban"] += float(pop[u].sum())
            totals["people_rural"] += float(pop[~u].sum())
            if tree is None:
                continue
            transform = src.window_transform(window)
            left, top = transform.c, transform.f
            right, bottom = left + transform.a * width, top + transform.e * rows
            hits = tree.query(shapely.box(min(left, right), min(top, bottom), max(left, right), max(top, bottom)))
            if len(hits) == 0:
                continue
            served = rasterize(
                ((g, 1) for g in geoms[hits]), out_shape=(rows, width), transform=transform, fill=0, dtype="uint8"
            ).astype(bool)
            totals["served_urban"] += float(pop[served & u].sum())
            totals["served_rural"] += float(pop[served & ~u].sum())
    people = totals["people_urban"] + totals["people_rural"]
    return {
        **row, "status": "ok", "people": people, **totals,
        "served_urban_share": totals["served_urban"] / totals["people_urban"] if totals["people_urban"] > 0 else np.nan,
        "served_rural_share": totals["served_rural"] / totals["people_rural"] if totals["people_rural"] > 0 else np.nan,
        "served_total_share": (totals["served_urban"] + totals["served_rural"]) / people if people > 0 else np.nan,
    }  # fmt: skip


def compute_layer_shares(cfg, layer_path, out_path):
    """Urban, rural and total served shares of a service-area layer per country, against JMP's."""
    import geopandas as gpd

    country_col = load_config(script_name="create_voronoi")["country_output_column"]
    _, alpha_2_to_3, _, _ = get_iso_codes()
    jmp = read_jmp_urban_rural(
        cfg["paths"]["jmp"], cfg["jmp_series"], int(cfg["year"]), int(cfg["reference_max_year_gap"])
    ).set_index("iso3")
    layer = gpd.read_file(layer_path, columns=[country_col])
    layer = layer.to_crs(4326) if layer.crs is not None and layer.crs.to_epsg() != 4326 else layer
    settings = {
        "aggregate_cells": int(cfg["aggregate_cells"]),
        "ranking": cfg["country_ranking"],
        "smod_path": smod_path(cfg),
        "smod_classes": [int(c) for c in cfg["smod_classes"]],
        "smod_strip_rows": int(cfg["smod_strip_rows"]),
    }
    jobs, rows = {}, []
    for iso2 in sorted(set(layer[country_col].dropna().astype(str))):
        iso3 = alpha_2_to_3.get(iso2, "")
        if iso3 not in jmp.index:
            continue
        raster = raster_for_year(iso2, cfg["paths"]["pop_tif_dir"], cfg["year"])
        if not raster:
            rows.append({"iso2": iso2, "status": "no raster"})
            continue
        share = float(jmp.loc[iso3, "urban_share"]) if bool(jmp.loc[iso3, "has_split"]) else np.nan
        geoms = layer.loc[layer[country_col].astype(str) == iso2].geometry
        jobs[iso2] = (raster, share, geoms[geoms.notna() & ~geoms.is_empty].to_wkb().to_numpy())
    with ProcessPoolExecutor(max_workers=int(cfg["max_workers"])) as pool:
        futures = {
            pool.submit(layer_country_shares, iso, jobs[iso][0], settings, jobs[iso][1], jobs[iso][2]): iso
            for iso in sorted(jobs, key=lambda iso: -os.path.getsize(jobs[iso][0]))
        }
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            rows.append(row)
            logger.info("[%d/%d] %s: %s", done, len(futures), row["iso2"], row["status"])
    out = pd.DataFrame(rows)
    out["iso3"] = out["iso2"].map(alpha_2_to_3)
    ref = jmp.reindex(out["iso3"])
    out = out.assign(
        has_split=ref["has_split"].to_numpy(dtype=bool),
        jmp_total=ref["total"].to_numpy(dtype=float),
        jmp_urban=ref["urban"].to_numpy(dtype=float),
        jmp_rural=ref["rural"].to_numpy(dtype=float),
    ).sort_values("iso2")
    with atomic_output(out_path) as tmp:
        out.to_csv(tmp, index=False)
    return out


def near_town_land(iso2, raster, settings, urban_share, width_km):
    """The land a rural service area of ``iso2`` keeps: urban blocks and blocks within ``width_km`` of one.

    Urban blocks as in ``histograms``: blocks ranked by ``settings['ranking']`` (most urban first), the
    first ``urban_share`` of the people urban. Returns a GeoDataFrame (EPSG:4326) of polygons with the
    columns iso2 and fringe_km, and a status row.
    """
    import geopandas as gpd
    from rasterio.features import shapes
    from shapely.geometry import shape

    status = {"iso2": iso2, "fringe_km": width_km, "urban_share": urban_share}
    blocks = urban_blocks(raster, settings, urban_share)
    if isinstance(blocks, str):
        return None, {**status, "status": blocks}
    sums, lat_rows, block_transform, urban, people, q = blocks
    km_per_degree = EARTH_RADIUS_M / 1000.0 * math.pi / 180.0
    dy_km = abs(block_transform.e) * km_per_degree
    dx_km = abs(block_transform.a) * km_per_degree
    keep = urban | (distance_to_true_km(urban, lat_rows, dy_km, dx_km, width_km) <= width_km)
    geoms = [shape(g) for g, value in shapes(keep.astype(np.uint8), mask=keep, transform=block_transform) if value]
    land = gpd.GeoDataFrame({"iso2": [iso2] * len(geoms), "fringe_km": [width_km] * len(geoms)}, geometry=geoms, crs=4326)
    kept_people = float(sums[keep].sum())
    status.update(
        status="ok", polygons=len(land), urban_people=float(people[q < urban_share].sum()),
        kept_people=kept_people, people=float(people.sum()), kept_rural_share=(
            (kept_people - float(people[q < urban_share].sum())) / max(float(people[q >= urban_share].sum()), 1e-9)
        ),
    )  # fmt: skip
    return land, status


def compute_masks(cfg):
    """The near-town land of every country of create_voronoi.radius_calibration[mask_size_measure].rural_fringe_km."""
    import geopandas as gpd

    from ..service_areas.rural import KEEP_LAYER

    voronoi = load_config(script_name="create_voronoi")
    widths = voronoi["radius_calibration"][cfg["mask_size_measure"]].get("rural_fringe_km") or {}
    if not widths:
        raise ValueError(f"create_voronoi.radius_calibration.{cfg['mask_size_measure']} has no rural_fringe_km")
    _, alpha_2_to_3, _, _ = get_iso_codes()
    jmp = read_jmp_urban_rural(
        cfg["paths"]["jmp"], cfg["jmp_series"], int(cfg["year"]), int(cfg["reference_max_year_gap"])
    )
    urban_share = jmp[jmp["has_split"]].set_index("iso3")["urban_share"]
    settings = {
        "aggregate_cells": int(cfg["aggregate_cells"]),
        "ranking": cfg["country_ranking"],
        "smod_path": smod_path(cfg),
        "smod_classes": [int(c) for c in cfg["smod_classes"]],
        "smod_strip_rows": int(cfg["smod_strip_rows"]),
    }
    jobs, rows = {}, []
    for iso2, width in sorted(widths.items()):
        raster = raster_for_year(iso2, cfg["paths"]["pop_tif_dir"], cfg["year"])
        iso3 = alpha_2_to_3.get(iso2, "")
        share = float(urban_share[iso3]) if iso3 in urban_share.index else np.nan
        if not raster:
            rows.append({"iso2": iso2, "fringe_km": float(width), "urban_share": share, "status": "no raster"})
            continue
        jobs[iso2] = (raster, share, float(width))
    lands = []
    with ProcessPoolExecutor(max_workers=int(cfg["max_workers"])) as pool:
        futures = {
            pool.submit(near_town_land, iso, jobs[iso][0], settings, jobs[iso][1], jobs[iso][2]): iso
            for iso in sorted(jobs, key=lambda iso: -os.path.getsize(jobs[iso][0]))
        }
        for done, future in enumerate(as_completed(futures), start=1):
            land, row = future.result()
            rows.append(row)
            if land is not None:
                lands.append(land)
            logger.info("[%d/%d] %s: %s", done, len(futures), row["iso2"], row["status"])
    status = pd.DataFrame(rows).sort_values("iso2")
    missing = status.loc[status["status"] != "ok", "iso2"].to_list()
    if missing:
        logger.warning("No near-town land for %s: their service areas would stop create_voronoi", missing)
    out = pd.concat(lands, ignore_index=True) if lands else gpd.GeoDataFrame(columns=["iso2", "fringe_km", "geometry"])
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=4326)
    with atomic_output(cfg["paths"]["near_town"]) as tmp:
        out.to_file(tmp, layer=KEEP_LAYER, driver="GPKG")
    with atomic_output(os.path.join(cfg["paths"]["output_dir"], "near_town_status.csv")) as tmp:
        status.to_csv(tmp, index=False)
    return out, status


def unpack(zip_path, folder):
    """Extract urban_rural_results.zip (the files of ``histograms``) to ``folder``."""
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(folder)
    return folder


# --------------------------------------------------------------------------- #
# Command line                                                                #
# --------------------------------------------------------------------------- #
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["fetch", "histograms", "fit", "masks", "layer_shares", "ratio"])
    parser.add_argument(
        "--results",
        default=None,
        help="fit: folder with the outputs of histograms (default: paths.output_dir) or urban_rural_results.zip",
    )
    parser.add_argument("--national", help="ratio: national_countries.csv of the size-measure validation")
    parser.add_argument("--candidate", help="ratio: the layer's candidate name, e.g. v3_lvl6_bfcb25ur_sz_mult__a1")
    parser.add_argument("--country-radius", help="ratio: the ur_country_radius.csv of the radii that layer was made with")
    parser.add_argument("--layer", help="layer_shares: a service-area layer (create_voronoi output)")
    parser.add_argument("--out", help="layer_shares: output csv")
    args = parser.parse_args(argv)
    cfg = load_config(script_name="urban_rural")
    if args.command == "fetch":
        fetch_smod(cfg)
    elif args.command == "histograms":
        compute_histograms(cfg)
    elif args.command == "masks":
        compute_masks(cfg)
    elif args.command == "ratio":
        national = pd.read_csv(args.national, keep_default_na=False, na_values=[""])
        radius = pd.read_csv(args.country_radius, keep_default_na=False, na_values=[""])
        ratio = pipeline_ratio(national, args.candidate, radius)
        items = [f"'{k}': {v:.3f}" for k, v in ratio.items()]
        print("pipeline_ratio: {\n  " + ",\n  ".join(", ".join(items[i : i + 8]) for i in range(0, len(items), 8)) + "\n}")
    elif args.command == "layer_shares":
        compute_layer_shares(cfg, args.layer, args.out)
    else:
        results = cfg["paths"]["output_dir"] if args.results is None else args.results
        if re.search(r"\.zip$", results):
            results = unpack(results, os.path.join(cfg["paths"]["output_dir"], "results"))
        tables = run_fit(cfg, results)
        with pd.option_context("display.width", 250):
            print(tables["ur_fit_summary.csv"].round(2).to_string(index=False))


if __name__ == "__main__":
    configure_logging()
    main()
