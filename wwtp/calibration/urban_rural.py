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

    fetch       GHS-SMOD: the one zip in the folder ``smod_url`` (one GeoTIFF, 1 km Mollweide) -> paths.smod_dir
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

Countries without JMP's urban and rural values use the total in every method.
"""

from __future__ import annotations

import argparse
import io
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
    aggregate_cells,
    block_area_km2,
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
METHODS = ("total", "urban", "joint", "two_reach")


# --------------------------------------------------------------------------- #
# GHS-SMOD                                                                    #
# --------------------------------------------------------------------------- #
def smod_zip_url(listing_url, html):
    """The one .zip linked from the folder listing ``html`` of ``listing_url``, as an absolute URL."""
    names = sorted(set(re.findall(r'href="([^"?/]+\.zip)"', html)))
    if len(names) != 1:
        raise ValueError(f"{listing_url}: expected one .zip in the folder listing, found {names}")
    return listing_url.rstrip("/") + "/" + names[0]


def fetch_smod(cfg):
    """Download the GHS-SMOD zip in the folder ``smod_url`` and extract its GeoTIFF to ``paths.smod_dir``."""
    folder = cfg["paths"]["smod_dir"]
    os.makedirs(folder, exist_ok=True)
    session = requests_session_with_retries()
    timeout = int(cfg["request_timeout_seconds"])
    listing = session.get(cfg["smod_url"], timeout=timeout)
    listing.raise_for_status()
    url = smod_zip_url(cfg["smod_url"], listing.text)
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        tifs = [m for m in archive.namelist() if m.lower().endswith(".tif")]
        if len(tifs) != 1:
            raise ValueError(f"{url}: expected one GeoTIFF in the zip, found {tifs}")
        with atomic_output(smod_path(cfg)) as tmp, open(tmp, "wb") as f:
            f.write(archive.read(tifs[0]))
    logger.info("GHS-SMOD: %s from %s (%d bytes zipped)", tifs[0], url, len(response.content))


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
        x, y = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True).transform(
            np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
        )
        col, row = ~src.transform @ (np.asarray(x), np.asarray(y))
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


def country_histograms(iso2, raster, plants, settings, keep_uids, localities):
    """One country's histograms, summary, the cells of the plants in ``keep_uids`` and its localities."""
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
    summary = {
        "iso2": iso2,
        "total_people": float(people.sum()),
        "n_cells": int(len(people)),
        "settled_km2": float(area.sum()),
        **{f"people_smod_{code}": float(people[smod == code].sum()) for code in [*settings["smod_classes"], 0]},
    }
    hist = {"density": [], "smod": [], "smod_class": []}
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
    for measure in settings["size_measures"]:
        size = plants[f"size_{measure}"].to_numpy(dtype=float)
        winner, dist = weighted_nearest(tree, cells, size, settings["candidate_plants"])
        t = thresholds(dist, size, winner, settings["radius_exponent"], settings["max_buffer"])
        hist["density"].append(histogram(q_bin["density"], n_q, t, people, edges))
        hist["smod"].append(histogram(q_bin["smod"], n_q, t, people, edges))
        hist["smod_class"].append(histogram(class_index, len(settings["smod_classes"]) + 1, t, people, edges))
        if keep.any():
            if keep_cells is None:  # the cells the kept plants win under the first measure
                keep_cells = np.flatnonzero(keep[winner] & np.isfinite(t))
                kept = {
                    "people": people[keep_cells],
                    "q_density": q["density"][keep_cells],
                    "q_smod": q["smod"][keep_cells],
                    "smod": smod[keep_cells],
                }
            kept[f"t_{measure}"] = t[keep_cells]
            kept[f"uid_{measure}"] = uids[winner[keep_cells]]
        if point_rows is not None:
            p_winner, p_dist = weighted_nearest(tree, point_xyz, size, settings["candidate_plants"])
            point_rows[f"t_{measure}"] = thresholds(
                p_dist, size, p_winner, settings["radius_exponent"], settings["max_buffer"]
            )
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
    }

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
    """{iso2: {ranking or 'smod_class': (bins, thresholds) people}} of one size measure, and the edges."""
    z = np.load(path)
    m = list(z["size_measures"]).index(measure)
    out = {}
    for i, iso in enumerate(z["iso2"]):
        out[str(iso)] = {name: z[f"h_{name}"][i, m].astype(float) for name in (*RANKINGS, "smod_class")}
    meta = {
        "edges": z["threshold_edges_km"],
        "rank_bins": int(z["rank_bins"]),
        "smod_classes": [int(c) for c in z["smod_classes"]],
        "radius_exponent": float(z["radius_exponent"]),
    }
    return out, meta


def split_urban(hist, urban_share):
    """People by threshold bin of the urban cells (the first ``urban_share`` of the rank) and the rural ones."""
    n_q = hist.shape[0]
    cut = float(np.clip(urban_share, 0.0, 1.0)) * n_q
    full = int(math.floor(cut))
    weight = np.zeros(n_q)
    weight[:full] = 1.0
    if full < n_q:
        weight[full] = cut - full
    urban = (hist * weight[:, None]).sum(axis=0)
    return urban, hist.sum(axis=0) - urban


def served_at(edges, h, r10k):
    """People with threshold below ``r10k`` (one value or an array), log-linear within a bin."""
    cum = np.cumsum(h)[: len(edges)]  # people with t < edges[j]
    return np.interp(np.log(np.asarray(r10k, dtype=float)), np.log(edges), cum)


def needed_r10k(edges, h, people, target, grid):
    """r10k at which the served share of ``people`` reaches ``target`` (first crossing on ``grid``) and where."""
    if people <= 0:
        return np.nan, "no people"
    share = served_at(edges, h, grid) / people
    if target <= share[0]:
        return float(grid[0]), "below grid"
    if target >= share[-1]:
        return float(grid[-1]), "above grid"
    j = int(np.argmax(share >= target))
    s0, s1 = share[j - 1], share[j]
    w = 0.0 if s1 == s0 else (target - s0) / (s1 - s0)
    return float(np.exp(np.log(grid[j - 1]) + w * (np.log(grid[j]) - np.log(grid[j - 1])))), "ok"


def country_table(hists, meta, ranking, countries, jmp, measure, limits, grid):
    """Per country: people, urban and rural curves (ranking), JMP shares, national scale k and needed radii.

    Radii are r10k, i.e. the threshold radius divided by k ** e (k = JMP total x people / sum of sizes,
    within ``limits``).
    """
    e, edges = meta["radius_exponent"], meta["edges"]
    info = countries.set_index("iso2")
    ref = jmp.set_index("iso3")
    rows = []
    for iso2, h in hists.items():
        iso3 = info.loc[iso2, "iso3"]
        if iso3 not in ref.index:
            continue
        r = ref.loc[iso3]
        hist = h[ranking]
        people = float(hist.sum())
        split = bool(r["has_split"])
        u_share = float(r["urban_share"]) if split else np.nan
        h_u, h_r = split_urban(hist, u_share) if split else (hist.sum(axis=0), np.zeros(hist.shape[1]))
        k = float(np.clip(r["total"] * people / info.loc[iso2, f"sum_size_{measure}"], limits["min"], limits["max"]))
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
            "urban_share": u_share,
            "has_split": split,
            "k": k,
            "factor": factor,
            "h_total": hist.sum(axis=0),
            "h_urban": h_u,
            "h_rural": h_r,
        }
        need = {
            "total": needed_r10k(edges, row["h_total"], people, row["C_total"], grid),
            "urban": needed_r10k(edges, h_u, row["people_urban"], row["C_urban"], grid)
            if split
            else needed_r10k(edges, row["h_total"], people, row["C_total"], grid),
            "rural": needed_r10k(edges, h_r, row["people_rural"], row["C_rural"], grid)
            if split
            else needed_r10k(edges, row["h_total"], people, row["C_total"], grid),
        }
        su, sr = served_at(edges, h_u, grid), served_at(edges, h_r, grid)
        loss = (su - row["C_urban"] * row["people_urban"]) ** 2 + (sr - row["C_rural"] * row["people_rural"]) ** 2
        need["joint"] = (
            float(grid[int(np.argmin(loss))]),
            "ok" if 0 < int(np.argmin(loss)) < len(grid) - 1 else "edge",
        )
        for name, (value, where) in need.items():
            row[f"needed_{name}"] = value / factor
            row[f"inside_{name}"] = where == "ok"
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
}


def fit_reach(t, needed, predictor, cap, train):
    """(a, b, c) of log r10k = a + b logit(C) + c log(A) on the ``train`` countries whose radius is inside the grid."""
    ok = train & t[f"inside_{needed}"].to_numpy()
    x = [logit(t.loc[ok, predictor]), np.log(t.loc[ok, "settled"])]
    return fit_linear(x, np.log(np.minimum(t.loc[ok, f"needed_{needed}"], cap)))


def predict_reach(t, coefficients, predictor, cap):
    a, b, c = coefficients
    share, settled = t[predictor].to_numpy(dtype=float), t["settled"].to_numpy(dtype=float)
    return np.minimum(np.exp(a + b * logit(share) + c * np.log(settled)), cap)


def served_shares(t, edges, r_urban, r_rural):
    """Urban, rural and total served shares of every country at the given r10k (times its k ** e)."""
    su = np.array([served_at(edges, h, r * f) for h, r, f in zip(t["h_urban"], r_urban, t["factor"])])
    sr = np.array([served_at(edges, h, r * f) for h, r, f in zip(t["h_rural"], r_rural, t["factor"])])
    pu, pr = t["people_urban"].to_numpy(), t["people_rural"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        return su / pu, np.where(pr > 0, sr / pr, np.nan), (su + sr) / (pu + pr)


def fit_methods(t, edges, methods, cap):
    """Per method: coefficients on all countries and the served shares with each SDG region left out."""
    out, regions = {}, t["region"].to_numpy()
    for method in methods:
        (need_u, pred_u), (need_r, pred_r) = METHOD_PARTS[method]
        all_rows = np.ones(len(t), dtype=bool)
        coef_u = fit_reach(t, need_u, pred_u, cap, all_rows)
        coef_r = fit_reach(t, need_r, pred_r, cap, all_rows)
        r_u, r_r = np.zeros(len(t)), np.zeros(len(t))
        for region in np.unique(regions):
            test = regions == region
            cu = fit_reach(t, need_u, pred_u, cap, ~test)
            cr = fit_reach(t, need_r, pred_r, cap, ~test)
            r_u[test] = predict_reach(t[test], cu, pred_u, cap)
            r_r[test] = predict_reach(t[test], cr, pred_r, cap)
        su, sr, st = served_shares(t, edges, r_u, r_r)
        out[method] = {
            "coef_urban": coef_u,
            "coef_rural": coef_r,
            "r10k_urban_left_out": r_u,
            "r10k_rural_left_out": r_r,
            "r10k_urban": predict_reach(t, coef_u, pred_u, cap),
            "r10k_rural": predict_reach(t, coef_r, pred_r, cap),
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
            "urban_part_mean_abs_pp": float(np.mean(np.abs(urban_part(f, t)[rural] - jmp_urban_part(t)[rural])) * 100),
            **{f"coef_urban_{n}": v for n, v in zip("abc", f["coef_urban"])},
            **{f"coef_rural_{n}": v for n, v in zip("abc", f["coef_rural"])},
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
def plant_rows(cells, units, matches, plants, t, fits, ranking, measure, samples, seed):
    """Class-balanced error per method and reference on the real catchments, and the paired bootstrap."""
    from .plant_check import bootstrap_errors

    info = t.set_index("iso2")
    site_iso = plants.set_index("SITE_UID")["iso2"]
    uid = cells[f"uid_{measure}"]
    iso = site_iso.reindex(uid).to_numpy()
    q = cells[f"q_{ranking}"]
    thr = cells[f"t_{measure}"]
    rows, preds = [], []
    methods = list(fits)
    for conf, method in enumerate(methods):
        f = fits[method]
        r_u = pd.Series(f["r10k_urban"] * t["factor"].to_numpy(), index=t["iso2"])
        r_r = pd.Series(f["r10k_rural"] * t["factor"].to_numpy(), index=t["iso2"])
        share = info["urban_share"].fillna(1.0)  # no split: every cell takes the urban reach (= total)
        urban = q < share.reindex(iso).to_numpy()
        reach = np.where(urban, r_u.reindex(iso).to_numpy(), r_r.reindex(iso).to_numpy())
        served = thr <= reach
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
        c = t.set_index("iso2").loc[iso2]
        share = c["urban_share"] if c["has_split"] else 1.0
        urban_cell = l[f"q_{ranking}"].to_numpy() < share
        town = l["people"].to_numpy() >= urban_min_people
        drained = (l["drainage"] / l["dwellings"]).clip(upper=1).to_numpy()
        people = l["people"].to_numpy(dtype=float)
        for method, f in fits.items():
            i = int(np.flatnonzero(t["iso2"].to_numpy() == iso2)[0])
            reach = np.where(urban_cell, f["r10k_urban"][i], f["r10k_rural"][i]) * c["factor"]
            served = l[f"t_{measure}"].to_numpy() <= reach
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
                        "drainage_share": float((drained[mask] * w).sum() / w.sum()),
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
    limits = cfg["size_scale_limits"]
    voronoi = load_config(script_name="create_voronoi")
    released = voronoi["radius_calibration"][cfg["released_size_measure"]]["by_connection"]
    summary, per_country, plants_out, plants_sum, districts, released_rows = [], [], [], [], [], []
    cells_path = os.path.join(results_dir, PLANT_CELLS)
    loc_path = os.path.join(results_dir, "ur_localities.csv.gz")
    for ranking in cfg["fit_rankings"]:
        t = country_table(hists, meta, ranking, countries, jmp, measure, limits, grid)
        for source in cfg["check_references"]:
            t[f"check_{source}"] = refs[f"{source}_share"].reindex(t["iso3"]).to_numpy(dtype=float)
        fits = fit_methods(t, meta["edges"], cfg["fit_methods"], float(cfg["cap_km"]))
        # the released rule (fitted on all countries with the total, the shares here are in sample)
        rel = predict_reach(
            t, (released["intercept"], released["slope"], released["spread_slope"]), "C_total", released["max_km"]
        )
        su, sr, st = served_shares(t, meta["edges"], rel, rel)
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
    return tables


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
    parser.add_argument("command", choices=["fetch", "histograms", "fit"])
    parser.add_argument(
        "--results",
        default=None,
        help="fit: folder with the outputs of histograms (default: paths.output_dir) or urban_rural_results.zip",
    )
    args = parser.parse_args(argv)
    cfg = load_config(script_name="urban_rural")
    if args.command == "fetch":
        fetch_smod(cfg)
    elif args.command == "histograms":
        compute_histograms(cfg)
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
