"""wwtp.calibration.urban_rural: GHS-SMOD sampling, ranks, thresholds, histograms and the urban/rural fit."""

import numpy as np
import pandas as pd
import pytest
import yaml
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

from wwtp.calibration import connection_radius as cr
from wwtp.calibration import urban_rural as ur

pytestmark = pytest.mark.unit

EDGES = ur.threshold_edges({"start": 0.001, "stop": 1000.0, "count": 241})
MOLLWEIDE = "ESRI:54009"


def _population(path, values, origin=(5.0, 52.0), cell=0.01):
    profile = {
        "driver": "GTiff", "height": values.shape[0], "width": values.shape[1], "count": 1,
        "dtype": "float32", "crs": "EPSG:4326", "transform": from_origin(origin[0], origin[1], cell, cell),
        "nodata": -99999.0,
    }  # fmt: skip
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values.astype("float32"), 1)


def _smod(path, lon0, lat0, lon1, lat1, classes):
    """A 1 km Mollweide raster over the box, filled with ``classes(x, y)`` (metres)."""
    to = Transformer.from_crs("EPSG:4326", MOLLWEIDE, always_xy=True)
    xs, ys = to.transform([lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1])
    x0, y1 = np.floor(min(xs) / 1000) * 1000 - 2000, np.ceil(max(ys) / 1000) * 1000 + 2000
    width, height = int((max(xs) - x0) / 1000) + 3, int((y1 - min(ys)) / 1000) + 3
    xc = x0 + (np.arange(width) + 0.5) * 1000
    yc = y1 - (np.arange(height) + 0.5) * 1000
    values = classes(*np.meshgrid(xc, yc)).astype("int16")
    profile = {
        "driver": "GTiff", "height": height, "width": width, "count": 1, "dtype": "int16",
        "crs": MOLLWEIDE, "transform": from_origin(x0, y1, 1000, 1000), "nodata": -200,
    }  # fmt: skip
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(values, 1)


# --------------------------------------------------------------------------- #
# Building blocks                                                             #
# --------------------------------------------------------------------------- #
def test_smod_is_read_at_the_point_and_nodata_is_zero(tmp_path):
    def classes(x, y):
        out = np.where(x < np.median(x), 30, 11)
        out[0, 0] = -200
        return out

    _smod(tmp_path / "s.tif", 5.0, 51.5, 6.0, 52.0, classes)
    with rasterio.open(tmp_path / "s.tif") as src:
        band, transform = src.read(1), src.transform
    lon = np.array([5.05, 5.95, 5.5, 20.0])
    lat = np.array([51.8, 51.8, 51.6, 10.0])  # the last point lies outside the raster
    got = ur.smod_at(str(tmp_path / "s.tif"), lon, lat, strip_rows=3)
    x, y = Transformer.from_crs("EPSG:4326", MOLLWEIDE, always_xy=True).transform(lon[:3], lat[:3])
    inv = ~transform
    col, row = inv.a * np.asarray(x) + inv.c, inv.e * np.asarray(y) + inv.f
    assert list(got[:3]) == list(band[np.floor(row).astype(int), np.floor(col).astype(int)])
    assert got[0] == 30 and got[1] == 11 and got[3] == 0


def test_ranks_put_the_densest_and_the_most_urban_class_first():
    people = np.array([10.0, 30.0, 20.0, 40.0])
    density = np.array([100.0, 50.0, 300.0, 10.0])
    smod = np.array([12, 30, 13, 30])
    q = ur.cell_ranks(people, density, smod, [30, 23, 22, 21, 13, 12, 11, 10])
    assert np.argsort(q["density"]).tolist() == [2, 0, 1, 3]
    assert np.argsort(q["smod"]).tolist() == [1, 3, 2, 0]  # class 30 first, density within it
    # the middle of each cell's span of the people
    assert q["smod"][1] == pytest.approx(15 / 100) and q["smod"][0] == pytest.approx(95 / 100)


def test_threshold_serves_exactly_the_cells_of_the_rule():
    rng = np.random.default_rng(3)
    plants = rng.uniform([5.0, 51.0], [6.0, 52.0], size=(30, 2))
    cells = rng.uniform([5.0, 51.0], [6.0, 52.0], size=(4000, 2))
    size = rng.lognormal(9, 1.5, 30)
    winner, dist = cr.weighted_nearest(cKDTree(cr.sphere_xyz(*plants.T)), cr.sphere_xyz(*cells.T), size, 30)
    t = ur.thresholds(dist, size, winner, 0.3, 30_000.0)
    for r10k in (0.7, 3.75, 9.0):
        for k in (0.4, 1.0, 3.0):
            radius = np.minimum(r10k * (k * size / 1e4) ** 0.3 * 1000.0, 30_000.0)
            assert np.array_equal(dist <= radius[winner], t <= r10k * k**0.3)


def test_rural_people_within_reach_and_fringe_width():
    fringe_edges = np.array([1.0, 2.0, 5.0])
    rng = np.random.default_rng(2)
    t = rng.lognormal(1.0, 1.0, 3000)
    f = rng.uniform(0.0, 8.0, 3000)
    people = rng.uniform(1, 10, 3000)
    h = ur.histogram(np.searchsorted(fringe_edges, f, side="right"), 4, t, people, EDGES)
    r = EDGES[130]
    assert ur.served_rural(EDGES, fringe_edges, h, r, np.inf) == pytest.approx(people[t < r].sum())
    for g in fringe_edges:  # exact at the edges
        assert ur.served_rural(EDGES, fringe_edges, h, r, g) == pytest.approx(people[(t < r) & (f < g)].sum())
    assert ur.served_rural(EDGES, fringe_edges, h, r, 0.5) == pytest.approx(people[(t < r) & (f < 1)].sum() / 2)


def test_needed_radius_gives_back_the_target():
    rng = np.random.default_rng(4)
    t = rng.lognormal(1.0, 1.0, 5000)
    people = rng.uniform(1, 10, 5000)
    h = ur.histogram(np.zeros(5000, dtype=np.int64), 1, t, people, EDGES)[0]
    grid = np.geomspace(0.01, 200, 500)
    r, where = ur.needed_r10k(EDGES, h, people.sum(), 0.4, grid)
    assert where == "ok"
    assert ur.served_at(EDGES, h, r) / people.sum() == pytest.approx(0.4, abs=0.003)
    # the histogram CDF agrees with the cells at bin edges
    assert ur.served_at(EDGES, h, EDGES[120]) == pytest.approx(people[t < EDGES[120]].sum())


# --------------------------------------------------------------------------- #
# One country end to end                                                      #
# --------------------------------------------------------------------------- #
def _country(tmp_path, seed=5):
    rng = np.random.default_rng(seed)
    n = 60
    yy, xx = np.mgrid[0:n, 0:n]
    city = 5000 * np.exp(-((xx - 20) ** 2 + (yy - 25) ** 2) / 30) + 2000 * np.exp(
        -((xx - 45) ** 2 + (yy - 40) ** 2) / 15
    )
    values = city + rng.uniform(0, 20, size=(n, n))
    _population(tmp_path / "pop.tif", values)
    _smod(tmp_path / "smod.tif", 4.9, 51.3, 5.7, 52.1, lambda x, y: np.where(rng.random(x.shape) < 0.3, 30, 12))
    lon0, lat0 = 5.0, 52.0
    plants = pd.DataFrame(
        {
            "SITE_UID": [7, 8, 9],
            "iso2": "XX",
            "lon": [lon0 + 0.205, lon0 + 0.455, lon0 + 0.1],
            "lat": [lat0 - 0.255, lat0 - 0.405, lat0 - 0.55],
            "size_combined_25": [200_000.0, 50_000.0, 3_000.0],
        }
    )
    settings = {
        "aggregate_cells": 2, "candidate_plants": 3, "size_measures": ["combined_25"], "radius_exponent": 0.3,
        "max_buffer": 20_000.0, "rank_bins": 20, "edges": EDGES, "smod_path": str(tmp_path / "smod.tif"),
        "smod_classes": [30, 23, 22, 21, 13, 12, 11, 10], "smod_strip_rows": 7,
        "fringe_edges": np.array([0.5, 1.05, 1.5, 2.05, 2.55, 3.05, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]),
    }  # fmt: skip
    return plants, settings


def test_histograms_reproduce_the_stand_in_by_rank(tmp_path):
    plants, settings = _country(tmp_path)
    localities = pd.DataFrame(
        {"lon": [5.2, 5.5], "lat": [51.75, 51.6], "people": [3000.0, 200.0], "dwellings": [800.0, 50.0],
         "drainage": [700.0, 10.0], "district": ["001", "002"]}
    )  # fmt: skip
    summary, hist, kept, points = ur.country_histograms(
        "XX", str(tmp_path / "pop.tif"), plants, settings, np.array([7]), localities, 0.4
    )
    lon, lat, people = cr.aggregate_cells(str(tmp_path / "pop.tif"), 2)
    assert summary["total_people"] == pytest.approx(people.sum())
    for name in ("density", "smod", "smod_class"):
        assert hist[name][0].sum() == pytest.approx(people.sum(), rel=1e-5)
    # density falls along the density ranking
    by_rank = hist["density_by_rank"][0]
    assert np.all(np.diff(by_rank[by_rank > 0]) <= 1e-3)
    # served people of the urban and rural cells (densest 40 % of the people urban), straight from the cells
    size = plants["size_combined_25"].to_numpy()
    tree = cKDTree(cr.sphere_xyz(plants["lon"], plants["lat"]))
    cells = cr.sphere_xyz(lon, lat)
    winner, dist = cr.weighted_nearest(tree, cells, size, 3)
    area = cr.block_area_km2(str(tmp_path / "pop.tif"), 2, lat)
    q = ur.rank_share(people, np.argsort(-(people / area), kind="stable"))
    urban = q < 0.4
    assert summary["urban_people_density"] == pytest.approx(people[urban].sum())
    to_urban = cKDTree(cells[urban]).query(cells)[0] / 1000.0
    near = np.minimum(to_urban, dist / 1000.0)
    rural_hist = hist["fringe_density"][0]
    urban_hist = hist["density"][0].sum(axis=0) - rural_hist.sum(axis=0)
    fringe_edges = settings["fringe_edges"]
    for r10k in (EDGES[100], EDGES[140]):  # bin edges: the histogram is exact there
        served = dist <= np.minimum(r10k * (size / 1e4) ** 0.3 * 1000.0, 20_000.0)[winner]
        assert ur.served_at(EDGES, urban_hist, r10k) == pytest.approx(people[served & urban].sum(), rel=1e-4)
        rural = served & ~urban
        assert ur.served_rural(EDGES, fringe_edges, rural_hist, r10k, np.inf) == pytest.approx(
            people[rural].sum(), rel=1e-4
        )
        for g in (1.05, 3.05):  # a fringe edge: exact
            expected = people[rural & (near < g)].sum()
            assert ur.served_rural(EDGES, fringe_edges, rural_hist, r10k, g) == pytest.approx(expected, rel=1e-4)
    # the kept cells are those plant 7 wins, with its thresholds and distances
    mine = (plants["SITE_UID"].to_numpy()[winner] == 7) & (dist <= 20_000.0)
    assert kept["people"].sum() == pytest.approx(people[mine].sum(), rel=1e-5)
    assert set(kept["uid_combined_25"]) == {7}
    assert kept["f_density"][kept["q_density"] < 0.4] == pytest.approx(0.0)
    assert np.all(kept["d_combined_25"] <= 20.0)
    assert {"f_density", "f_smod", "t_combined_25", "d_combined_25"} <= set(points.columns)
    assert np.all(np.isfinite(points["t_combined_25"]))
    # without JMP's split every cell is urban
    summary, hist, _, _ = ur.country_histograms(
        "XX", str(tmp_path / "pop.tif"), plants, settings, np.array([]), None, np.nan
    )
    assert hist["fringe_density"].sum() == 0.0 and summary["urban_people_smod"] == pytest.approx(people.sum())


# --------------------------------------------------------------------------- #
# Fit                                                                         #
# --------------------------------------------------------------------------- #
def test_jmp_values_of_the_nearest_year(tmp_path):
    frame = pd.DataFrame(
        {
            "iso3": ["AAA", "AAA", "BBB", "CCC"],
            "year": [2020, 2023, 2022, 2010],
            "region_sdg": ["R1", "R1", "R2", "R2"],
            "san_sew_sm_t": [10.0, 20.0, 90.0, 50.0],
            "san_sew_sm_u": [15.0, 30.0, np.nan, 60.0],
            "san_sew_sm_r": [2.0, 4.0, np.nan, 40.0],
            "prop_u": [50.0, 52.0, 80.0, 50.0],
        }
    )
    with pd.ExcelWriter(tmp_path / "jmp.xlsx") as writer:
        frame.to_excel(writer, sheet_name="san", index=False)
    series = {"total": "san_sew_sm_t", "urban": "san_sew_sm_u", "rural": "san_sew_sm_r", "urban_share": "prop_u"}
    jmp = ur.read_jmp_urban_rural(str(tmp_path / "jmp.xlsx"), series, 2022, 5).set_index("iso3")
    assert list(jmp.index) == ["AAA", "BBB"]  # CCC: 12 years away
    assert jmp.loc["AAA", "year"] == 2023 and jmp.loc["AAA", "urban"] == pytest.approx(0.30)
    assert jmp.loc["AAA", "has_split"] and not jmp.loc["BBB", "has_split"]


FRINGE_EDGES = np.array([0.5, 1.05, 1.5, 2.05, 2.55, 3.05, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0])


def _cells(rng, people, urban_share, n=3000):
    """Cells of one country: urban ones near their plants; rural ones in a peri-urban ring around the town
    (close to the urban fabric, on every side of it) and remote ones (far from the town; more of them
    right next to a plant, which sits at the town's edge)."""
    n_u = int(n * urban_share)
    n_f = (n - n_u) * 2 // 5
    n_r = n - n_u - n_f
    t = np.concatenate(
        [
            rng.lognormal(np.log(1.5), 0.7, n_u),
            rng.lognormal(np.log(3.0), 0.5, n_f),
            rng.lognormal(np.log(3.0), 1.0, n_r),
        ]
    )
    near = np.concatenate([np.zeros(n_u), rng.uniform(0.5, 3.0, n_f), rng.uniform(4.0, 40.0, n_r)])
    w = np.concatenate(
        [np.full(n_u, people * urban_share / n_u), np.full(n - n_u, people * (1 - urban_share) / max(n - n_u, 1))]
    )
    urban = np.arange(n) < n_u
    ring = (np.arange(n) >= n_u) & (np.arange(n) < n_u + n_f)
    return t, near, w, urban, ring


def _histograms(t, near, w, urban, n_q=20):
    q_bin = np.where(urban, 0, n_q - 1)
    h = ur.histogram(q_bin, n_q, t, w, EDGES)
    g_bin = np.searchsorted(FRINGE_EDGES, near[~urban], side="right")
    fringe = ur.histogram(g_bin, len(FRINGE_EDGES) + 1, t[~urban], w[~urban], EDGES)
    return {"density": h, "smod": h, "smod_class": h[:8], "fringe_density": fringe, "fringe_smod": fringe}


def _synthetic_world(n_countries=24, seed=6):
    """Countries with urban cells, a peri-urban ring and remote rural cells; each country's network reaches
    its urban cells and its ring up to a reach of its own (JMP's shares follow from it); plant sizes."""
    rng = np.random.default_rng(seed)
    hists, rows, jmp = {}, [], []
    regions = ["R1", "R2", "R3", "R4"]
    for i in range(n_countries):
        iso2, iso3 = f"{chr(65 + i // 26)}{chr(65 + i % 26)}", f"X{i:02d}"
        split = i % 6 != 0
        urban_share = rng.uniform(0.3, 0.8)
        people = rng.uniform(1e6, 4e6)
        t, near, w, urban, ring = _cells(rng, people, urban_share if split else 1.0)
        network = rng.lognormal(np.log(2.5), 0.6)
        c_urban = float(w[urban & (t <= network)].sum() / w[urban].sum())
        c_rural = float(w[ring & (t <= network)].sum() / w[~urban].sum()) if split else c_urban
        hists[iso2] = _histograms(t, near, w, urban)
        total = urban_share * c_urban + (1 - urban_share) * c_rural if split else c_urban
        rows.append(
            {"iso2": iso2, "iso3": iso3, "urban_share": urban_share if split else np.nan,
             "settled_km2_per_1000": rng.uniform(1, 20), "sum_size_combined_25": total * people}
        )  # fmt: skip
        jmp.append(
            {"iso3": iso3, "region_sdg": regions[i % 4], "total": total, "urban": c_urban, "rural": c_rural,
             "urban_share": urban_share, "has_split": split, "year": 2022}
        )  # fmt: skip
    meta = {"edges": EDGES, "fringe_edges": FRINGE_EDGES, "rank_bins": 20, "smod_classes": [30], "radius_exponent": 0.3}
    return hists, meta, pd.DataFrame(rows), pd.DataFrame(jmp)


GRID = np.geomspace(0.01, 200, 500)
FRINGE_GRID = np.geomspace(0.1, 50, 300)
LIMITS = {"min": 0.1, "max": 10}


def test_urban_and_rural_targets_are_met_in_sample_and_improve_the_rural_error():
    hists, meta, countries, jmp = _synthetic_world()
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID)
    assert len(t) == len(jmp)
    split = t["has_split"].to_numpy()
    no_fringe = np.full(len(t), np.inf)
    su, sr, st = ur.served_shares(t, meta, t["needed_total"], t["needed_total"], no_fringe)
    assert st == pytest.approx(t["C_total"].to_numpy(), abs=0.005)
    # two reaches and the fringe width both meet urban and rural, each country at its own values
    su2, sr2, _ = ur.served_shares(t, meta, t["needed_urban"], t["needed_rural"], no_fringe)
    inside = split & t["inside_fringe"].to_numpy()
    su3, sr3, _ = ur.served_shares(t, meta, t["needed_urban"], t["needed_urban"], t["needed_fringe"].to_numpy())
    for urban_share, rural_share in ((su2, sr2), (su3, sr3)):
        assert urban_share[inside] == pytest.approx(t["C_urban"].to_numpy()[inside], abs=0.005)
        assert rural_share[inside] == pytest.approx(t["C_rural"].to_numpy()[inside], abs=0.005)
    # one reach on the total misses the rural share where urban and rural differ a lot
    assert np.mean(np.abs(sr[split] - t["C_rural"].to_numpy()[split])) > 0.03
    fits = ur.fit_methods(
        t, meta, list(ur.METHODS), cap=40.0, fringe_cap=50.0, fringe_grid=FRINGE_GRID, fallback=np.full(len(t), 3.0)
    )
    rows = {r["method"]: r for r in ur.error_rows(t, fits, "density", [])}
    assert rows["fringe"]["rural_mean_abs_pp"] < rows["total"]["rural_mean_abs_pp"]
    assert rows["fringe"]["urban_mean_abs_pp"] < rows["total"]["urban_mean_abs_pp"]
    assert np.isfinite(rows["fringe"]["fringe_km_median"]) and not np.isfinite(rows["total"]["fringe_km_median"])
    # without JMP's split every method is the total one
    no_split = ~split
    assert fits["fringe"]["r10k_urban"][no_split] == pytest.approx(fits["urban"]["r10k_urban"][no_split])
    assert np.all(np.isinf(fits["fringe"]["fringe_km"][no_split]))


def test_each_country_takes_its_own_radius_from_jmp_urban_and_the_rule_outside_the_grid():
    hists, meta, countries, jmp = _synthetic_world()
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID)
    split = t["has_split"].to_numpy()
    t.loc[t.index[0], "inside_urban" if split[0] else "inside_total"] = False  # pretend: outside the grid
    fallback = np.full(len(t), 2.5)
    r10k, source = ur.country_reach(t, fallback, cap=40.0)
    assert r10k[0] == 2.5 and source[0] == "rule"
    own = np.where(split, t["needed_urban"], t["needed_total"])
    assert r10k[1:] == pytest.approx(np.minimum(own[1:], 40.0))
    assert set(source[1:][split[1:]]) == {"jmp_urban"} and set(source[1:][~split[1:]]) == {"jmp_total"}
    assert ur.country_reach(t, fallback, cap=1.0)[0][1:].max() <= 1.0
    # above the grid (needed beyond any radius of the grid): the cap, not the rule
    above = t.copy()
    col = "needed_urban" if split[0] else "needed_total"
    above.loc[above.index[0], col] = 200.0
    r_above, s_above = ur.country_reach(above, fallback, cap=40.0)
    assert r_above[0] == 40.0 and s_above[0] != "rule"
    fits = ur.fit_methods(
        t, meta, ["country", "country_trim"], cap=40.0, fringe_cap=50.0, fringe_grid=FRINGE_GRID, fallback=fallback
    )
    c, ct = fits["country"], fits["country_trim"]
    ok = np.arange(len(t)) > 0
    # in sample: the urban people (and the total without the split) are served as JMP says
    assert c["served_urban"][ok & split] == pytest.approx(t["C_urban"].to_numpy()[ok & split], abs=0.005)
    assert c["served_total"][ok & ~split] == pytest.approx(t["C_total"].to_numpy()[ok & ~split], abs=0.005)
    assert np.all(np.isinf(c["fringe_km"]))
    assert ct["fringe_km"] == pytest.approx(ur.trim_width(t, meta, r10k, FRINGE_GRID))
    assert ct["served_urban"] == pytest.approx(c["served_urban"])
    with pytest.raises(ValueError, match="fallback"):
        ur.fit_methods(t, meta, ["country"], cap=40.0, fringe_cap=50.0, fringe_grid=FRINGE_GRID)


def test_the_trim_brings_over_served_rural_people_down_to_jmp_and_leaves_the_rest_alone():
    """Where a reach serves more rural people than JMP reports, the width solved for that country serves
    JMP's rural share; urban cells, countries served too little and countries without JMP's split keep
    every cell of the reach."""
    hists, meta, countries, jmp = _synthetic_world()
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID)
    # the total's reach over-serves the rural people; half of it under JMP's rural reach serves too few
    every_other = np.arange(len(t)) % 2 == 1
    reach = np.where(every_other, t["needed_rural"].to_numpy() / 2, t["needed_total"].to_numpy())
    no_fringe = np.full(len(t), np.inf)
    su, sr, _ = ur.served_shares(t, meta, reach, reach, no_fringe)
    g = ur.trim_width(t, meta, reach, FRINGE_GRID)
    split, c_r = t["has_split"].to_numpy(), t["C_rural"].to_numpy()
    over = split & (sr > c_r)
    assert over.any() and (split & (sr <= c_r)).any() and (~split).any()
    assert np.all(np.isfinite(g[over])) and np.all(np.isinf(g[~over]))
    su2, sr2, _ = ur.served_shares(t, meta, reach, reach, g)
    assert su2 == pytest.approx(su)
    reachable = over & (g > FRINGE_GRID[0])
    assert sr2[reachable] == pytest.approx(c_r[reachable], abs=0.005)
    assert np.all(sr2[over] <= sr[over]) and sr2[~over] == pytest.approx(sr[~over], nan_ok=True)
    # as a method: the reach of the base method, trimmed with the left-out reach
    fits = ur.fit_methods(t, meta, ["joint", "joint_trim"], cap=40.0, fringe_cap=50.0, fringe_grid=FRINGE_GRID)
    assert fits["joint_trim"]["r10k_urban_left_out"] == pytest.approx(fits["joint"]["r10k_urban_left_out"])
    assert fits["joint_trim"]["served_urban"] == pytest.approx(fits["joint"]["served_urban"])
    expected = ur.trim_width(t, meta, fits["joint"]["r10k_rural_left_out"], FRINGE_GRID)
    assert fits["joint_trim"]["fringe_km_left_out"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="fringe grid"):
        ur.fit_methods(t, meta, ["joint_trim"], cap=40.0, fringe_cap=50.0)


def test_the_fringe_width_serves_the_peri_urban_ring_and_two_reaches_the_cells_near_the_plant():
    """A town plant's network reaches the urban cells and the ring around the town within its reach, not the
    remote rural cells, even those next to the plant at the town's edge. With JMP's urban and rural shares
    from that truth, the fringe width picks the ring; a rural reach measured from the plant picks the
    rural cells nearest the plant, remote ones included."""
    rng = np.random.default_rng(11)
    urban_share = 0.6
    t, near, w, urban, ring = _cells(rng, 2e6, urban_share, n=20_000)
    network = 4.0  # the network's reach (threshold units)
    c_urban = float(w[urban & (t <= network)].sum() / w[urban].sum())
    c_rural = float(w[ring & (t <= network)].sum() / w[~urban].sum())
    hists = {"AA": _histograms(t, near, w, urban)}
    countries = pd.DataFrame(
        [
            {
                "iso2": "AA",
                "iso3": "AAA",
                "urban_share": urban_share,
                "settled_km2_per_1000": 5.0,
                "sum_size_combined_25": 1e6,
            }
        ]
    )
    total = urban_share * c_urban + (1 - urban_share) * c_rural
    jmp = pd.DataFrame(
        [{"iso3": "AAA", "region_sdg": "R1", "total": total, "urban": c_urban, "rural": c_rural,
          "urban_share": urban_share, "has_split": True, "year": 2022}]
    )  # fmt: skip
    meta = {"edges": EDGES, "fringe_edges": FRINGE_EDGES, "rank_bins": 20, "smod_classes": [30], "radius_exponent": 0.3}
    row = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID).iloc[0]
    assert row["inside_fringe"] and row["inside_rural"]
    reach = row["needed_urban"] * row["factor"]
    two = ur.served_flag(urban, t, near, reach, row["needed_rural"] * row["factor"], np.inf)
    fringe = ur.served_flag(urban, t, near, reach, reach, row["needed_fringe"])
    rural_people = w[~urban].sum()
    for served in (two, fringe):  # both meet JMP's rural share
        assert w[served & ~urban].sum() / rural_people == pytest.approx(c_rural, abs=0.01)

    def ring_part(served):
        return w[served & ring].sum() / w[served & ~urban].sum()

    assert ring_part(fringe) > 0.9 and ring_part(two) < 0.6


def test_fit_runs_end_to_end_on_histogram_outputs(tmp_path, monkeypatch):
    hists, meta, countries, jmp = _synthetic_world(n_countries=12)
    order = list(hists)
    np.savez_compressed(
        tmp_path / ur.HISTOGRAMS,
        iso2=np.array(order), size_measures=np.array(["combined_25"]), threshold_edges_km=EDGES,
        rank_bins=np.array(20), smod_classes=np.array([30]), radius_exponent=np.array(0.3), fringe_edges_km=FRINGE_EDGES,
        **{f"h_{n}": np.stack([hists[i][n] for i in order])[:, None]
           for n in ("density", "smod", "smod_class", "fringe_density", "fringe_smod")},
    )  # fmt: skip
    countries.to_csv(tmp_path / "ur_countries.csv", index=False)
    pd.DataFrame({"iso3": jmp["iso3"], "sdg631_share": jmp["total"] + 0.05}).to_csv(
        tmp_path / "reference_table.csv", index=False
    )
    monkeypatch.setattr(ur, "read_jmp_urban_rural", lambda *a: jmp)

    def fake_config(script_name):
        assert script_name == "create_voronoi"
        rule = {"intercept": 1.077, "slope": 0.212, "spread_slope": 0.220, "max_km": 8.0}
        return {"radius_calibration": {"combined_25_spread": {"by_connection": rule}}}

    monkeypatch.setattr(ur, "load_config", fake_config)
    cfg = {
        "fit_size_measure": "combined_25", "released_size_measure": "combined_25_spread",
        "fit_rankings": ["density"], "fit_methods": ["total", "two_reach", "fringe", "country_trim"],
        "country_method": "country_trim", "country_ranking": "density",
        "fit_grid_km": {"start": 0.01, "stop": 200.0, "count": 300}, "size_scale_limits": {"min": 0.1, "max": 10},
        "fringe_grid_km": {"start": 0.1, "stop": 50.0, "count": 200}, "fringe_cap_km": 50.0,
        "cap_km": 8.0, "jmp_series": {}, "year": 2022, "reference_max_year_gap": 5, "check_references": ["sdg631"],
        "urban_locality_min_people": 2500, "plant_bootstrap_samples": 10, "plant_bootstrap_seed": 0,
        "paths": {"jmp": "unused", "output_dir": str(tmp_path / "out")},
    }  # fmt: skip
    tables = ur.run_fit(cfg, str(tmp_path))
    summary = tables["ur_fit_summary.csv"]
    assert set(summary["method"]) == {"total", "two_reach", "fringe", "country_trim"}
    assert summary["sdg631_n"].iloc[0] == len(jmp)
    released = tables["ur_released.csv"]
    assert released["r10k"].max() <= 8.0 and released["served_total"].between(0, 1).all()
    assert (tmp_path / "out" / "ur_fit_countries.csv").exists()
    # the per-country radii and widths, as create_voronoi reads them
    country = tables["ur_country_radius.csv"]
    assert len(country) == len(jmp) and country["r10k_km"].le(8.0).all()
    snippet = yaml.safe_load((tmp_path / "out" / "ur_country_radius.yaml").read_text())
    own = country[country["r10k_source"] != "rule"]
    assert snippet["by_country"] == pytest.approx(dict(zip(own["iso2"], own["r10k_km"])), abs=5e-4)
    cut = country[country["fringe_km"].notna()]
    assert snippet["rural_fringe_km"] == pytest.approx(dict(zip(cut["iso2"], cut["fringe_km"])), abs=5e-3)
    assert len(cut) > 0


def test_plants_and_localities_follow_each_methods_reach(tmp_path):
    hists, meta, countries, jmp = _synthetic_world(n_countries=8)
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID)
    fits = ur.fit_methods(t, meta, ["total", "two_reach", "fringe"], cap=40.0, fringe_cap=50.0)
    iso2 = t.loc[t["has_split"], "iso2"].iloc[0]
    i = int(np.flatnonzero(t["iso2"].to_numpy() == iso2)[0])
    rng = np.random.default_rng(8)
    n = 4000
    cells = {
        "people": rng.uniform(1, 100, n),
        "q_density": rng.uniform(0, 1, n),
        "t_combined_25": rng.lognormal(1.0, 1.0, n),
        "uid_combined_25": rng.integers(0, 40, n),
        "d_combined_25": rng.uniform(0, 20, n),
    }
    cells["f_density"] = np.where(cells["q_density"] < t.loc[i, "urban_share"], 0.0, rng.uniform(0.5, 30, n))
    plants = pd.DataFrame({"SITE_UID": np.arange(40), "iso2": iso2})
    matches = pd.DataFrame({"reference": "ref_a", "unit": [str(u // 2) for u in range(40)], "SITE_UID": np.arange(40)})
    units = pd.DataFrame(
        {"reference": "ref_a", "iso2": iso2, "unit": [str(u) for u in range(20)], "ref": rng.uniform(1e3, 1e6, 20)}
    )
    rows, summary = ur.plant_rows(cells, units, matches, plants, t, fits, "density", "combined_25", 20, 0)
    # the people a plant serves: its cells within the reach of their class, rural ones within the fringe
    f = fits["fringe"]
    urban = cells["q_density"] < t.loc[i, "urban_share"]
    near = np.minimum(cells["f_density"], cells["d_combined_25"])
    reach = f["r10k_urban"][i] * t.loc[i, "factor"]
    served = (cells["t_combined_25"] <= reach) & (urban | (near <= f["fringe_km"][i]))
    assert 0 < (served & ~urban).sum() < (~urban & (cells["t_combined_25"] <= reach)).sum()
    per_plant = np.bincount(cells["uid_combined_25"][served], weights=cells["people"][served], minlength=40)
    per_unit = per_plant.reshape(20, 2).sum(axis=1)  # unit u = plants 2u and 2u + 1
    from wwtp.calibration.service_radius import class_balanced_error

    expected = 10 ** class_balanced_error(per_unit, units["ref"].to_numpy())
    got = rows.set_index("method").loc["fringe"]
    assert got["n_units"] == 20 and got["class_balanced_error_x"] == pytest.approx(expected)
    assert set(summary["method"]) == {"total", "two_reach", "fringe"}
    assert summary["worse_than_total_share"].iloc[0] == 0.0
    loc = pd.DataFrame(
        {"reference": "mx", "iso2": iso2, "people": [5000.0, 100.0, 300.0], "dwellings": [1000.0, 30.0, 80.0],
         "drainage": [900.0, 3.0, 40.0], "q_density": [0.05, 0.9, 0.95], "t_combined_25": [0.5, 0.5, 500.0],
         "f_density": [0.0, 0.8, 25.0], "d_combined_25": [1.0, 3.0, 40.0]}
    )  # fmt: skip
    d = pd.DataFrame(ur.district_rows(loc, t, fits, "density", "combined_25", 2500)).set_index(["method", "localities"])
    assert d.loc[("two_reach", "urban localities"), "people"] == 5000.0
    assert d.loc[("two_reach", "rural localities"), "drainage_share"] == pytest.approx(
        (3 / 30 * 100 + 40 / 80 * 300) / 400
    )
    assert d.loc[("total", "all"), "urban_cells_share"] == pytest.approx(5000 / 5400)


def test_histograms_command_writes_what_fit_reads(tmp_path, monkeypatch):
    """compute_histograms on two small countries (inputs mocked), then run_fit on its zip."""
    plants_a, settings = _country(tmp_path)
    (tmp_path / "b").mkdir()
    plants_b, _ = _country(tmp_path / "b", seed=9)
    plants = pd.concat([plants_a.assign(iso2="NL"), plants_b.assign(iso2="MX")], ignore_index=True)
    plants = plants.drop(columns="SITE_UID").assign(uwwCode=None, cwns=None)
    monkeypatch.setattr(ur, "load_plants", lambda cfg: plants.copy())
    rasters = {"NL": str(tmp_path / "pop.tif"), "MX": str(tmp_path / "b" / "pop.tif")}
    monkeypatch.setattr(ur, "raster_for_year", lambda iso2, folder, year: rasters[iso2])
    monkeypatch.setattr(ur, "smod_path", lambda cfg: str(tmp_path / "smod.tif"))
    units = pd.DataFrame({"reference": "nl_cbs", "iso2": "NL", "unit": ["1", "2"], "ref": [3e5, 4e4]})
    matches = pd.DataFrame({"reference": "nl_cbs", "unit": ["1", "2"], "SITE_UID": [0, 1]})
    status = pd.DataFrame({"reference": ["nl_cbs"], "status": ["ok"]})
    from wwtp.calibration import plant_check

    monkeypatch.setattr(plant_check, "build_references", lambda cfg, sv, pts: (units, matches, status))
    localities = pd.DataFrame(
        {"district": ["001", "001", "002"], "lon": [5.2, 5.3, 5.5], "lat": [51.75, 51.7, 51.6],
         "people": [3000.0, 100.0, 200.0], "dwellings": [800.0, 30.0, 50.0], "drainage": [700.0, 2.0, 10.0]}
    )  # fmt: skip
    monkeypatch.setattr(plant_check, "read_localities", lambda path, spec: localities)
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "f").touch()  # the census file (read_localities is mocked)
    refs = pd.DataFrame({"iso3": ["NLD", "MEX"], "sdg631_share": [0.95, 0.5]})
    monkeypatch.setattr(ur, "read_references", lambda cfg: refs)
    monkeypatch.setattr(ur, "load_config", lambda script_name: {})
    jmp = pd.DataFrame(
        {"iso3": ["NLD", "MEX"], "region_sdg": ["R1", "R2"], "total": [0.97, 0.55], "urban": [0.975, 0.62],
         "rural": [0.95, 0.25], "urban_share": [0.93, 0.81], "has_split": [True, True], "year": [2022, 2022]}
    )  # fmt: skip
    monkeypatch.setattr(ur, "read_jmp_urban_rural", lambda *a: jmp)
    out = tmp_path / "out"
    cfg = {
        "aggregate_cells": 2, "candidate_plants": 3, "size_measures": ["combined_25"], "radius_exponent": 0.3,
        "max_buffer": 20_000, "rank_bins": 20, "threshold_edges_km": {"start": 0.001, "stop": 1000.0, "count": 241},
        "smod_classes": [30, 23, 22, 21, 13, 12, 11, 10], "smod_strip_rows": 7, "max_workers": 2, "year": 2022,
        "district_references": {"mx_iter_2020": {"iso2": "MX", "source": "s", "file": "f"}},
        "fringe_edges_km": list(FRINGE_EDGES), "jmp_series": {}, "reference_max_year_gap": 5,
        "paths": {"output_dir": str(out), "pop_tif_dir": str(tmp_path), "validation_dir": str(tmp_path), "jmp": "-"},
    }  # fmt: skip
    ur.compute_histograms(cfg)
    z = np.load(out / ur.HISTOGRAMS)
    assert sorted(z["iso2"]) == ["MX", "NL"] and z["h_density"].shape == (2, 1, 20, 242)
    assert z["density_by_rank"].shape == (2, 2, 20) and list(z["rankings"]) == ["density", "smod"]
    cells = np.load(out / ur.PLANT_CELLS)
    assert set(np.unique(cells["uid_combined_25"])) <= {0, 1}
    loc = pd.read_csv(out / "ur_localities.csv.gz")
    assert len(loc) == 3 and set(loc["iso2"]) == {"MX"}
    countries = pd.read_csv(out / "ur_countries.csv").set_index("iso2")
    assert countries.loc["NL", "iso3"] == "NLD" and countries.loc["NL", "settled_km2_per_1000"] > 0
    import zipfile

    with zipfile.ZipFile(out / "urban_rural_results.zip") as archive:
        assert set(archive.namelist()) == set(ur.RESULT_FILES)
    # fit reads it back
    rule = {"intercept": 1.077, "slope": 0.212, "spread_slope": 0.220, "max_km": 8.0}
    monkeypatch.setattr(
        ur, "load_config", lambda script_name: {"radius_calibration": {"combined_25_spread": {"by_connection": rule}}}
    )
    fit_cfg = {
        "fit_size_measure": "combined_25", "released_size_measure": "combined_25_spread", "fit_rankings": ["density", "smod"],
        "fit_methods": list(ur.METHODS), "fit_grid_km": {"start": 0.01, "stop": 200.0, "count": 300},
        "country_method": "country_trim", "country_ranking": "density",
        "fringe_grid_km": {"start": 0.1, "stop": 50.0, "count": 200}, "fringe_cap_km": 50.0,
        "size_scale_limits": {"min": 0.1, "max": 10}, "cap_km": 8.0, "jmp_series": {}, "year": 2022,
        "reference_max_year_gap": 5, "check_references": ["sdg631"], "urban_locality_min_people": 2500,
        "plant_bootstrap_samples": 5, "plant_bootstrap_seed": 0, "paths": {"jmp": "-", "output_dir": str(tmp_path / "fit")},
    }  # fmt: skip
    results = ur.unpack(str(out / "urban_rural_results.zip"), str(tmp_path / "unpacked"))
    monkeypatch.setattr(ur, "fit_methods", lambda t, meta, methods, cap, fringe_cap, fringe_grid=None, fallback=None, reach_table=None: _fits_in_sample(t, meta, methods))
    tables = ur.run_fit(fit_cfg, results)
    assert {"ur_fit_plants.csv", "ur_fit_districts.csv", "ur_released.csv"} <= set(tables)
    assert set(tables["ur_fit_districts.csv"]["localities"]) == {"urban localities", "rural localities", "all"}


def _fits_in_sample(t, meta, methods):
    """Two countries cannot be fitted by leaving regions out: each method at the country's own needed values."""
    out = {}
    for method in methods:
        if method in ur.COUNTRY_METHODS:
            r_u = r_r = ur.country_reach(t, np.full(len(t), 3.0), 40.0)[0]
        else:
            (need_u, _), (need_r, _) = ur.METHOD_PARTS[method]
            r_u, r_r = t[f"needed_{need_u}"].to_numpy(), t[f"needed_{need_r}"].to_numpy()
        g = t["needed_fringe"].to_numpy() if method in ur.FRINGE_METHODS else np.full(len(t), np.inf)
        su, sr, st = ur.served_shares(t, meta, r_u, r_r, g)
        out[method] = {
            "coef_urban": (0.0, 0.0, 0.0), "coef_rural": (0.0, 0.0, 0.0), "coef_fringe": (0.0, 0.0, 0.0),
            "r10k_urban_left_out": r_u, "r10k_rural_left_out": r_r, "fringe_km_left_out": g, "r10k_urban": r_u,
            "r10k_rural": r_r, "fringe_km": g, "served_urban": su, "served_rural": sr, "served_total": st,
        }  # fmt: skip
    return out


def test_the_settlement_model_raster_is_picked_from_the_zip(tmp_path):
    url = "https://h/x/V2-0/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0.zip"
    names = [
        "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0.tif",
        "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0/GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_UC_V2_0.tif",
        "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0/settlements.gpkg",
        "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0/GHSL_Data_Package_2023.pdf",
    ]
    assert ur.smod_member(names, url) == names[0]
    assert ur.smod_member(["a/only.tif", "a/readme.pdf"], url) == "a/only.tif"
    with pytest.raises(ValueError, match="no single GeoTIFF"):
        ur.smod_member(["a.tif", "b.tif"], url)
    _smod(tmp_path / "ok.tif", 5.0, 51.5, 6.0, 52.0, lambda x, y: np.full(x.shape, 30))
    ur.check_smod(str(tmp_path / "ok.tif"))
    _population(tmp_path / "geo.tif", np.ones((4, 4)))
    with pytest.raises(ValueError, match="1 km projected"):
        ur.check_smod(str(tmp_path / "geo.tif"))


@pytest.mark.real_atomic_output  # a failed download must not be kept: needs the real atomic_output
def test_fetch_keeps_the_zip_and_extracts_the_named_raster(tmp_path, monkeypatch):
    import zipfile

    _smod(tmp_path / "src.tif", 5.0, 51.5, 6.0, 52.0, lambda x, y: np.full(x.shape, 21))
    stem = "GHS_SMOD_E2020_GLOBE_R2023A_54009_1000_V2_0"
    payload = tmp_path / "payload.zip"
    with zipfile.ZipFile(payload, "w") as archive:
        archive.write(tmp_path / "src.tif", f"{stem}/{stem}.tif")
        archive.writestr(f"{stem}/other_V2_0.tif", b"not a raster")
        archive.writestr(f"{stem}/boundaries.gpkg", b"x")

    class Response:
        headers = {"Content-Type": "application/zip"}

        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            for i in range(0, len(self.body), chunk_size):
                yield self.body[i : i + chunk_size]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    calls = []

    class Session:
        def get(self, url, timeout, stream=False):
            calls.append(url)
            return Response(payload.read_bytes())

    monkeypatch.setattr(ur, "requests_session_with_retries", lambda: Session())
    url = f"https://h/x/V2-0/{stem}.zip"  # the folder also holds the _UC_ and _DUC_ zips
    cfg = {"smod_url": url, "request_timeout_seconds": 5, "paths": {"smod_dir": str(tmp_path / "smod")}}
    ur.fetch_smod(cfg)
    assert calls == [url]
    assert (tmp_path / "smod" / f"{stem}.zip").exists()
    with rasterio.open(tmp_path / "smod" / "ghs_smod.tif") as src:
        assert src.read(1).max() == 21
    ur.fetch_smod(cfg)  # the kept zip is not downloaded again
    assert calls == [url]
    # a download that is not a zip (an error page) is reported and not kept
    (tmp_path / "smod" / f"{stem}.zip").unlink()
    payload.write_bytes(b"<html>Access denied</html>")
    with pytest.raises(ValueError, match="not a zip"):
        ur.fetch_smod(cfg)
    assert not (tmp_path / "smod" / f"{stem}.zip").exists()
