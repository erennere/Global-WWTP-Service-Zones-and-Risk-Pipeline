"""wwtp.calibration.urban_rural: GHS-SMOD sampling, ranks, thresholds, histograms and the urban/rural fit."""

import numpy as np
import pandas as pd
import pytest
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
    col, row = ~transform @ (np.asarray(x), np.asarray(y))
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


def test_urban_split_cuts_inside_a_bin_and_keeps_every_person():
    hist = np.arange(1.0, 41.0).reshape(10, 4)
    urban, rural = ur.split_urban(hist, 0.25)
    assert urban == pytest.approx(hist[:2].sum(axis=0) + 0.5 * hist[2])
    assert (urban + rural) == pytest.approx(hist.sum(axis=0))
    assert ur.split_urban(hist, 1.0)[1] == pytest.approx(np.zeros(4))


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
    }  # fmt: skip
    return plants, settings


def test_histograms_reproduce_the_stand_in_by_rank(tmp_path):
    plants, settings = _country(tmp_path)
    localities = pd.DataFrame(
        {"lon": [5.2, 5.5], "lat": [51.75, 51.6], "people": [3000.0, 200.0], "dwellings": [800.0, 50.0],
         "drainage": [700.0, 10.0], "district": ["001", "002"]}
    )  # fmt: skip
    summary, hist, kept, points = ur.country_histograms(
        "XX", str(tmp_path / "pop.tif"), plants, settings, np.array([7]), localities
    )
    lon, lat, people = cr.aggregate_cells(str(tmp_path / "pop.tif"), 2)
    assert summary["total_people"] == pytest.approx(people.sum())
    for name in ("density", "smod", "smod_class"):
        assert hist[name][0].sum() == pytest.approx(people.sum(), rel=1e-5)
    # density falls along the density ranking
    by_rank = hist["density_by_rank"][0]
    assert np.all(np.diff(by_rank[by_rank > 0]) <= 1e-3)
    # served people of the urban part at r10k (densest 40 % of the people), straight from the cells
    size = plants["size_combined_25"].to_numpy()
    tree = cKDTree(cr.sphere_xyz(plants["lon"], plants["lat"]))
    winner, dist = cr.weighted_nearest(tree, cr.sphere_xyz(lon, lat), size, 3)
    area = cr.block_area_km2(str(tmp_path / "pop.tif"), 2, lat)
    q = ur.rank_share(people, np.argsort(-(people / area), kind="stable"))
    urban_hist, rural_hist = ur.split_urban(hist["density"][0], 0.4)
    for r10k in (EDGES[100], EDGES[140]):  # bin edges: the histogram is exact there
        served = dist <= np.minimum(r10k * (size / 1e4) ** 0.3 * 1000.0, 20_000.0)[winner]
        # whole rank bins only (0.4 = 8 of 20 bins): exact
        assert ur.served_at(EDGES, urban_hist, r10k) == pytest.approx(people[served & (q < 0.4)].sum(), rel=1e-4)
        assert ur.served_at(EDGES, rural_hist, r10k) == pytest.approx(people[served & (q >= 0.4)].sum(), rel=1e-4)
    # the kept cells are those plant 7 wins, with its thresholds
    mine = (plants["SITE_UID"].to_numpy()[winner] == 7) & (dist <= 20_000.0)
    assert kept["people"].sum() == pytest.approx(people[mine].sum(), rel=1e-5)
    assert set(kept["uid_combined_25"]) == {7}
    assert list(points.columns[-4:]) == ["q_density", "q_smod", "smod", "t_combined_25"]
    assert np.all(np.isfinite(points["t_combined_25"]))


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


def _synthetic_world(n_countries=24, seed=6):
    """Countries whose plants sit at the town edge: people by rank and threshold, JMP shares, sizes."""
    rng = np.random.default_rng(seed)
    n_q = 20
    hists, rows, jmp = {}, [], []
    regions = ["R1", "R2", "R3", "R4"]
    for i in range(n_countries):
        iso2, iso3 = f"{chr(65 + i // 26)}{chr(65 + i % 26)}", f"X{i:02d}"
        urban_share = rng.uniform(0.3, 0.8)
        c_urban = rng.uniform(0.02, 0.95)
        c_rural = c_urban * rng.uniform(0.02, 0.6)
        people_q = rng.uniform(5e4, 2e5, n_q)
        # urban cells (low q) have small thresholds, rural ones larger
        h = np.zeros((n_q, len(EDGES) + 1))
        for b in range(n_q):
            centre = 0.5 + 6.0 * b / n_q
            t = rng.lognormal(np.log(centre), 0.8, 400)
            h[b] = ur.histogram(np.zeros(400, dtype=np.int64), 1, t, np.full(400, people_q[b] / 400), EDGES)[0]
        hists[iso2] = {"density": h, "smod": h, "smod_class": h[:8]}
        people = people_q.sum()
        total = urban_share * c_urban + (1 - urban_share) * c_rural
        rows.append(
            {
                "iso2": iso2,
                "iso3": iso3,
                "settled_km2_per_1000": rng.uniform(1, 20),
                "sum_size_combined_25": total * people,
            }
        )
        jmp.append(
            {"iso3": iso3, "region_sdg": regions[i % 4], "total": total, "urban": c_urban, "rural": c_rural,
             "urban_share": urban_share, "has_split": i % 6 != 0, "year": 2022}
        )  # fmt: skip
    meta = {"edges": EDGES, "rank_bins": n_q, "smod_classes": [30], "radius_exponent": 0.3}
    return hists, meta, pd.DataFrame(rows), pd.DataFrame(jmp)


def test_two_reaches_match_urban_and_rural_where_one_reach_cannot():
    hists, meta, countries, jmp = _synthetic_world()
    grid = np.geomspace(0.01, 200, 500)
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", {"min": 0.1, "max": 10}, grid)
    assert len(t) == len(jmp)
    # in sample, each country at its own needed radii
    split = t["has_split"].to_numpy()
    su, sr, st = ur.served_shares(t, meta["edges"], t["needed_total"], t["needed_total"])
    assert st == pytest.approx(t["C_total"].to_numpy(), abs=0.005)
    su2, sr2, _ = ur.served_shares(t, meta["edges"], t["needed_urban"], t["needed_rural"])
    assert su2[split] == pytest.approx(t["C_urban"].to_numpy()[split], abs=0.005)
    assert sr2[split] == pytest.approx(t["C_rural"].to_numpy()[split], abs=0.005)
    # with one reach the rural share is off where the urban and rural shares differ a lot
    assert np.mean(np.abs(sr[split] - t["C_rural"].to_numpy()[split])) > 0.03
    fits = ur.fit_methods(t, meta["edges"], ["total", "urban", "joint", "two_reach"], cap=40.0)
    rows = {r["method"]: r for r in ur.error_rows(t, fits, "density", [])}
    assert rows["two_reach"]["rural_mean_abs_pp"] < rows["total"]["rural_mean_abs_pp"]
    assert rows["two_reach"]["urban_mean_abs_pp"] <= rows["total"]["urban_mean_abs_pp"] + 1.0
    # without JMP's split every method is the total one
    no_split = ~split
    assert fits["two_reach"]["r10k_urban"][no_split] == pytest.approx(fits["urban"]["r10k_urban"][no_split])


def test_fit_runs_end_to_end_on_histogram_outputs(tmp_path, monkeypatch):
    hists, meta, countries, jmp = _synthetic_world(n_countries=12)
    order = list(hists)
    np.savez_compressed(
        tmp_path / ur.HISTOGRAMS,
        iso2=np.array(order), size_measures=np.array(["combined_25"]), threshold_edges_km=EDGES,
        rank_bins=np.array(20), smod_classes=np.array([30]), radius_exponent=np.array(0.3),
        **{f"h_{n}": np.stack([hists[i][n] for i in order])[:, None] for n in ("density", "smod", "smod_class")},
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
        "fit_rankings": ["density"], "fit_methods": ["total", "two_reach"],
        "fit_grid_km": {"start": 0.01, "stop": 200.0, "count": 300}, "size_scale_limits": {"min": 0.1, "max": 10},
        "cap_km": 8.0, "jmp_series": {}, "year": 2022, "reference_max_year_gap": 5, "check_references": ["sdg631"],
        "urban_locality_min_people": 2500, "plant_bootstrap_samples": 10, "plant_bootstrap_seed": 0,
        "paths": {"jmp": "unused", "output_dir": str(tmp_path / "out")},
    }  # fmt: skip
    tables = ur.run_fit(cfg, str(tmp_path))
    summary = tables["ur_fit_summary.csv"]
    assert set(summary["method"]) == {"total", "two_reach"}
    assert summary["sdg631_n"].iloc[0] == len(jmp)
    released = tables["ur_released.csv"]
    assert released["r10k"].max() <= 8.0 and released["served_total"].between(0, 1).all()
    assert (tmp_path / "out" / "ur_fit_countries.csv").exists()


def test_plants_and_localities_follow_each_methods_reach(tmp_path):
    hists, meta, countries, jmp = _synthetic_world(n_countries=8)
    grid = np.geomspace(0.01, 200, 300)
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", {"min": 0.1, "max": 10}, grid)
    fits = ur.fit_methods(t, meta["edges"], ["total", "two_reach"], cap=40.0)
    iso2 = t.loc[t["has_split"], "iso2"].iloc[0]
    i = int(np.flatnonzero(t["iso2"].to_numpy() == iso2)[0])
    rng = np.random.default_rng(8)
    n = 4000
    cells = {
        "people": rng.uniform(1, 100, n),
        "q_density": rng.uniform(0, 1, n),
        "t_combined_25": rng.lognormal(1.0, 1.0, n),
        "uid_combined_25": rng.integers(0, 40, n),
    }
    plants = pd.DataFrame({"SITE_UID": np.arange(40), "iso2": iso2})
    matches = pd.DataFrame({"reference": "ref_a", "unit": [str(u // 2) for u in range(40)], "SITE_UID": np.arange(40)})
    units = pd.DataFrame(
        {"reference": "ref_a", "iso2": iso2, "unit": [str(u) for u in range(20)], "ref": rng.uniform(1e3, 1e6, 20)}
    )
    rows, summary = ur.plant_rows(cells, units, matches, plants, t, fits, "density", "combined_25", 20, 0)
    # the people a plant serves: its cells within the reach of their class
    f = fits["two_reach"]
    urban = cells["q_density"] < t.loc[i, "urban_share"]
    reach = np.where(urban, f["r10k_urban"][i], f["r10k_rural"][i]) * t.loc[i, "factor"]
    served = cells["t_combined_25"] <= reach
    per_plant = np.bincount(cells["uid_combined_25"][served], weights=cells["people"][served], minlength=40)
    per_unit = per_plant.reshape(20, 2).sum(axis=1)  # unit u = plants 2u and 2u + 1
    from wwtp.calibration.service_radius import class_balanced_error

    expected = 10 ** class_balanced_error(per_unit, units["ref"].to_numpy())
    got = rows.set_index("method").loc["two_reach"]
    assert got["n_units"] == 20 and got["class_balanced_error_x"] == pytest.approx(expected)
    assert set(summary["method"]) == {"total", "two_reach"} and summary["worse_than_total_share"].iloc[0] == 0.0
    loc = pd.DataFrame(
        {"reference": "mx", "iso2": iso2, "people": [5000.0, 100.0, 300.0], "dwellings": [1000.0, 30.0, 80.0],
         "drainage": [900.0, 3.0, 40.0], "q_density": [0.05, 0.9, 0.95], "t_combined_25": [0.5, 0.5, 500.0]}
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
    out = tmp_path / "out"
    cfg = {
        "aggregate_cells": 2, "candidate_plants": 3, "size_measures": ["combined_25"], "radius_exponent": 0.3,
        "max_buffer": 20_000, "rank_bins": 20, "threshold_edges_km": {"start": 0.001, "stop": 1000.0, "count": 241},
        "smod_classes": [30, 23, 22, 21, 13, 12, 11, 10], "smod_strip_rows": 7, "max_workers": 2, "year": 2022,
        "district_references": {"mx_iter_2020": {"iso2": "MX", "source": "s", "file": "f"}},
        "paths": {"output_dir": str(out), "pop_tif_dir": str(tmp_path), "validation_dir": str(tmp_path)},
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
    jmp = pd.DataFrame(
        {"iso3": ["NLD", "MEX"], "region_sdg": ["R1", "R2"], "total": [0.97, 0.55], "urban": [0.975, 0.62],
         "rural": [0.95, 0.25], "urban_share": [0.93, 0.81], "has_split": [True, True], "year": [2022, 2022]}
    )  # fmt: skip
    monkeypatch.setattr(ur, "read_jmp_urban_rural", lambda *a: jmp)
    rule = {"intercept": 1.077, "slope": 0.212, "spread_slope": 0.220, "max_km": 8.0}
    monkeypatch.setattr(
        ur, "load_config", lambda script_name: {"radius_calibration": {"combined_25_spread": {"by_connection": rule}}}
    )
    fit_cfg = {
        "fit_size_measure": "combined_25", "released_size_measure": "combined_25_spread", "fit_rankings": ["density", "smod"],
        "fit_methods": ["total", "urban", "joint", "two_reach"], "fit_grid_km": {"start": 0.01, "stop": 200.0, "count": 300},
        "size_scale_limits": {"min": 0.1, "max": 10}, "cap_km": 8.0, "jmp_series": {}, "year": 2022,
        "reference_max_year_gap": 5, "check_references": ["sdg631"], "urban_locality_min_people": 2500,
        "plant_bootstrap_samples": 5, "plant_bootstrap_seed": 0, "paths": {"jmp": "-", "output_dir": str(tmp_path / "fit")},
    }  # fmt: skip
    results = ur.unpack(str(out / "urban_rural_results.zip"), str(tmp_path / "unpacked"))
    monkeypatch.setattr(ur, "fit_methods", lambda t, edges, methods, cap: _fits_in_sample(t, methods))
    tables = ur.run_fit(fit_cfg, results)
    assert {"ur_fit_plants.csv", "ur_fit_districts.csv", "ur_released.csv"} <= set(tables)
    assert set(tables["ur_fit_districts.csv"]["localities"]) == {"urban localities", "rural localities", "all"}


def _fits_in_sample(t, methods):
    """Two countries cannot be fitted by leaving regions out: each method at the country's own needed radii."""
    out = {}
    for method in methods:
        (need_u, _), (need_r, _) = ur.METHOD_PARTS[method]
        r_u, r_r = t[f"needed_{need_u}"].to_numpy(), t[f"needed_{need_r}"].to_numpy()
        su, sr, st = ur.served_shares(t, ur.threshold_edges({"start": 0.001, "stop": 1000.0, "count": 241}), r_u, r_r)
        out[method] = {
            "coef_urban": (0.0, 0.0, 0.0), "coef_rural": (0.0, 0.0, 0.0), "r10k_urban_left_out": r_u,
            "r10k_rural_left_out": r_r, "r10k_urban": r_u, "r10k_rural": r_r, "served_urban": su,
            "served_rural": sr, "served_total": st,
        }  # fmt: skip
    return out


def test_the_one_zip_of_the_folder_listing():
    html = '<a href="?C=N;O=D">Name</a><a href="../">Parent</a><a href="GHS_SMOD_E2020_X.zip">GHS_SMOD_E2020_X.zip</a>'
    assert ur.smod_zip_url("https://h/x/V2-0/", html) == "https://h/x/V2-0/GHS_SMOD_E2020_X.zip"
    with pytest.raises(ValueError, match="expected one .zip"):
        ur.smod_zip_url("https://h/x/", html + '<a href="other.zip">o</a>')
