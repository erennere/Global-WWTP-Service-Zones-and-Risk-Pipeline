"""The rural cut of combined_25_ur: each country's own radius, the near-town land and the cut service areas."""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from wwtp import service_areas as sa
from wwtp.calibration import urban_rural as ur
from wwtp.service_areas import rural
from wwtp.tests.unit.test_regressions import RADIUS_KW, _plants
from wwtp.tests.unit.test_urban_rural import FRINGE_GRID, GRID, LIMITS
from wwtp.tests.unit.test_urban_rural import _synthetic_world as _synthetic_world_ur


# --------------------------------------------------------------------------- #
# Radius                                                                      #
# --------------------------------------------------------------------------- #
def test_a_country_s_own_radius_comes_before_the_rule():
    plants = _plants([0, 10_000, 20_000], 1, POP_SERVED=[10_000] * 3)
    plants["ISO_2"] = ["AA", "BB", "ZZ"]
    rule = {"intercept": 1.0, "slope": 0.2, "spread_slope": 0.0, "max_km": 40.0}
    kw = {**RADIUS_KW, "radius_by_connection": rule, "connected_share": {"AA": 0.9, "BB": 0.9}}
    by_rule = sa.calculate_buffer(plants, None, **kw)
    own = sa.calculate_buffer(plants, None, **{**kw, "radius_by_country": {"AA": 2.0}})
    assert own[0] == pytest.approx(2000)  # 10,000 people: the radius is r10k
    assert own[1:] == pytest.approx(by_rule[1:])  # BB by the rule, ZZ the fixed value
    assert sa.calculate_buffer(plants, None, **{**kw, "radius_by_country": {}}) == pytest.approx(by_rule)


# --------------------------------------------------------------------------- #
# The cut in the service areas                                                #
# --------------------------------------------------------------------------- #
def _two_plants():
    plants = _plants([0, 20_000], 1, POP_SERVED=[10_000, 10_000])
    plants["WASTE_ID"] = [1, 2]
    plants["weights"] = 1.0
    return plants


def test_a_cut_service_area_keeps_the_near_town_land_and_the_plant_s_disc_only():
    """Plant 1 has a town 5-9 km west of it, plant 2 none: inside their 15 km circles plant 1 keeps the town
    land and its 1 km disc, plant 2 only its disc."""
    kw = {**RADIUS_KW, "radius_at_10k_people_km": 15.0}
    town = box(-9_000, -2_000, -5_000, 2_000)
    regions, _ = sa.weighted_voronoi(
        _two_plants(), "WASTE_ID", None, n_points=100, buffering=True, buffer_fn_kwargs=kw, rural_cut=(town, 1_000.0)
    )
    regions = regions.to_crs(32632).set_index("WASTE_ID").geometry
    one, two = regions[1], regions[2]
    assert one.contains(Point(-7_000, 0)) and one.contains(Point(500, 0))
    assert not one.intersects(Point(3_000, 0)) and not one.intersects(Point(-12_000, 0))
    allowed = town.union(Point(0, 0).buffer(1_000))
    assert one.difference(allowed.buffer(150)).is_empty  # within a grid cell of the allowed land
    assert two.area == pytest.approx(math.pi * 1_000**2, rel=0.05) and two.contains(Point(20_400, 0))
    # without the cut the full circles
    full, _ = sa.weighted_voronoi(_two_plants(), "WASTE_ID", None, n_points=100, buffering=True, buffer_fn_kwargs=kw)
    assert full.to_crs(32632).set_index("WASTE_ID").geometry[1].contains(Point(3_000, 0))


def test_a_single_plant_is_cut_too():
    kw = {**RADIUS_KW, "radius_at_10k_people_km": 15.0}
    one = _two_plants().iloc[[0]].copy()
    regions, _ = sa.weighted_voronoi(
        one, "WASTE_ID", None, n_points=100, buffering=True, buffer_fn_kwargs=kw, rural_cut=(None, 2_000.0)
    )
    assert regions.to_crs(32632).geometry.iloc[0].area == pytest.approx(math.pi * 2_000**2, rel=0.01)


def _keep_file(tmp_path, rows):
    path = tmp_path / "near_town.gpkg"
    gpd.GeoDataFrame(rows, crs=4326).to_file(path, layer=rural.KEEP_LAYER, driver="GPKG")
    return str(path)


def test_the_near_town_land_is_read_only_when_it_fits_the_configured_widths(tmp_path):
    path = _keep_file(
        tmp_path,
        {"iso2": ["AA", "BB"], "fringe_km": [1.5, 0.6], "geometry": [box(9, 0, 9.1, 0.1), box(10, 0, 10.1, 0.1)]},
    )
    keep = rural.load_rural_keep(path, {"AA": 1.5, "BB": 0.6})
    assert set(keep) == {"AA", "BB"} and keep["AA"].crs.to_epsg() == 4326
    assert rural.load_rural_keep(path, {}) is None
    with pytest.raises(ValueError, match="masks"):
        rural.load_rural_keep(path, {"AA": 2.0, "BB": 0.6})  # made for another width: stale
    with pytest.raises(ValueError, match="CC: no near-town land"):
        rural.load_rural_keep(path, {"AA": 1.5, "CC": 1.0})
    with pytest.raises(FileNotFoundError, match="masks"):
        rural.load_rural_keep(str(tmp_path / "none.gpkg"), {"AA": 1.5})


def test_a_task_takes_its_country_s_land_within_reach_of_its_plants(tmp_path):
    near, far = box(9.00, 0.00, 9.02, 0.02), box(11.0, 0.0, 11.02, 0.02)
    path = _keep_file(tmp_path, {"iso2": ["AA", "AA"], "fringe_km": [1.0, 1.0], "geometry": [near, far]})
    keep = rural.load_rural_keep(path, {"AA": 1.0})
    sites = gpd.GeoDataFrame(geometry=[Point(9.01, 0.03)], crs=4326).to_crs(32632)
    land, width_m = rural.rural_cut_for(keep, "AA", {"AA": 1.0}, sites, 20_000.0)
    assert width_m == 1000.0
    expected = gpd.GeoSeries([near], crs=4326).to_crs(32632).iloc[0]
    assert land.symmetric_difference(expected).area < 1e-3 * expected.area  # the near block, not the far one
    assert rural.rural_cut_for(keep, "BB", {"AA": 1.0}, sites, 20_000.0) is None  # not a cut country
    assert rural.rural_cut_for(None, "AA", {"AA": 1.0}, sites, 20_000.0) is None
    lonely = gpd.GeoDataFrame(geometry=[Point(7.0, 0.0)], crs=4326).to_crs(32632)
    assert rural.rural_cut_for(keep, "AA", {"AA": 1.0}, lonely, 20_000.0) == (None, 1000.0)  # disc only


# --------------------------------------------------------------------------- #
# The near-town land (urban_rural masks)                                      #
# --------------------------------------------------------------------------- #
def test_the_banded_distance_is_the_distance_to_the_nearest_true_block():
    rng = np.random.default_rng(3)
    grid = rng.random((40, 30)) < 0.03
    lat_rows = np.linspace(0.2, -0.2, 40)
    d = ur.distance_to_true_km(grid, lat_rows, dy_km=1.0, dx_km_equator=1.2, max_km=4.0, band_rows=7)
    rows, cols = np.nonzero(grid)
    for r, c in [(0, 0), (20, 15), (39, 29), (10, 3)]:
        dx = 1.2 * math.cos(math.radians(lat_rows[r]))
        brute = np.min(np.hypot((rows - r) * 1.0, (cols - c) * dx))
        if brute <= 4.0:
            assert d[r, c] == pytest.approx(brute, rel=0.01)
        else:
            assert d[r, c] > 4.0


def _town_raster(path):
    """100 m cells (0.001 deg) at the equator, 1 km blocks of 10 x 10: a dense 3 x 3-block town in the middle,
    thin rural people everywhere else."""
    people = np.full((300, 300), 0.05, dtype="float32")
    people[130:160, 130:160] = 50.0
    with rasterio.open(
        path, "w", driver="GTiff", height=300, width=300, count=1, dtype="float32", crs="EPSG:4326",
        transform=from_origin(9.0, 0.15, 0.001, 0.001), nodata=-99999.0,
    ) as dst:  # fmt: skip
        dst.write(people, 1)
    return people


def test_the_near_town_land_is_the_town_and_the_blocks_within_the_width(tmp_path):
    raster = str(tmp_path / "pop.tif")
    people = _town_raster(raster)
    urban_share = people[130:160, 130:160].sum() / people.sum() + 1e-6  # the town's 9 blocks are urban
    settings = {"aggregate_cells": 10, "ranking": "density", "smod_classes": [30, 23], "smod_strip_rows": 64}
    land, status = ur.near_town_land("AA", raster, settings, urban_share, 2.5)
    assert status["status"] == "ok" and status["urban_people"] == pytest.approx(people[130:160, 130:160].sum(), rel=1e-5)
    # block centres: 0.005 deg + 0.01 deg steps; the town blocks are rows and columns 13-15
    km = 6_371.0088 * math.pi / 180.0 * 0.01
    union = land.union_all()
    for r in range(30):
        for c in range(30):
            centre = Point(9.0 + 0.005 + 0.01 * c, 0.15 - 0.005 - 0.01 * r)
            dr = max(0, 13 - r, r - 15)
            dc = max(0, 13 - c, c - 15)
            near = math.hypot(dr * km, dc * km * math.cos(math.radians(centre.y))) <= 2.5
            assert union.contains(centre) == near, (r, c)
    kept_rural = status["kept_people"] - status["urban_people"]
    assert 0 < kept_rural < people.sum() - status["urban_people"]


def test_masks_write_the_land_create_voronoi_reads(tmp_path, monkeypatch):
    raster = str(tmp_path / "pop.tif")
    _town_raster(raster)
    widths = {"AL": 2.5, "AD": 1.0}  # AD: no raster
    monkeypatch.setattr(
        ur, "load_config",
        lambda script_name: {"radius_calibration": {"combined_25_ur": {"rural_fringe_km": widths}}},
    )  # fmt: skip
    jmp = pd.DataFrame({"iso3": ["ALB", "AND"], "has_split": [True, True], "urban_share": [0.9, 0.5]})
    monkeypatch.setattr(ur, "read_jmp_urban_rural", lambda *a: jmp)
    monkeypatch.setattr(ur, "raster_for_year", lambda iso2, tif_dir, year: raster if iso2 == "AL" else None)
    cfg = {
        "mask_size_measure": "combined_25_ur", "jmp_series": {}, "year": 2022, "reference_max_year_gap": 5,
        "aggregate_cells": 10, "country_ranking": "density", "smod_classes": [30], "smod_strip_rows": 64,
        "max_workers": 1,
        "paths": {"jmp": "-", "pop_tif_dir": "-", "smod_dir": "-", "output_dir": str(tmp_path),
                  "near_town": str(tmp_path / "near_town.gpkg")},
    }  # fmt: skip
    out, status = ur.compute_masks(cfg)
    assert set(status["iso2"]) == {"AL", "AD"}
    assert status.set_index("iso2").loc["AD", "status"] == "no raster"
    keep = rural.load_rural_keep(cfg["paths"]["near_town"], {"AL": 2.5})
    assert len(keep["AL"]) >= 1
    with pytest.raises(ValueError, match="AD: no near-town land"):
        rural.load_rural_keep(cfg["paths"]["near_town"], widths)


# --------------------------------------------------------------------------- #
# The correction round: the pipeline ratio                                    #
# --------------------------------------------------------------------------- #
def test_the_pipeline_ratio_is_the_layer_s_share_over_the_stand_in_s():
    national = pd.DataFrame({
        "candidate": ["new", "new", "new", "old", "new"],
        "reference": ["jmp", "jmp", "jmp", "jmp", "oecd"],
        "iso2": ["AA", "BB", "CC", "AA", "AA"],
        "served_share": [0.45, 0.02, 0.30, 0.9, 0.45],
    })  # fmt: skip
    radius = pd.DataFrame({
        "iso2": ["AA", "BB", "CC", "DD"], "r10k_source": ["jmp_urban", "jmp_total", "rule", "jmp_urban"],
        "served_total": [0.50, 0.001, 0.4, 0.3],
    })  # fmt: skip
    ratio = ur.pipeline_ratio(national, "new", radius)
    assert ratio == {"AA": 0.9, "BB": 1.5}  # CC takes the rule, DD has no layer share; BB clipped


def test_scaled_targets_keep_the_national_scale_and_aim_higher_where_the_pipeline_loses_people():
    jmp = pd.DataFrame({
        "iso3": ["ALB", "AND"], "total": [0.5, 0.0], "urban": [0.8, np.nan], "rural": [0.2, np.nan],
        "urban_share": [0.6, np.nan], "has_split": [True, False],
    })  # fmt: skip
    scaled = ur.scale_targets(jmp, {"AL": "ALB", "AD": "AND"}, {"AL": 0.5, "AD": 0.8})
    assert scaled.loc[0, ["total", "urban", "rural"]].tolist() == pytest.approx([0.999, 0.999, 0.4])
    assert scaled.loc[0, "k_total"] == 0.5 and scaled.loc[1, "total"] == 0.0  # 0 stays 0
    assert np.isnan(scaled.loc[1, "urban"])
    assert ur.scale_targets(jmp, {"AL": "ALB"}, {}).loc[0, "total"] == 0.5


def test_the_country_method_aims_at_the_scaled_targets_with_jmp_s_own_scale():
    hists, meta, countries, jmp = _synthetic_world_ur()
    t = ur.country_table(hists, meta, "density", countries, jmp, "combined_25", LIMITS, GRID, FRINGE_GRID)
    iso2_to_3 = dict(zip(t["iso2"], t["iso3"]))
    ratio = {iso2: 0.8 for iso2 in t["iso2"]}
    scaled = ur.scale_targets(jmp, iso2_to_3, ratio)
    reach = ur.country_table(hists, meta, "density", countries, scaled, "combined_25", LIMITS, GRID, FRINGE_GRID)
    assert reach["k"].to_numpy() == pytest.approx(t["k"].to_numpy())  # the size scale stays JMP's own
    fallback = np.full(len(t), 3.0)
    fits = ur.fit_methods(
        t, meta, ["country"], cap=40.0, fringe_cap=50.0, fringe_grid=FRINGE_GRID, fallback=fallback, reach_table=reach
    )
    own = ur.country_reach(t, fallback, 40.0)[0]
    assert np.all(fits["country"]["r10k_urban"] >= own - 1e-9) and np.any(fits["country"]["r10k_urban"] > own)
    with pytest.raises(ValueError, match="rows"):
        ur.fit_methods(t, meta, ["country"], 40.0, 50.0, FRINGE_GRID, fallback, reach.iloc[::-1])


# --------------------------------------------------------------------------- #
# Urban and rural served shares of a real layer                               #
# --------------------------------------------------------------------------- #
def test_a_layer_s_urban_and_rural_served_shares_are_counted_on_the_raster(tmp_path):
    raster = str(tmp_path / "pop.tif")
    people = _town_raster(raster)
    urban_share = people[130:160, 130:160].sum() / people.sum() + 1e-6
    settings = {"aggregate_cells": 10, "ranking": "density", "smod_classes": [30], "smod_strip_rows": 64}
    # the town (lon 9.13-9.16, lat 0.02-(-0.01)) and a strip of rural land west of it
    town = box(9.13, -0.01, 9.16, 0.02)
    strip = box(9.10, -0.01, 9.13, 0.02)
    wkb = gpd.GeoSeries([town, strip], crs=4326).to_wkb().to_numpy()
    row = ur.layer_country_shares("AA", raster, settings, urban_share, wkb)
    assert row["status"] == "ok"
    assert row["served_urban_share"] == pytest.approx(1.0)
    assert row["served_rural_share"] == pytest.approx(people[130:160, 100:130].sum() / (people.sum() - people[130:160, 130:160].sum()))
    assert row["served_total_share"] == pytest.approx((people[130:160, 100:160].sum()) / people.sum())
    none = ur.layer_country_shares("AA", raster, settings, urban_share, np.array([], dtype=object))
    assert none["served_total_share"] == 0.0
    no_split = ur.layer_country_shares("AA", raster, settings, np.nan, wkb)
    assert np.isnan(no_split["served_rural_share"]) and no_split["served_total_share"] == pytest.approx(row["served_total_share"])
