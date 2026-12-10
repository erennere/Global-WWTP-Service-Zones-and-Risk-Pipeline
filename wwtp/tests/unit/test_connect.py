"""The connection of a service area's pieces to its plant along the terrain (service_areas.connect)."""

import numpy as np
import pytest
import rasterio
import shapely
import shapely.ops
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from wwtp import service_areas as sa
from wwtp.service_areas import connect
from wwtp.tests.unit.test_regressions import RADIUS_KW
from wwtp.tests.unit.test_rural_cut import _two_plants

UTM = "EPSG:32632"
TO_UTM = Transformer.from_crs(4326, 32632, always_xy=True)


def _parts(geom):
    return [p for p in shapely.get_parts(geom) if p.area > 1]


def test_pieces_are_joined_to_the_plant_by_a_narrow_strip():
    plant_piece = Point(0, 0).buffer(1_000)
    town = Point(10_000, 0).buffer(1_000)
    land = box(-2_000, -3_000, 12_000, 3_000)
    out, left = connect.connect_pieces(unary_union([plant_piece, town]), land, Point(0, 0), UTM, 10.0, step_m=100)
    assert left == 0 and len(_parts(out)) == 1
    added = out.area - plant_piece.area - town.area
    assert added == pytest.approx(10.0 * 8_000, rel=0.35)  # a 10 m strip over the 8 km gap
    assert out.intersects(LineString([(5_000, -1_000), (5_000, 1_000)]))


def test_a_single_piece_stays_as_it_is():
    piece = Point(0, 0).buffer(1_000)
    out, left = connect.connect_pieces(piece, piece.buffer(500), Point(0, 0), UTM, 10.0)
    assert out is piece and left == 0


def test_a_piece_the_plant_s_land_cannot_reach_is_not_served():
    """The land is two islands: the town on the other one has no route."""
    plant_piece = Point(0, 0).buffer(1_000)
    town = Point(10_000, 0).buffer(1_000)
    land = unary_union([box(-2_000, -2_000, 2_000, 2_000), box(8_000, -2_000, 12_000, 2_000)])
    out, left = connect.connect_pieces(unary_union([plant_piece, town]), land, Point(0, 0), UTM, 10.0, step_m=100)
    assert left == 1
    assert out.equals_exact(plant_piece, 1e-6) or out.symmetric_difference(plant_piece).area < 1


def test_slivers_are_left_out():
    plant_piece = Point(0, 0).buffer(1_000)
    town = Point(6_000, 0).buffer(1_000)
    sliver = box(3_000, 2_000, 3_030, 2_030)  # 900 m2, smaller than a 100 m cell
    out, left = connect.connect_pieces(
        unary_union([plant_piece, town, sliver]), box(-2_000, -3_000, 8_000, 3_000), Point(0, 0), UTM, 10.0,
        step_m=100,
    )
    assert left == 1 and len(_parts(out)) == 1 and not out.intersects(sliver.centroid)


def test_the_route_stays_inside_the_plant_s_land():
    """A U-shaped land: the straight line would leave it, the route goes round."""
    land = unary_union([box(-1_500, -1_500, 1_500, 9_000), box(-1_500, 7_000, 11_500, 9_000),
                        box(8_500, -1_500, 11_500, 9_000)])  # fmt: skip
    plant_piece = Point(0, 0).buffer(1_000)
    town = Point(10_000, 0).buffer(1_000)
    out, left = connect.connect_pieces(unary_union([plant_piece, town]), land, Point(0, 0), UTM, 10.0, step_m=100)
    assert left == 0 and len(_parts(out)) == 1
    assert out.difference(land).area < 10.0 * 100  # nothing outside the land but a strip's end within a cell
    assert out.intersects(Point(5_000, 8_000).buffer(1_000))  # over the top of the U


def _ridge_dem(tmp_path):
    """A 300 m ridge at 9.2°E from the equator to 0.4°N; flat elsewhere (0.5° x 0.5° at 3 arc-seconds)."""
    res = 1 / 1200
    n = int(0.5 / res)
    lon = 9 + (np.arange(n) + 0.5) * res
    lat = 0.5 - (np.arange(n) + 0.5) * res
    lon, lat = np.meshgrid(lon, lat)
    z = np.zeros((n, n), dtype="int16")
    z[(np.abs(lon - 9.2) < 0.01) & (lat < 0.4)] = 300
    path = tmp_path / "xx_dem_3s.tif"
    profile = dict(driver="GTiff", height=n, width=n, count=1, dtype="int16", crs="EPSG:4326",
                   transform=from_origin(9, 0.5, res, res), nodata=-32768)  # fmt: skip
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(z, 1)
    return str(path)


def _utm(lon, lat):
    return Point(*TO_UTM.transform(lon, lat))


def test_routes_follow_the_terrain_round_a_ridge_when_the_climb_costs_more(tmp_path):
    dem = connect.elevation_files(str(tmp_path)) or [_ridge_dem(tmp_path)]
    assert connect.elevation_files(str(tmp_path)) == dem
    site = _utm(9.1, 0.35)
    plant_piece = site.buffer(1_500)
    town = _utm(9.3, 0.35).buffer(1_500)  # behind the ridge; its north end is 5.5 km away
    land = box(*TO_UTM.transform(9.01, 0.01), *TO_UTM.transform(9.49, 0.49))
    area = unary_union([plant_piece, town])
    ridge = box(*TO_UTM.transform(9.19, 0.0), *TO_UTM.transform(9.21, 0.5))
    flat, _ = connect.connect_pieces(area, land, site, UTM, 10.0, step_m=100)
    terrain, _ = connect.connect_pieces(area, land, site, UTM, 10.0, step_m=100, dem_files=dem, uphill_m_per_m=100)
    north = TO_UTM.transform(9.2, 0.4)[1]
    # without the terrain the strip crosses the ridge straight; with it (300 m x 100 > the detour) round its end
    assert flat.intersection(ridge).centroid.y < north
    assert terrain.intersection(ridge).centroid.y > north
    assert len(_parts(terrain)) == 1
    # cheap climbs: straight over the ridge again
    cheap, _ = connect.connect_pieces(area, land, site, UTM, 10.0, step_m=100, dem_files=dem, uphill_m_per_m=1)
    assert cheap.intersection(ridge).centroid.y < north


def test_the_elevation_is_read_on_the_routing_grid(tmp_path):
    dem = [_ridge_dem(tmp_path)]
    transform = from_origin(*TO_UTM.transform(9.15, 0.3), 100, 100)
    z = connect.read_elevation(dem, UTM, transform, (20, 200))  # 20 km east from 9.15°E
    assert np.nanmax(z) == pytest.approx(300, abs=30) and np.nanmin(z) == pytest.approx(0, abs=1)
    outside = connect.read_elevation(dem, UTM, from_origin(*TO_UTM.transform(10.0, 0.3), 100, 100), (5, 5))
    assert np.isnan(outside).all()


def test_the_solver_joins_the_pieces_the_rural_cut_leaves():
    """Plant 1 keeps two towns west of it and its disc: three pieces, joined into one."""
    kw = {**RADIUS_KW, "radius_at_10k_people_km": 15.0}
    towns = unary_union([box(-9_000, -2_000, -5_000, 2_000), box(-4_000, 5_000, -2_000, 7_000)])
    cut, _ = sa.weighted_voronoi(
        _two_plants(), "WASTE_ID", None, n_points=100, buffering=True, buffer_fn_kwargs=kw, rural_cut=(towns, 1_000.0)
    )
    joined, _ = sa.weighted_voronoi(
        _two_plants(), "WASTE_ID", None, n_points=100, buffering=True,
        buffer_fn_kwargs={**kw, "connection_width_m": 10.0}, rural_cut=(towns, 1_000.0),
    )  # fmt: skip
    one_cut = cut.to_crs(32632).set_index("WASTE_ID").geometry[1]
    one = joined.to_crs(32632).set_index("WASTE_ID").geometry[1]
    assert len(_parts(one_cut)) == 3 and len(_parts(one)) == 1
    assert one.area - one_cut.area < 10.0 * 12_000  # the strips only (about 9 km of them)
    # the strips stay inside plant 1's circle and share
    circle = Point(0, 0).buffer(15_000)
    assert one.difference(circle.buffer(150)).area < 1
    assert joined.to_crs(32632).set_index("WASTE_ID").geometry[2].intersection(one).area < 1


def test_the_single_plant_branch_joins_its_pieces_too():
    kw = {**RADIUS_KW, "radius_at_10k_people_km": 15.0, "connection_width_m": 10.0}
    one = _two_plants().iloc[[0]].copy()
    regions, _ = sa.weighted_voronoi(
        one, "WASTE_ID", None, n_points=100, buffering=True, buffer_fn_kwargs=kw,
        rural_cut=(box(-9_000, -2_000, -5_000, 2_000), 1_000.0),
    )  # fmt: skip
    assert len(_parts(regions.to_crs(32632).geometry.iloc[0])) == 1


def test_the_connection_needs_the_dem_folder_and_is_written_only_where_set():
    from wwtp import settings, starter

    cfg = starter.load_config(script_name="create_voronoi")
    row = cfg["radius_calibration"]["combined_25_ur"]
    assert row["connection_width_m"] == 10 and row["connection_uphill_m_per_m"] == 100
    plain = settings.RadiusCalibration(radius_exponent=0.3, radius_at_10k_people_km=3.75)
    assert "connection_width_m" not in plain.model_dump()
    bad = dict(cfg)
    bad["paths"] = {**cfg["paths"], "elevation_dir": None}
    bad["size_measure"], bad["dynamic_buffering"] = "combined_25_ur", True
    with pytest.raises(Exception, match="elevation_dir"):
        settings.validate("create_voronoi", bad)


def test_the_dem_download_takes_only_the_named_layers(monkeypatch, tmp_path):
    from wwtp.data_merge import discharge

    seen = []

    class Session:
        def get(self, url, **_):
            seen.append(url)
            raise RuntimeError("stop")

    monkeypatch.setattr(discharge, "requests_session_with_retries", lambda: Session())
    cfg = {"paths": {"hydrosheds_dir": str(tmp_path)}, "continents_3s": ["af", "eu"], "request_timeout_seconds": 1,
           "url_3s": "https://x/hydrosheds-v1-{layer}/{region}_{layer}_3s.zip", "url_15s": "https://x/{region}_{layer}"}  # fmt: skip
    with pytest.raises(RuntimeError):
        discharge.download(cfg, ["dem"])
    assert seen == ["https://x/hydrosheds-v1-dem/af_dem_3s.zip"]


def _blocks(cells, size=1_000):
    return unary_union([box(c * size, r * size, (c + 1) * size, (r + 1) * size) for r, c in cells])


def test_close_pieces_merge_and_the_blocks_become_a_smooth_shape_without_holes():
    # a staircase of 1 km blocks with a hole, and a second block 800 m away: one piece, no holes, no steps
    stairs = _blocks([(0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1)])
    near = box(3_800, 0, 4_800, 1_000)
    far = box(9_000, 0, 10_000, 1_000)
    area = unary_union([stairs, near, far])
    out = connect.tidy_area(area, None, Point(500, 500), merge_m=500, round_m=200)
    parts = _parts(out)
    assert len(parts) == 2  # the near block merged, the far one stays apart
    assert all(len(p.interiors) == 0 for p in parts)  # the hole is filled
    big = max(parts, key=lambda p: p.area)
    assert big.contains(Point(1_500, 1_500))  # the hole's land is served
    # no right-angled steps: the outline has no run of axis-parallel edges at 1 km block corners
    xy = np.asarray(big.exterior.coords)
    turns = np.degrees(np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1])))))
    assert (turns > 60).sum() <= 2
    assert big.area == pytest.approx(stairs.area + near.area + 1_000_000, rel=0.25)


def test_tidying_stays_in_the_plant_s_land_and_keeps_its_disc():
    land = box(-5_000, -5_000, 2_000, 5_000)
    disc = Point(0, 0).buffer(100)  # narrower than the rounding
    town = box(-4_000, -1_000, -2_000, 1_000)
    out = connect.tidy_area(unary_union([disc, town]), land, Point(0, 0), merge_m=500, round_m=200)
    assert out.difference(land).area < 1
    assert out.distance(Point(0, 0)) < 1


def test_the_border_with_a_neighbour_keeps_its_line_so_no_gap_opens():
    """Two plants share a stepped border (a traced 100 m staircase); tidied on both sides, no land between
    them falls out of both areas."""
    border = LineString([(2_000 + (i % 2) * 100, -3_000 + i * 150) for i in range(41)])
    whole = box(0, -3_000, 4_000, 3_000)
    left_land = min(shapely.ops.split(whole, border).geoms, key=lambda p: p.centroid.x)
    right_land = whole.difference(left_land)
    a = connect.tidy_area(left_land, left_land, left_land.representative_point())
    b = connect.tidy_area(right_land, right_land, right_land.representative_point())
    gap = whole.difference(unary_union([a, b]))
    assert gap.area < 1_000
    assert a.intersection(b).area < 1
