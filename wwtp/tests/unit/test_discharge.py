"""Where each plant's wastewater reaches a river or the sea (wwtp.data_merge.discharge), on small made-up worlds.

The world: 0.05 x 0.05 degrees at 8°E, 50°N; 3 arc-second rasters of 60 x 60 cells, the 15 arc-second grid
12 x 12 cells. Main river M (reach 2) runs south in 3 arc-second column 42 (15 arc-second column 8); everything
west of it flows east, everything east of it west. Tributary T (reach 5) runs south in column 17, then east in
row 27 into M. M continues as reach 3 south of the world.
"""

import os

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point

from wwtp.data_merge import discharge as dis
from wwtp.starter import load_config

pytestmark = pytest.mark.unit

WEST, NORTH, N3 = 8.0, 50.0, 60
ACC_NODATA = 4294967295
CELL_KM2 = (dis.RES_3S * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(49.99))


def lon3(col):
    return WEST + (col + 0.5) * dis.RES_3S


def lat3(row):
    return NORTH - (row + 0.5) * dis.RES_3S


def lon15(col):
    return WEST + (col + 0.5) * dis.RES_15S


def lat15(row):
    return NORTH - (row + 0.5) * dis.RES_15S


def cells(km2):
    return int(round(km2 / CELL_KM2))


def base_world():
    """Flow directions, accumulation (cells), mask and the reaches of the world described above."""
    d = np.full((N3, N3), 1, np.uint8)  # east
    d[:, 43:] = 16  # west, into M
    d[:, 42] = 4  # M: south
    d[:27, 17] = 4  # T: south, then east in row 27
    acc = np.full((N3, N3), 5, np.uint32)
    acc[:, 42] = cells(4970)
    acc[:28, 17] = cells(30)
    acc[27, 17:42] = cells(30)
    msk = np.ones((N3, N3), np.uint8)
    d[N3 - 1, 42], msk[N3 - 1, 42] = 0, 2  # M reaches the sea at the bottom
    reaches = [  # HYRIV_ID, NEXT_DOWN, UPLAND_SKM, DIS_AV_CMS, line
        (9, 2, 4900.0, 49.0, LineString([(lon15(8), 50.02), (lon15(8), lat15(0))])),
        (2, 3, 5000.0, 50.0, LineString([(lon15(8), lat15(0)), (lon15(8), lat15(11))])),
        (3, 0, 5200.0, 52.0, LineString([(lon15(8), lat15(11)), (lon15(8), 49.93)])),
        (5, 2, 50.0, 0.5, LineString([(lon15(3), lat15(0)), (lon15(3), lat15(5)), (lon15(7), lat15(5))])),
    ]
    return d, acc, msk, reaches


def write_world(tmp_path, d, acc, msk, reaches, d15=None, msk15=None, **settings):
    """The rasters and the reaches as discharge reads them; the settings for them."""
    folder = tmp_path / "hydrosheds"
    folder.mkdir(exist_ok=True)
    cfg = load_config("discharge")
    cfg.update({"continents_3s": ["eu"], "max_path_km": 12.0, "larger_river_radius_km": 10.0,
                "max_land_move_m": 200.0, **settings})  # fmt: skip
    cfg["paths"] = {**cfg["paths"], "hydrosheds_dir": str(folder), "rivers": str(tmp_path / "rivers.gpkg"),
                    "report": str(tmp_path / "report.csv")}  # fmt: skip
    t3 = from_origin(WEST, NORTH, dis.RES_3S, dis.RES_3S)
    for layer, data, nodata in (("dir", d, 255), ("acc", acc, ACC_NODATA), ("msk", msk, 255)):
        _tif(dis.raster_path(cfg, "eu", layer, "3s"), data, t3, nodata)
    n15 = N3 // dis.FACTOR
    t15 = from_origin(WEST, NORTH, dis.RES_15S, dis.RES_15S)
    _tif(
        dis.raster_path(cfg, "glo", "dir", "15s"), np.full((n15, n15), 255, np.uint8) if d15 is None else d15, t15, 255
    )
    _tif(
        dis.raster_path(cfg, "glo", "msk", "15s"),
        np.full((n15, n15), 255, np.uint8) if msk15 is None else msk15,
        t15,
        255,
    )
    rivers = gpd.GeoDataFrame(
        [{"HYRIV_ID": r[0], "NEXT_DOWN": r[1], "UPLAND_SKM": r[2], "DIS_AV_CMS": r[3]} for r in reaches],
        geometry=[r[4] for r in reaches], crs=4326,
    )  # fmt: skip
    pyogrio.write_dataframe(rivers, cfg["paths"]["rivers"], driver="GPKG")
    return cfg


def _tif(path, data, transform, nodata):
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                       dtype=data.dtype, crs="EPSG:4326", transform=transform, nodata=nodata) as dst:  # fmt: skip
        dst.write(data, 1)


def run(cfg, *cells_or_points):
    points = [p if isinstance(p, Point) else Point(lon3(p[1]), lat3(p[0])) for p in cells_or_points]
    return dis.assign(gpd.GeoSeries(points, crs=4326), cfg)


def test_a_creek_reaches_the_tributary_and_the_larger_river_within_the_radius(tmp_path):
    cfg = write_world(tmp_path, *base_world(), main_option="larger_river")
    row = run(cfg, (10, 2)).iloc[0]
    assert os.environ["GDAL_CACHEMAX"] == str(cfg["gdal_cache_mb"])  # a small raster cache in every worker
    assert (row["DIS_TYPE"], row["DIS_CHECK"]) == (dis.RIVER, dis.PASSED)
    assert row["FIRST_HYRIV_ID"] == 5 and row["FIRST_RIVER_DIS"] == 0.5
    assert (row["FIRST_LON"], row["FIRST_LAT"]) == pytest.approx((lon3(17), lat3(10)))
    assert row["DIS_PATH_KM"] == pytest.approx(15 * 0.0927 * np.cos(np.radians(lat3(10))), rel=0.01)  # 15 cells east
    # downstream from T: M (2.4 km away), then reach 3 (5 km away, larger): reach 3, at its point closest to the plant
    assert row["LARGE_HYRIV_ID"] == 3 and row["LARGE_RIVER_DIS"] == 52.0
    assert row["LARGE_LON"] == pytest.approx(lon15(8), abs=1e-6) and row["LARGE_LAT"] == pytest.approx(
        lat15(11), abs=1e-6
    )
    assert row["LARGE_DIST_KM"] == pytest.approx(4.97, abs=0.05)
    assert row["HYRIV_ID"] == 3 and row["RIVER_DIS"] == 52.0  # main_option larger_river
    first, large = shapely.from_wkb(row["FIRST_WKB"]), shapely.from_wkb(row["LARGE_WKB"])  # the points as WKB
    assert (first.x, first.y) == pytest.approx((row["FIRST_LON"], row["FIRST_LAT"]))
    assert (large.x, large.y) == pytest.approx((row["LARGE_LON"], row["LARGE_LAT"]))


def test_the_radius_and_the_main_option(tmp_path):
    cfg = write_world(tmp_path, *base_world(), larger_river_radius_km=3.0)
    assert cfg["main_option"] == "first_river"  # the release's outfall: the first river downhill (3 Dec 2026)
    row = run(cfg, (10, 2)).iloc[0]
    assert row["LARGE_HYRIV_ID"] == 2 and row["HYRIV_ID"] == 5 and row["RIVER_DIS"] == 0.5
    cfg = write_world(tmp_path, *base_world(), larger_river_radius_km=0.5)
    row = run(cfg, (10, 2)).iloc[0]  # T itself is 0.9 km away: the first river is kept, at its point
    assert row["LARGE_HYRIV_ID"] == 5 and (row["LARGE_LON"], row["LARGE_LAT"]) == pytest.approx((lon3(17), lat3(10)))


def test_the_check_keeps_a_creek_off_the_big_river_beside_it(tmp_path):
    d, acc, msk, reaches = base_world()
    # T2 (reach 6) runs south in column 37 (15 arc-second column 7, beside M), the cells east of it drain west into it
    d[31:55, 37], acc[31:56, 37] = 4, cells(20)
    d[31:55, 38:42] = 16
    d[55, 37:42], acc[55, 37:42] = 1, cells(20)
    reaches.append((6, 2, 40.0, 0.4, LineString([(lon15(7), lat15(6)), (lon15(7), lat15(11)), (lon15(8), lat15(11))])))
    cfg = write_world(tmp_path, d, acc, msk, reaches)
    row = run(cfg, (40, 40)).iloc[0]  # in M's 15 arc-second cell, but its water flows west into T2
    assert row["FIRST_HYRIV_ID"] == 6 and row["DIS_CHECK"] == dis.PASSED
    assert row["FIRST_LON"] == pytest.approx(lon3(37))
    row = run(cfg, (40, 44)).iloc[0]  # east of M: into M
    assert row["FIRST_HYRIV_ID"] == 2


def test_sea_and_inland_sink(tmp_path):
    d, acc, msk, reaches = base_world()
    d[5:8, 50:53], acc[5:8, 50:53] = 4, 5  # a little valley east of M that ends in a sink
    d[8, 51], msk[8, 51] = 0, 3
    d[59, 0:5], msk[59, 0:5] = 0, 2  # the coast in the south-west corner
    d[50:59, 0:5] = 4
    cfg = write_world(tmp_path, d, acc, msk, reaches)
    out = run(cfg, (6, 51), (52, 1))
    assert out["DIS_TYPE"].tolist() == [dis.INLAND_SINK, dis.SEA]
    assert out["DIS_CHECK"].tolist() == [dis.NO_RIVER, dis.NO_RIVER]
    assert out["HYRIV_ID"].isna().all() and out["LARGE_HYRIV_ID"].isna().all()
    assert out["FIRST_WKB"].notna().all() and out["LARGE_WKB"].isna().all()  # the sea's point; no larger river
    assert (out.loc[1, "FIRST_LON"], out.loc[1, "FIRST_LAT"]) == pytest.approx((lon3(1), lat3(59)))


def test_a_point_off_the_data_moves_to_land_or_gets_no_data(tmp_path):
    d, acc, msk, reaches = base_world()
    d[:, :3], acc[:, :3], msk[:, :3] = 255, ACC_NODATA, 255  # the sea in the three westernmost columns
    cfg = write_world(tmp_path, d, acc, msk, reaches)
    out = run(cfg, (10, 2), Point(WEST - 0.02, lat3(10)))  # 0.1 km and 1.5 km off the coast
    assert out.loc[0, "FIRST_HYRIV_ID"] == 5 and out.loc[0, "DIS_CHECK"] == dis.PASSED
    assert (out.loc[1, "DIS_TYPE"], out.loc[1, "DIS_CHECK"]) == (dis.NONE, dis.NO_DATA)
    assert out.loc[1, ["FIRST_WKB", "LARGE_WKB", "FIRST_LON"]].isna().all()


def test_without_3_arc_second_data_the_15_arc_second_grid(tmp_path):
    _, _, _, reaches = base_world()
    n15 = N3 // dis.FACTOR
    d15 = np.full((n15, n15), 1, np.uint8)
    d15[:, 8] = 4
    d15[n15 - 1, 8] = 0
    msk15 = np.ones((n15, n15), np.uint8)
    msk15[n15 - 1, 8] = 2
    empty = np.full((N3, N3), 255, np.uint8)
    cfg = write_world(tmp_path, empty, np.full((N3, N3), ACC_NODATA, np.uint32), empty, reaches, d15, msk15)
    row = run(cfg, Point(lon15(1), lat15(1))).iloc[0]  # 15 arc-second cell (1, 1): east along row 1, T at column 3
    assert (row["FIRST_HYRIV_ID"], row["DIS_CHECK"]) == (5, dis.NOT_NEEDED)
    assert row["FIRST_LON"] == pytest.approx(lon15(3))


def test_a_path_too_long_takes_the_first_reach_it_touched(tmp_path):
    d, acc, msk, reaches = base_world()
    acc[:, 42] = 5  # M's cells drain too little land for M: the check never passes
    cfg = write_world(tmp_path, d, acc, msk, reaches, max_path_km=1.0, larger_river_radius_km=1.0)
    row = run(cfg, (40, 44)).iloc[0]
    assert (row["DIS_TYPE"], row["DIS_CHECK"], row["FIRST_HYRIV_ID"]) == (dis.RIVER, dis.FAILED, 2)
    assert row["FIRST_LON"] == pytest.approx(lon3(44))  # where the path first touched M


def test_missing_rasters_or_columns_stop_before_anything_is_traced(tmp_path):
    d, acc, msk, reaches = base_world()
    cfg = write_world(tmp_path, d, acc, msk, reaches)
    rivers = gpd.read_file(cfg["paths"]["rivers"]).drop(columns=["UPLAND_SKM"])
    pyogrio.write_dataframe(rivers, cfg["paths"]["rivers"], driver="GPKG")
    with pytest.raises(KeyError, match="UPLAND_SKM"):
        run(cfg, (10, 2))
    (tmp_path / "hydrosheds" / "eu_acc_3s.tif").unlink()
    with pytest.raises(FileNotFoundError, match="eu_acc_3s"):
        run(cfg, (10, 2))


def test_compared_with_hydrowaste_along_the_network(tmp_path):
    cfg = write_world(tmp_path, *base_world())
    dis._REACHES = dis.reach_table(cfg)
    ours = np.array([5, 3, 2, 5, pd.NA, 2], dtype=object)
    theirs = np.array(["5.0", 2, "3", 9.0, 2, "<NA>"], dtype=object)  # text, as HydroWASTE's IDs in the release
    assert dis.relation(ours, theirs, dis._REACHES, 10).tolist() == [
        "same reach", "ours downstream", "ours upstream", "other river", "ours none", "no HydroWASTE reach",
    ]  # fmt: skip


@pytest.mark.real_atomic_output  # both layers go to a new file that replaces the old one
def test_the_release_file_gets_the_columns_in_place_once(tmp_path):
    cfg = write_world(tmp_path, *base_world())
    rx = load_config("release_export")
    path = tmp_path / "release.gpkg"
    rx["paths"] = {**rx["paths"], "release_filepath": str(path)}
    from wwtp.data_merge.outfall import DIL_COLUMNS

    OUTFALL_COLUMNS = [*DIL_COLUMNS, "W_M3S"]  # added later by outfall_release (as the effluent and canal columns)

    # the first release's columns: neither ours nor the outfall's (outfall_release adds those later)
    old = [c for c in rx["columns"] if c not in dis.OUTPUT_COLUMNS and c not in ("HW_HYRIV_ID", "HW_RIVER_DIS")]
    old = [c for c in old if c not in OUTFALL_COLUMNS]
    old = old[: old.index("epsg")] + ["HYRIV_ID", "RIVER_DIS"] + old[old.index("epsg") :]  # the first release's
    plants = [Point(lon3(2), lat3(10)), Point(lon3(44), lat3(40))]
    data = {c: [None, None] for c in old}
    data.update({"WASTE_ID": [0, 1], "ISO_2": ["DE", "DE"], "HYRIV_ID": ["5.0", "<NA>"], "RIVER_DIS": [1.5, 2.5],
                 "WKT_WWTP": [p.wkt for p in plants]})  # fmt: skip
    areas = gpd.GeoDataFrame(data, geometry=[p.buffer(0.001) for p in plants], crs=4326)
    points = gpd.GeoDataFrame(areas.drop(columns=["WKT_WWTP", "geometry"]), geometry=plants, crs=4326)
    points["WKT_SERVICE_AREA"] = areas.geometry.to_wkt()
    areas.to_file(path, layer=rx["layers"]["areas"], driver="GPKG")
    points.to_file(path, layer=rx["layers"]["points"], driver="GPKG", mode="a")

    dis.patch_release(cfg, rx, dry_run=True)
    assert "FIRST_HYRIV_ID" not in pyogrio.read_info(path, layer=rx["layers"]["points"])["fields"]  # nothing written
    for _ in range(2):  # a second run gives the same file
        dis.patch_release(cfg, rx, dry_run=False)
        a = gpd.read_file(path, layer=rx["layers"]["areas"])
        p = gpd.read_file(path, layer=rx["layers"]["points"])
        expected = [c for c in rx["columns"] if c not in OUTFALL_COLUMNS]
        assert list(a.columns) == [*expected, "geometry"]
        assert list(p.columns) == [c for c in expected if c != "WKT_WWTP"] + ["WKT_SERVICE_AREA", "geometry"]
        assert p["HW_HYRIV_ID"].tolist() == ["5.0", "<NA>"] and p["HW_RIVER_DIS"].tolist() == [1.5, 2.5]  # as they were
        assert p["FIRST_HYRIV_ID"].tolist() == [5, 2] and a["HYRIV_ID"].tolist() == p["HYRIV_ID"].tolist()
        assert gpd.GeoSeries.from_wkb(p["FIRST_WKB"]).x.tolist() == pytest.approx(p["FIRST_LON"].tolist())
    report = pd.read_csv(cfg["paths"]["report"])
    assert set(report["table"]) == {"type and check", "country and check", "FIRST vs HydroWASTE", "LARGE vs HydroWASTE"}
    first = report[report["table"] == "FIRST vs HydroWASTE"].set_index("vs_hydrowaste")["plants"]
    assert first.to_dict() == {"same reach": 1, "no HydroWASTE reach": 1}  # HydroWASTE's IDs as text, as in the release


@pytest.mark.real_atomic_output
def test_the_release_step_stops_when_too_few_plants_pass(tmp_path):
    d, acc, msk, reaches = base_world()
    acc[:] = 5  # nothing ever fits: every path too long
    cfg = write_world(tmp_path, d, acc, msk, reaches, max_path_km=1.0, larger_river_radius_km=1.0)
    rx = load_config("release_export")
    path = tmp_path / "release.gpkg"
    rx["paths"] = {**rx["paths"], "release_filepath": str(path)}
    plant = Point(lon3(30), lat3(10))
    data = {"WASTE_ID": [0], "ISO_2": ["DE"], "HYRIV_ID": [1], "RIVER_DIS": [1.0], "WKT_WWTP": [plant.wkt]}
    areas = gpd.GeoDataFrame(data, geometry=[plant.buffer(0.001)], crs=4326)
    areas.to_file(path, layer=rx["layers"]["areas"], driver="GPKG")
    gpd.GeoDataFrame(areas.drop(columns=["WKT_WWTP", "geometry"]), geometry=[plant], crs=4326).to_file(
        path, layer=rx["layers"]["points"], driver="GPKG", mode="a"
    )
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="nothing written"):
        dis.patch_release(cfg, rx, dry_run=False)
    assert path.read_bytes() == before and not (tmp_path / "report.csv").exists()


def test_a_failing_block_is_marked_and_the_others_go_on(tmp_path, monkeypatch):
    cfg = write_world(tmp_path, *base_world(), block_deg=0.01)  # two blocks
    real = dis.trace_window

    def broken(lon, lat, cfg):
        if lon[0] > lon3(30):
            raise RuntimeError("broken block")
        return real(lon, lat, cfg)

    monkeypatch.setattr(dis, "trace_window", broken)
    out = run(cfg, (10, 2), (40, 44))
    assert out["DIS_CHECK"].tolist() == [dis.PASSED, dis.ERROR] and out.loc[1, "DIS_TYPE"] == dis.NONE
