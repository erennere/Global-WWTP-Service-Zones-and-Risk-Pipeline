"""Option 3 of the discharge location (wwtp.data_merge.discharge_dilution), on the made-up world of test_discharge.

Main river M (reach 2, 4,970 km² at 3 arc-seconds, 50 m³/s on 5,000 km²) runs south in column 42; tributary T
(reach 5, 30 km², 0.5 m³/s on 50 km²) runs south in column 17, then east in row 27 into M. Specific discharge is
0.01 m³/s per km² on both, so Q is 0.3 m³/s on T and 49.7 m³/s on M; other cells drain 0.04 km² (no channel).
The 15 arc-second grid is land for half a degree around the world.
"""

import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from wwtp.data_merge import discharge as dis
from wwtp.data_merge import discharge_dilution as dil
from wwtp.data_merge import river_flow as rf
from wwtp.starter import load_config

from .test_discharge import ACC_NODATA, N3, NORTH, WEST, _tif, base_world, lat3, lon3, write_world

pytestmark = pytest.mark.unit
RATE = 200.0  # L per person and day in the made-up HydroWASTE


def setup(tmp_path, d=None, lakes=(), land=True, **settings):
    world = list(base_world())
    if d is not None:
        world[0] = d
    dcfg = write_world(tmp_path, *world)
    if land:
        land_15s(dcfg)
    cfg = load_config("discharge_dilution")
    cfg["flow_source"] = "hydrorivers"
    cfg.update(settings)
    hw = tmp_path / "hw.zip"
    with zipfile.ZipFile(hw, "w") as zf:  # Germany estimated at RATE L per person and day
        zf.writestr("HydroWASTE_v10.csv", pd.DataFrame({"CNTRY_ISO": ["DEU", "DEU"], "POP_SERVED": [1000, 2000],
                    "WASTE_DIS": [RATE, 2 * RATE], "QUAL_WASTE": [4, 4]}).to_csv(index=False))  # fmt: skip
    cfg["paths"] = {**cfg["paths"], "hydrowaste": str(hw), "hydrolakes_zip": str(tmp_path / "lakes.zip"),
                    "hydrolakes": str(tmp_path / "lakes.gpkg")}  # fmt: skip
    if lakes:
        shp = tmp_path / "shp"
        shp.mkdir()
        gdf = gpd.GeoDataFrame({"Hylak_id": range(1, len(lakes) + 1), "Lake_area": [a for _, a in lakes]},
                               geometry=[g for g, _ in lakes], crs=4326)  # fmt: skip
        pyogrio.write_dataframe(gdf, shp / "HydroLAKES_polys_v10.shp")
        with zipfile.ZipFile(cfg["paths"]["hydrolakes_zip"], "w") as zf:
            for f in os.listdir(shp):
                zf.write(shp / f, f"HydroLAKES_polys_v10_shp/{f}")
    cfg["discharge"] = dcfg
    rcfg = load_config("river_flow")
    rcfg["paths"] = {**rcfg["paths"], "watergap3": str(tmp_path / "watergap3.nc"), "north_dir": str(tmp_path / "north")}
    cfg["river_flow"] = rcfg
    return cfg


def land_15s(dcfg, margin=120):
    """The 15 arc-second grid as land for ``margin`` cells (0.5 degrees) around the world: there, no 3 arc-second
    data is not the sea."""
    n15 = 12 + 2 * margin
    t15 = from_origin(WEST - margin * dis.RES_15S, NORTH + margin * dis.RES_15S, dis.RES_15S, dis.RES_15S)
    _tif(dis.raster_path(dcfg, "glo", "dir", "15s"), np.full((n15, n15), 1, np.uint8), t15, 255)
    _tif(dis.raster_path(dcfg, "glo", "msk", "15s"), np.ones((n15, n15), np.uint8), t15, 255)


def plants(*rows):
    """(row, col, people, category, tank m²) per plant, in Germany."""
    return gpd.GeoDataFrame({"ISO_2": ["DE"] * len(rows), "2024_zonal_sum": [r[2] for r in rows],
                             "category_number": [r[3] for r in rows], "total_area": [r[4] for r in rows]},
                            geometry=[Point(lon3(r[1]), lat3(r[0])) for r in rows], crs=4326)  # fmt: skip


def test_small_plants_stop_at_the_creek_large_ones_go_on_to_the_river(tmp_path):
    cfg = setup(tmp_path)
    out = dil.assign_dilution(plants((10, 2, 1000, 5, 0), (10, 3, 500_000, 5, 0), (10, 14, 1000, 5, 0)), cfg)
    small, large, bank = out.iloc[0], out.iloc[1], out.iloc[2]
    w = 1000 * RATE / 1000 / 86400
    assert small["DIL_W"] == pytest.approx(w) and small["DIL_QMIN"] == pytest.approx(4 * w)
    # 15 cells east to T (1.34 km, more than bank_km): the path, and T's 0.3 m³/s dilutes it enough
    assert (small["DIL_CODE"], small["DIL_WATER"], small["DIL_GRID"]) == (dil.FLOW, dil.RIVER, "3s")
    assert (small["DIL_LON"], small["DIL_LAT"]) == pytest.approx((lon3(17), lat3(10)))
    assert small["DIL_PATH_KM"] == pytest.approx(15 * 0.0927 * np.cos(np.radians(lat3(10))), rel=0.01)
    assert small["DIL_Q"] == pytest.approx(0.3, rel=0.01) and small["DIL_DF"] == pytest.approx((0.3 + w) / w, rel=0.01)
    # 500,000 people need 4.6 m³/s: past T, along it into M
    assert large["DIL_CODE"] == dil.FLOW and large["DIL_LON"] == pytest.approx(lon3(42))
    assert large["DIL_Q"] == pytest.approx(49.7, rel=0.01) and large["DIL_DF"] > 5
    # three cells from T: its bank
    assert bank["DIL_CODE"] == dil.BANK and bank["DIL_PATH_KM"] == pytest.approx(3 * 0.0596, rel=0.02)


def test_the_cap_keeps_a_small_plant_on_its_creek_with_low_dilution(tmp_path):
    cfg = setup(tmp_path, df_min=1000)  # 1,500 people would need 3.5 m³/s; the cap of the class is 2 km
    row = dil.assign_dilution(plants((10, 2, 1500, 5, 0)), cfg).iloc[0]
    assert row["DIL_CODE"] == dil.CAP and row["DIL_PATH_KM"] <= 2.0 and row["DIL_LON"] == pytest.approx(lon3(17))
    assert row["DIL_DF"] < 1000


def test_heavy_industry_goes_to_the_large_river_lakes_and_the_sea(tmp_path):
    lake = box(lon3(48) - dis.RES_3S / 2, lat3(45), lon3(50) + dis.RES_3S / 2, lat3(40))  # 3 x 6 cells east of M
    small = box(lon3(53), lat3(30), lon3(54), lat3(29))  # below min_lake_km2
    cfg = setup(tmp_path, lakes=[(lake, 1.5), (small, 0.01)])
    out = dil.assign_dilution(plants((10, 30, 1000, 4, 0), (10, 30, 1000, 5, 0), (42, 59, 1000, 5, 0),
                                     (57, 42, 20_000_000, 5, 0)), cfg)  # fmt: skip
    heavy, municipal, lake_plant, coast = out.iloc[0], out.iloc[1], out.iloc[2], out.iloc[3]
    assert (heavy["DIL_CODE"], heavy["DIL_WATER"]) == (dil.HEAVY, dil.RIVER) and heavy["DIL_Q"] > 10
    assert municipal["DIL_CODE"] == dil.FLOW and municipal["DIL_LON"] == pytest.approx(lon3(42))  # downhill to M
    # 9 cells west of the lake (0.54 km): downhill into it; no flow, no dilution factor there
    assert (lake_plant["DIL_CODE"], lake_plant["DIL_WATER"]) == (dil.LAKE_COAST, dil.LAKE)
    assert np.isnan(lake_plant["DIL_Q"]) and np.isnan(lake_plant["DIL_DF"])
    assert pyogrio.read_info(cfg["paths"]["hydrolakes"])["features"] == 1  # the small lake left out
    # 20 million people: M (49.7 m³/s) is too small, its mouth (row 59) two cells away is the sea
    assert (coast["DIL_CODE"], coast["DIL_WATER"]) == (dil.BANK, dil.SEA)


def test_north_of_the_3_arc_second_data_the_15_arc_second_grid(tmp_path):
    d = np.full((60, 60), 255, np.uint8)  # no 3 arc-second data: the 15 arc-second land, everything east
    cfg = setup(tmp_path, d=d)
    out = dil.assign_dilution(plants((10, 2, 1000, 5, 0), (10, 30, 500_000, 5, 0)), cfg)
    creek, river = out.iloc[0], out.iloc[1]
    assert creek["DIL_GRID"] == "15s" and creek["DIL_CODE"] in (dil.FLOW, dil.BANK)
    assert creek["DIL_Q"] == pytest.approx(0.5)  # T's own discharge at 15 arc-seconds
    assert river["DIL_GRID"] == "15s" and river["DIL_Q"] == pytest.approx(50.0)  # M


def test_rates_and_size_classes(tmp_path):
    cfg = setup(tmp_path, per_capita_l_day_range=[50, 150])
    rates = dil.per_capita_rates(cfg)
    assert rates["DE"] == 150 and rates[None] == 150  # clipped
    inputs = dil.plant_inputs(plants((0, 0, 1999, 5, 0), (0, 0, 2000, 4, 314.159), (0, 0, np.nan, 2, 0)), cfg)
    assert inputs["cap"].tolist() == [2.0, 5.0, 2.0] and inputs["heavy"].tolist() == [False, True, False]
    assert inputs["foot_km"].iloc[1] == pytest.approx(0.01) and inputs["w"].iloc[2] == 0.0


def watergap3_file(path, q_months):
    """A WaterGAP 3 NetCDF with the one 5 arc-minute cell holding the made-up world (8.0-8.083°E, 49.917-50°N);
    discharge in m³ per day as the team's file."""
    import netCDF4

    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("year", 1), ds.createDimension("month", 12), ds.createDimension("cell", 1)
        ds.createVariable("year", "i4", ("year",))[:] = [2020]
        ds.createVariable("month", "i4", ("month",))[:] = np.arange(1, 13)
        ds.createVariable("lat", "f8", ("cell",))[:] = [NORTH - 1 / 24]
        ds.createVariable("lon", "f8", ("cell",))[:] = [WEST + 1 / 24]
        q = ds.createVariable("discharge", "f4", ("year", "month", "cell"))
        q[:] = (np.asarray(q_months, float) * 86400).reshape(1, 12, 1)


def test_watergap3_flow_is_pinned_where_the_river_leaves_the_cell(tmp_path):
    # the sea around the world: all its land drains to M's mouth, the only cell leaving the 5′ cell (the pin)
    cfg = setup(tmp_path, land=False, flow_source="watergap3")
    months = 0.2 * (1 + 0.5 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False)))  # 20 km²: 315 mm a year
    watergap3_file(cfg["river_flow"]["paths"]["watergap3"], months)
    run_cfg = dil.setup(cfg)
    mouth = dil.flows_at([lon3(42), lon3(42) + dis.RES_3S], [lat3(59), lat3(59)], run_cfg)
    assert mouth["q"].tolist() == pytest.approx([months.mean()] * 2, rel=1e-4)  # the second point snaps onto M
    assert mouth["low"].tolist() == pytest.approx([months.min()] * 2, rel=1e-4)
    assert mouth["flow"].tolist() == ["watergap3"] * 2 and mouth["grid"].tolist() == ["3s"] * 2
    # 10,800 people need 0.1 m³/s: east into M, down M to where half the land has drained to it
    out = dil.assign_dilution(plants((20, 25, 10_800, 5, 0)), cfg)
    row = out.iloc[0]
    assert (row["DIL_CODE"], row["DIL_WATER"], row["DIL_FLOW"]) == (dil.FLOW, dil.RIVER, "watergap3")
    assert row["DIL_LON"] == pytest.approx(lon3(42)) and 0.1 <= row["DIL_Q"] < months.mean()
    assert row["DIL_Q_LOW"] / row["DIL_Q"] == pytest.approx(months.min() / months.mean(), rel=1e-4)
    assert row["DIL_DF_LOW"] < row["DIL_DF"]


def test_land_without_data_around_makes_the_flow_open(tmp_path):
    cfg = setup(tmp_path, flow_source="watergap3")  # land at 15 arc-seconds around: water may come from it
    cfg["river_flow"]["north_from_lat"] = 49.0  # as north of 60°N: the 3 arc-second data end, the land does not
    watergap3_file(cfg["river_flow"]["paths"]["watergap3"], np.full(12, 0.2))
    row = dil.assign_dilution(plants((10, 2, 1000, 5, 0)), cfg).iloc[0]
    assert row["DIL_FLOW"] == "watergap3_open" and row["DIL_Q"] > 0  # the gain: HydroRIVERS' (none known)


def tile(folder, files, west, north, arrays):
    """A (small) 3 arc-second tile: {file name: (array, dtype, nodata)}."""
    import rasterio

    folder.mkdir(parents=True, exist_ok=True)
    t = from_origin(west, north, dis.RES_3S, dis.RES_3S)
    for name, (arr, dtype, nodata) in zip(files, arrays):
        with rasterio.open(folder / name, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                           dtype=dtype, crs="EPSG:4326", transform=t, nodata=nodata) as dst:  # fmt: skip
            dst.write(arr.astype(dtype), 1)


def window_of(north_edge, cols_west=1):
    """col, row of the 3 arc-second grid one column west of 10°E, at ``north_edge``."""
    return round(190 / dis.RES_3S) - cols_west, round((90 - north_edge) / dis.RES_3S)


def test_merit_codes_become_hydrosheds_codes(tmp_path):
    d = np.array([[1, -128, 0], [-1, -9, 64]], np.int8)
    upa = np.array([[1.0, 2.0, 3.0], [4.0, -9999, 5.0]], np.float32)
    top = 60.0 + 2 * dis.RES_3S
    tile(tmp_path / "north" / "dir_n60e000", ["n60e010_dir.tif", "n60e010_upa.tif"], 10.0, top,
         [(d, "int8", -9), (upa, "float32", -9999)])  # fmt: skip
    north = rf.NorthTiles(str(tmp_path / "north"))
    dirs, msk, area, sea, missing, kind = north.read(*window_of(top), 4, 2)  # one column west: no tile there
    assert kind == "merit" and dirs.tolist() == [[255, 1, 128, 0], [255, 0, 255, 64]]
    assert msk[1, 1] == dis.MSK_INLAND_SINK and sea.tolist() == [[False] * 4, [False, False, True, False]]
    assert missing[:, 0].all() and not missing[:, 1:].any() and area[1, 2] == 0 and area[0, 3] == 3.0


def test_hydrography90m_codes_become_hydrosheds_codes(tmp_path):
    d = np.array([[1, 2, 8, -6], [0, -9999, 5, 3]], np.int16)  # NE, N, E, S leaving; none, sea, SW, NW
    acc = np.array([[0.5, 1.0, 2.0, 3.0], [-4.0, -9999, 5.0, 6.0]], np.float32)
    top = 61.0
    tile(tmp_path / "north" / "hydrography90m", ["direction_h18v02.tif", "accumulation_h18v02.tif"], 10.0, top,
         [(d, "int16", -9999), (acc, "float32", -9999)])  # fmt: skip
    north = rf.NorthTiles(str(tmp_path / "north"))
    dirs, msk, area, sea, missing, kind = north.read(*window_of(top, 0), 4, 2)
    assert kind == "hydrography90m" and dirs.tolist() == [[128, 64, 1, 4], [0, 255, 8, 32]]
    assert msk[1, 0] == dis.MSK_INLAND_SINK and sea[1, 1] and not missing.any()
    assert area.tolist() == [[0.5, 1.0, 2.0, 3.0], [4.0, 0.0, 5.0, 6.0]]


def test_north_of_60_degrees_option_3_traces_on_the_north_tiles(tmp_path):
    cfg = setup(tmp_path)
    d = np.full((40, 40), 4, np.int8)  # everything south to row 39, the coast (river mouths)
    d[39, :] = 0
    upa = np.tile(np.arange(1, 41, dtype=np.float32)[:, None] * 0.5, (1, 40))
    tile(tmp_path / "north", ["n60e010_dir.tif", "n60e010_upa.tif"], 10.0, 60.5,
         [(d, "int8", -9), (upa, "float32", -9999)])  # fmt: skip
    lat = 60.5 - 5.5 * dis.RES_3S
    pts = gpd.GeoDataFrame({"ISO_2": ["NO"], "2024_zonal_sum": [100], "category_number": [5], "total_area": [0]},
                           geometry=[Point(10.0 + 20.5 * dis.RES_3S, lat)], crs=4326)  # fmt: skip
    row = dil.assign_dilution(pts, cfg).iloc[0]
    assert row["DIL_GRID"] == "merit" and row["DIL_LON"] == pytest.approx(10.0 + 20.5 * dis.RES_3S)
    assert row["DIL_CODE"] in (dil.FLOW, dil.BANK, dil.LAKE_COAST, dil.CAP)


def test_the_hydrography90m_download_takes_the_tiles_of_the_plants_north_of_60(tmp_path, monkeypatch):
    import io

    import rasterio

    from wwtp import utils
    from wwtp.starter import load_config

    def tif_bytes(west, north):
        buf = io.BytesIO()
        with rasterio.MemoryFile() as mem:
            with mem.open(driver="GTiff", width=4, height=4, count=1, dtype="int16", crs="EPSG:4326",
                          transform=from_origin(west, north, dis.RES_3S, dis.RES_3S)) as dst:  # fmt: skip
                dst.write(np.ones((1, 4, 4), np.int16))
            buf.write(mem.read())
        return buf.getvalue()

    served = {"h20v02": tif_bytes(20.0, 65.0), "h00v00": tif_bytes(-180.0, 85.0)}  # the others: 404
    asked = []

    class Response:
        def __init__(self, body, status=200):
            self.body, self.status, self.text = body, status, body.decode("latin-1") if body else ""

        def raise_for_status(self):
            if self.status != 200:
                raise RuntimeError(f"HTTP {self.status}")

        def iter_content(self, chunk_size):
            yield self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    class Session:
        headers = {}

        def get(self, url, timeout, stream=False):
            asked.append(url)
            if url.endswith("tile_list.txt"):
                return Response(b"h00v00\nh20v02\nh22v02\n")
            tile_id = url.rsplit("_", 1)[1][:6]
            return Response(served[tile_id]) if tile_id in served else Response(b"", 404)

    monkeypatch.setattr(utils, "requests_session_with_retries", lambda: Session())
    cfg = load_config("river_flow")
    cfg["paths"] = {**cfg["paths"], "north_dir": str(tmp_path / "north")}
    rx = load_config("release_export")
    rx["paths"] = {**rx["paths"], "release_filepath": str(tmp_path / "release.gpkg")}
    plant = Point(20.0 + 1.5 * dis.RES_3S, 65.0 - 1.5 * dis.RES_3S)  # inside the (small) made-up tile h20v02
    gpd.GeoDataFrame({"WASTE_ID": [1, 2]}, geometry=[plant, Point(10.0, 50.0)], crs=4326).to_file(
        rx["paths"]["release_filepath"], layer=rx["layers"]["points"], driver="GPKG"
    )
    manifest = rf.download(cfg, rx, setup(tmp_path)["discharge"])
    files = sorted(os.listdir(tmp_path / "north" / "hydrography90m"))
    # the plant at 65°N lies in h20v02 (likely 20-40°E, 45-65°N): its two layers; nothing for the one at 50°N
    assert files == ["accumulation_h20v02.tif", "direction_h20v02.tif", "manifest.json"]
    assert manifest["windows"] == 1 and manifest["windows_covered"] == 1
    assert not any("h00v00" in u for u in asked)  # far away: never fetched once the plant was covered


def test_a_point_snaps_to_the_cell_of_its_reachs_river():
    upa = np.zeros((21, 21), np.float32)
    upa[:, 15] = 5000.0  # a river five cells east of the point
    upa[10, 11] = 3.0  # a creek cell next to the point
    grid = {"res": dis.RES_3S, "dirs": np.ones((21, 21), np.uint8), "snap_upa": upa}
    cfg = {"discharge": {"area_low": 0.7, "area_high": 1.3},
           "river_flow": {"snap_reach_m": 1000, "snap_cells": 2}}  # fmt: skip
    assert dil.snap(grid, 10, 10, 50.0, np.array([4000.0, 5200.0]), cfg) == (10, 15)  # the reported river
    assert dil.snap(grid, 10, 10, 50.0, np.array([np.nan, np.nan]), cfg) == (10, 11)  # no reach: within 2 cells


def test_the_grid_check_finds_the_direction_codes_that_route_to_the_accumulation(tmp_path):
    cfg = setup(tmp_path)
    rcfg, dcfg = cfg["river_flow"], cfg["discharge"]
    # a Hydrography90m tile around the made-up world: rows above 200 drain north (out of the window), the
    # others south; its accumulation is the land of the rows from 200 down to the cell
    west, top, h, w = 7.8, 50.3, 800, 900
    d = np.where(np.arange(h)[:, None] < 200, 2, 6) * np.ones((1, w), np.int16)
    lat = top - (np.arange(h) + 0.5) * dis.RES_3S
    km2 = (dis.RES_3S * dis.KM_PER_DEGREE) ** 2 * np.cos(np.radians(lat))
    acc = np.where(np.arange(h) < 200, km2, np.cumsum(np.where(np.arange(h) < 200, 0, km2)))
    tile(tmp_path / "north" / "hydrography90m", ["direction_h18v03.tif", "accumulation_h18v03.tif"], west, top,
         [(d, "int16", -9999), (np.repeat(acc[:, None], w, axis=1), "float32", -9999)])  # fmt: skip
    rcfg["check_window_deg"] = 0.2
    rcfg["check_points"] = {"world": [8.175, 49.967]}
    rcfg["paths"] = {**rcfg["paths"], "check_csv": str(tmp_path / "check.csv")}
    table = rf.check(rcfg, dcfg).set_index("grid")
    hs = table.loc["hydrosheds 3s"]
    assert hs["land15_without_dir3"] > 0.5 and "dir:" in hs["files_with_data"] and "acc:" in hs["files_with_data"]
    right = table.loc["hydrography90m: r.watershed (1 NE, counterclockwise)"]
    swapped = table.loc["hydrography90m: north and south swapped"]
    assert right["cells_checked"] > 1000 and right["within_10pct"] > 0.99 and right["loop_cells"] == 0
    assert swapped["loop_cells"] > 0 and not swapped["within_10pct"] > 0.5
    assert os.path.exists(tmp_path / "check.csv")


def test_where_hydrosheds_lacks_the_accumulation_the_tiles_take_over(tmp_path):
    # the made-up world's 3 arc-second accumulation is gone (as in Sweden south of 60°N); a Hydrography90m tile
    # holds the same directions and an accumulation of several directions per cell (1 km² everywhere)
    cfg = setup(tmp_path, land=False, flow_source="watergap3")
    dcfg = cfg["discharge"]
    _tif(dis.raster_path(dcfg, "eu", "acc", "3s"), np.full((N3, N3), ACC_NODATA, np.uint32),
         from_origin(WEST, NORTH, dis.RES_3S, dis.RES_3S), ACC_NODATA)  # fmt: skip
    assert rf.lacks_3s([lon3(10), 12.0], [lat3(5), 50.0], dcfg).tolist() == [True, False]
    grass = np.zeros(256, np.int16)
    grass[[1, 4, 16, 0]] = [8, 6, 4, 0]  # east, south, west, the mouth
    tile(tmp_path / "north" / "hydrography90m", ["direction_h18v04.tif", "accumulation_h18v04.tif"], WEST, NORTH,
         [(grass[base_world()[0]], "int16", -9999), (np.ones((N3, N3)), "float32", -9999)])  # fmt: skip
    watergap3_file(cfg["river_flow"]["paths"]["watergap3"], np.full(12, 0.2))
    mouth = dil.flows_at([lon3(42)], [lat3(59)], dil.setup(cfg))
    land = rf.cell_areas(NORTH, dis.RES_3S, N3).sum() * N3  # every cell drains to the mouth
    assert mouth["grid"].tolist() == ["hydrography90m"] and mouth["upa"].tolist() == pytest.approx([land], rel=1e-4)
    assert mouth["q"].tolist() == pytest.approx([0.2], rel=1e-4)


def test_the_release_columns_are_read_at_the_first_river_downhill(tmp_path):
    months = 0.2 * (1 + 0.5 * np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False)))
    (tmp_path / "wg3").mkdir()
    (tmp_path / "hr").mkdir()
    cfg = setup(tmp_path / "wg3", land=False, flow_source="watergap3")
    watergap3_file(cfg["river_flow"]["paths"]["watergap3"], months)
    pts = plants((20, 25, 10_800, 5, 0), (10, 2, 500, 5, 0), (30, 30, 500, 5, 0))
    # discharge's outfalls: M (reach 2) for the first, T (reach 5) for the second, the sea for the third
    outfall = pd.DataFrame({"FIRST_LON": [lon3(42), lon3(17), np.nan], "FIRST_LAT": [lat3(20), lat3(10), np.nan],
                            "FIRST_HYRIV_ID": [2, 5, None], "DIS_TYPE": [dis.RIVER, dis.RIVER, dis.SEA]})  # fmt: skip
    out = dil.release_columns(pts, outfall, cfg)
    assert list(out.columns) == dil.RELEASE_COLUMNS and out.index.equals(pts.index)
    row = out.iloc[0]
    assert (row["Q_SOURCE"], row["Q_GRID"]) == ("watergap3", "3s")
    assert row["UPA_KM2"] > 1000 and out.iloc[1]["UPA_KM2"] < 100  # on M, and on the creek T: not moved to M
    q = row[dil.RELEASE_MONTHS].to_numpy(float)
    assert row["Q_MEAN"] == pytest.approx(q.mean(), rel=1e-5) and row["Q_LOW"] == pytest.approx(q.min(), rel=1e-5)
    assert row["Q_LOW_MONTH"] == int(np.argmin(months)) + 1  # the river's driest month is WaterGAP 3's
    w = row["W_M3S"]
    assert row["DF_MEAN"] == pytest.approx((row["Q_MEAN"] + w) / w) and row["DF_LOW"] < row["DF_MEAN"]
    assert row["Q_WG22"] == pytest.approx(0.01 * row["UPA_KM2"], rel=1e-4)  # HydroRIVERS: 0.01 m³/s per km²
    assert row["DF_WG22"] == pytest.approx((row["Q_WG22"] + w) / w)
    sea = out.iloc[2]
    assert pd.isna(sea["Q_SOURCE"]) and sea[["Q_MEAN", "Q_WG22", "DF_MEAN", "DF_WG22"]].isna().all()
    assert sea["W_M3S"] > 0  # the effluent is known for every plant
    # the same outfalls where the flow is not WaterGAP 3's (outside its area): its values NaN, the rest there
    cfg = setup(tmp_path / "hr", land=False, flow_source="hydrorivers")
    row = dil.release_columns(pts, outfall, cfg).iloc[0]
    assert row["Q_SOURCE"] == "hydrorivers"
    for column in ["Q_MEAN", "Q_LOW", *dil.RELEASE_MONTHS, "DF_MEAN", "DF_LOW"]:
        assert pd.isna(row[column]), column
    assert pd.isna(row["Q_LOW_MONTH"]) and row["Q_WG22"] > 0 and row["DF_WG22"] > 1


@pytest.mark.real_atomic_output  # both layers go to a new file that replaces the old one
def test_the_release_file_gets_the_flow_and_dilution_columns_in_place(tmp_path):
    from wwtp import release_export as rx_module

    cfg = setup(tmp_path, land=False, flow_source="watergap3")
    watergap3_file(cfg["river_flow"]["paths"]["watergap3"], np.full(12, 0.2))
    cfg["paths"] = {**cfg["paths"], "release_report": str(tmp_path / "report.csv")}
    rx = load_config("release_export")
    path = tmp_path / "release.gpkg"
    rx["paths"] = {**rx["paths"], "release_filepath": str(path)}
    columns = [c for c in rx["columns"] if c not in dil.RELEASE_COLUMNS]  # the release before these columns
    where = [Point(lon3(25), lat3(20)), Point(30.0, 10.0)]  # in the made-up world; far outside any data
    data = {c: [None, None] for c in columns}
    data.update({"WASTE_ID": [0, 1], "ISO_2": ["DE", "DE"], "2024_zonal_sum": [10_800.0, 500.0],
                 "category_number": [5, 5], "total_area": [0.0, 0.0], "WKT_WWTP": [p.wkt for p in where],
                 "FIRST_LON": [lon3(42), None], "FIRST_LAT": [lat3(20), None], "FIRST_HYRIV_ID": [2, None],
                 "DIS_TYPE": [dis.RIVER, dis.NONE]})  # fmt: skip
    areas = gpd.GeoDataFrame(data, geometry=[p.buffer(0.001) for p in where], crs=4326)
    points = gpd.GeoDataFrame(areas.drop(columns=["WKT_WWTP", "geometry"]), geometry=where, crs=4326)
    points["WKT_SERVICE_AREA"] = areas.geometry.to_wkt()
    rx_module.write(areas, points, rx, str(path))

    dil.patch_release(cfg, rx, dry_run=True)
    assert "Q_MEAN" not in pyogrio.read_info(path, layer=rx["layers"]["points"])["fields"]  # nothing written
    for _ in range(2):  # a second run gives the same file
        dil.patch_release(cfg, rx, dry_run=False)
        a = gpd.read_file(path, layer=rx["layers"]["areas"])
        p = gpd.read_file(path, layer=rx["layers"]["points"])
        assert list(a.columns) == [*rx["columns"], "geometry"]
        assert list(p.columns) == [c for c in rx["columns"] if c != "WKT_WWTP"] + ["WKT_SERVICE_AREA", "geometry"]
        assert p["Q_SOURCE"].tolist()[0] == "watergap3" and pd.isna(p["Q_SOURCE"].iloc[1])
        assert p["Q_MEAN"].iloc[0] > 0 and pd.isna(p["Q_MEAN"].iloc[1]) and a["Q_MEAN"].iloc[0] == p["Q_MEAN"].iloc[0]
    report = pd.read_csv(tmp_path / "report.csv")
    assert {"Q_SOURCE", "Q_GRID", "share below 5", "share below 10"} == set(report["column"])
