"""WaterGAP 2.2 against WaterGAP 3 (wwtp.data_merge.flow_comparison), on the made-up world of test_discharge."""

import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import LineString, Point

from wwtp.data_merge import flow_comparison as fc
from wwtp.starter import load_config

from .test_discharge_dilution import setup, watergap3_file

pytestmark = pytest.mark.unit


def test_the_pour_point_is_the_end_nearer_the_next_reach():
    rivers = gpd.GeoDataFrame(
        {"HYRIV_ID": [1, 2, 3], "NEXT_DOWN": [2, 0, 2]},
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)]), LineString([(1, 0), (1, 1)])],
        crs=4326,
    )  # 3 is drawn upstream: its first point touches 2
    lon, lat = fc.pour_points(rivers)
    assert lon.tolist() == [1.0, 2.0, 1.0] and lat.tolist() == [0.0, 0.0, 0.0]


def test_measures():
    m = fc.measures(np.array([2.0, 1.0, 10.0, 0.0]), np.array([1.0, 1.0, 1.0, 5.0]))  # the 0 is left out
    assert m["n"] == 3 and m["median_ratio"] == 2.0 and m["within_x2"] == pytest.approx(2 / 3)
    assert m["within_x1.5"] == pytest.approx(1 / 3)


def riveratlas_zip(path, rows):
    folder = path.parent / "ra"
    folder.mkdir()
    gdf = gpd.GeoDataFrame(pd.DataFrame(rows, columns=fc.RIVERATLAS_COLUMNS), geometry=[Point(8, 50)] * len(rows),
                           crs=4326)  # fmt: skip
    pyogrio.write_dataframe(gdf, folder / "RiverATLAS_v10_eu.shp")
    with zipfile.ZipFile(path, "w") as zf:
        for f in os.listdir(folder):
            zf.write(folder / f, f"RiverATLAS_Data_v10_shp/RiverATLAS_v10_shp/{f}")


def test_the_comparison_writes_its_tables(tmp_path, monkeypatch):
    dcfg = setup(tmp_path, land=False, flow_source="watergap3")
    watergap3_file(dcfg["river_flow"]["paths"]["watergap3"], np.full(12, 0.2))  # 20 km² of land: 315 mm a year
    cfg = load_config("flow_comparison")
    cfg["paths"] = {**cfg["paths"], "riveratlas_zip": str(tmp_path / "ra.zip"),
                    "validation_plants": str(tmp_path / "plants.csv"), "output_dir": str(tmp_path / "out")}  # fmt: skip
    cfg["dilution"] = dcfg
    # reaches of the world: 2 (M, upper), 3 (M, lower), 5 (T), 9 (above the world)
    riveratlas_zip(
        tmp_path / "ra.zip", [(2, 50.0, 12.5, 80), (3, 52.0, 13.0, 80), (5, 0.5, 0.1, 30), (9, 49.0, 12, 80)]
    )
    pd.DataFrame({  # one plant on M: effluent 1 m³/s (option 3: 10 m³/s, DF 11)
        "candidate": ["radius_0km", "dilution"], "plant": [0, 0], "ISO_2": ["DE", "DE"], "kind": ["FW", "FW"],
        "at_plant": [False, False], "true_reach": [2, 2], "q_wg3_true": [10.0, 10.0], "low_wg3_true": [2.0, 2.0],
        "q_hr_true": [12.0, 12.0], "wg3_flow_true": ["watergap3"] * 2, "q_wg3_cand": [10.0, 10.0],
        "dilution_df": [11.0, 11.0],
    }).to_csv(cfg["paths"]["validation_plants"], index=False)  # fmt: skip
    monkeypatch.setattr(fc, "countries", lambda lon, lat, cfg: np.full(len(lon), "DE", dtype=object))
    result, plants = fc.run(cfg)
    assert {fc.PRODUCT, fc.MODELS} <= set(result["comparison"])  # the pin at M's mouth: models only
    pins = result[(result["comparison"] == fc.MODELS) & (result["group"] == "all")]
    assert pins["n"].tolist() == [1, 1]
    product = result[(result["comparison"] == fc.PRODUCT) & (result["group"] == "all")]
    assert set(product["statistic"]) == {fc.MEAN, fc.LOW} and (product["n"] > 0).all()
    assert set(result.loc[result["comparison"] == fc.PRODUCT, "group"]) >= {"all", "size", "country", "aridity"}
    # the plant: WaterGAP 3's lowest month 2 m³/s -> DF 3; WaterGAP 2.2's 12 x 12.5 / 50 = 3 -> DF 4
    low = plants[(plants["statistic"] == fc.LOW) & (plants["country"] == "all")].set_index("model")
    assert low.loc["WaterGAP 3", "median_df"] == pytest.approx(3.0) and low.loc["WaterGAP 2.2", "median_df"] == 4.0
    assert (low["share_df_below_5"] == 1.0).all()
    reaches = pyogrio.read_dataframe(os.path.join(cfg["paths"]["output_dir"], "flow_comparison_reaches.gpkg"))
    assert {"wg3_mean", "hr_mean", "method_mean", "ratio_mean", "ratio_low"} <= set(reaches.columns)


def test_without_riveratlas_the_mean_only(tmp_path, monkeypatch):
    dcfg = setup(tmp_path, land=False, flow_source="watergap3")
    watergap3_file(dcfg["river_flow"]["paths"]["watergap3"], np.full(12, 40.0))
    cfg = load_config("flow_comparison")
    cfg["paths"] = {**cfg["paths"], "riveratlas_zip": str(tmp_path / "none.zip"),
                    "validation_plants": str(tmp_path / "plants.csv"), "output_dir": str(tmp_path / "out")}  # fmt: skip
    cfg["dilution"] = dcfg
    pd.DataFrame(columns=["candidate", "plant", "ISO_2", "kind", "at_plant", "true_reach", "q_wg3_true", "low_wg3_true",
                          "q_hr_true", "wg3_flow_true", "q_wg3_cand", "dilution_df"]).to_csv(
        cfg["paths"]["validation_plants"], index=False
    )  # fmt: skip
    monkeypatch.setattr(fc, "countries", lambda lon, lat, cfg: np.full(len(lon), "DE", dtype=object))
    result, _ = fc.run(cfg)
    product = result[(result["comparison"] == fc.PRODUCT) & (result["group"] == "all")]
    assert product["statistic"].tolist() == [fc.MEAN]
