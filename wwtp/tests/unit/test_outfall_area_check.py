"""The distance between the dilution outfall and the real one by plant size (tank area, population), found correctly
and incorrectly (wwtp.data_merge.outfall_area_check), on made-up plants."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from wwtp.data_merge import outfall_area_check as oa
from wwtp.starter import load_config

pytestmark = pytest.mark.unit


def world(tmp_path):
    """Six validated plants. 10: no tanks, on the real reach, 0.1 km off. 11: 3,000 m², another reach, 1.6 km. 12:
    50,000 m², the real outfall off the rivers (no reach: not scored). 13: the real outfall at the plant (left out).
    14: another candidate's row. 15: 500 m², on the real reach, 0.3 km."""
    rows = pd.DataFrame({
        "candidate": ["dilution"] * 4 + ["mixed", "dilution"], "plant": range(6),
        "WASTE_ID": [10, 11, 12, 13, 14, 15], "ISO_2": "DE", "source": "UWWTD", "kind": "FW",
        "at_plant": [False, False, False, True, False, False], "lon": 1.0, "lat": 2.0, "lon_cand": 3.0,
        "lat_cand": 4.0, "dist_km": [0.1, 1.6, 0.4, np.nan, 0.0, 0.3], "same_reach": [1.0, 0.0, np.nan, np.nan, 1.0, 1.0],
        "relation": ["same reach", "other river", None, None, "same reach", "same reach"],
        "dilution_code": ["riverbank", "flow_path", "riverbank", "riverbank", "riverbank", "riverbank"],
    })  # fmt: skip
    plants_csv = tmp_path / "plants.csv"
    rows.to_csv(plants_csv, index=False)
    points = gpd.GeoDataFrame({"WASTE_ID": [12, 10, 11, 13, 14, 15],
                               "total_area": [50_000.0, 0.0, 3_000.0, 10.0, 10.0, 500.0],
                               "2024_zonal_sum": [9e5, 1500.0, 20_000.0, 1.0, 1.0, np.nan]},
                              geometry=[Point(x, 0) for x in range(6)], crs=4326)  # fmt: skip
    release = tmp_path / "release.gpkg"
    rx = load_config("release_export")
    points.to_file(release, layer=rx["layers"]["points"], driver="GPKG")
    rx["paths"] = {**rx["paths"], "release_filepath": str(release)}
    cfg = load_config("outfall_area_check")
    cfg["paths"] = {**cfg["paths"], "validation_plants": str(plants_csv), "output_dir": str(tmp_path / "out")}
    cfg["scales"] = ["linear", "log"]  # both drawn
    return cfg, rx


def test_size_classes():
    labels, order = oa.size_classes([0.0, np.nan, 999.0, 1000.0, 2e5], [1000, 5000])
    assert order == ["none", "<1,000", "1,000-5,000", ">=5,000"]
    assert labels.tolist() == ["none", "none", "<1,000", "1,000-5,000", ">=5,000"]


def test_median_and_percentiles_in_bins_of_equal_plant_numbers():
    area = np.array([5000, 100, 1200, 120, 1000, 150])
    m = np.array([6.0, 1.0, 5.0, 2.0, 4.0, 3.0])
    line = oa.running(area, m, 2)  # 100, 120, 150 | 1,000, 1,200, 5,000
    assert line[:, 0].tolist() == [120, 1200] and line[:, 1].tolist() == [2.0, 5.0]
    assert line[:, 2].tolist() == [1.5, 4.5] and line[:, 3].tolist() == [2.5, 5.5]


@pytest.mark.real_atomic_output
def test_found_correctly_and_incorrectly_by_tank_area(tmp_path):
    cfg, rx = world(tmp_path)
    plants, summary = oa.run(cfg, rx)
    by = plants.set_index("WASTE_ID")
    assert sorted(by.index) == [10, 11, 15]  # no reach, at the plant and the other candidate left out
    assert by["found"].to_dict() == {10: "correctly", 11: "incorrectly", 15: "correctly"}
    assert by["total_area"].to_dict() == {10: 0.0, 11: 3000.0, 15: 500.0}
    assert by["total_area_class"].to_dict() == {10: "none", 11: "1,000-5,000", 15: "<1,000"}
    assert by["2024_zonal_sum_class"].to_dict() == {10: "<2,000", 11: "10,000-100,000", 15: "none"}
    assert by["distance_km"].to_dict() == {10: 0.1, 11: 1.6, 15: 0.3}
    assert by.loc[11, ["model_lon", "real_lon", "relation"]].tolist() == [3.0, 1.0, "other river"]
    table = summary[summary["size"] == "total_area"].set_index(["found", "size_class"])
    assert table.loc[("correctly", "all"), ["plants", "distance_km_median"]].tolist() == [2, pytest.approx(0.2)]
    assert table.loc[("correctly", "none"), "share_of_group"] == 0.5
    assert table.loc[("incorrectly", "1,000-5,000"), "plants"] == 1
    assert table.loc[("all", "all"), "plants"] == 3
    people = summary[summary["size"] == "2024_zonal_sum"].set_index(["found", "size_class"])
    assert people.loc[("correctly", "none"), "plants"] == 1 and people.loc[("all", "all"), "plants"] == 3
    for name in ("outfall_area_plants.csv", "outfall_area_summary.csv", "outfall_area_check.png",
                 "outfall_area_check.pdf"):  # fmt: skip
        assert (tmp_path / "out" / name).stat().st_size > 0, name


def test_plants_missing_from_the_release_stop_it(tmp_path):
    cfg, rx = world(tmp_path)
    validation = pd.read_csv(cfg["paths"]["validation_plants"])
    validation.loc[0, "WASTE_ID"] = 99
    validation.to_csv(cfg["paths"]["validation_plants"], index=False)
    with pytest.raises(ValueError, match="not in the release"):
        oa.run(cfg, rx)
