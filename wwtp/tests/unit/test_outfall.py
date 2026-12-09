"""The plant's outfall in the release (wwtp.data_merge.outfall): reported first, destination, the dilution
outfall, canal flag, effluent; on the made-up world of test_discharge (creek plants drain into tributary T, reach 5, which joins the main
river M, reach 2) with the real outfalls of test_discharge_validation."""

import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import shapely
from pyproj import Geod
from shapely.geometry import LineString, Point

from wwtp import release_export as rx_module
from wwtp.data_merge import discharge as dis
from wwtp.data_merge import discharge_dilution as dil
from wwtp.data_merge import outfall as of
from wwtp.starter import load_config

from .test_discharge import lat3, lon3, lon15
from .test_discharge_validation import canals
from .test_discharge_validation import setup as validation_setup

pytestmark = pytest.mark.unit
GEOD = Geod(ellps="WGS84")
PEOPLE = 5000.0
RATE = 200.0  # L per person and day: HydroWASTE's estimated plants in Germany
# (name, cell, ISO_2, uwwCode, SOURCE_DS, SOURCE_ID, HW_WASTE_ID)
PLANTS = [
    ("DE1", (10, 2), "DE", "DE1", "UWW", "DE1", "7.0"),  # reported on T, as downhill; its HydroWASTE ID is wrong
    ("DE4", (12, 2), "DE", "DE4", "UWW", "DE4", None),  # downhill to T, but reports its outfall on M
    ("DE3", (20, 30), "DE", "DE3", "UWW", "DE3", None),  # reports freshwater at the plant itself
    ("DE5", (35, 2), "DE", "DE5", "UWW", "DE5", None),  # reports an outfall on land, used for irrigation
    ("DE6", (45, 2), "DE", "DE6", "UWW", "DE6", None),  # reported inactive
    ("CA", (20, 2), "CA", None, "CA_WSER", "4711", None),  # its point of entry lies on T, at the end of a canal
    ("HW", (50, 50), "DE", None, "HW", "9", "9"),  # nothing reported; a canal 120 m away, M 480 m
    ("US", (5, 2), "US", None, "US_CWNS", "00000000001", "12"),  # its permit's outfall on T; decommissioned
]


def world(tmp_path):
    """The settings (as outfall_config) and the plants with their discharge columns."""
    vcfg, rx = validation_setup(tmp_path, radii=(0,))
    truth_dir = vcfg["paths"]["uwwtd_dir"]
    points = pd.DataFrame({
        "uwwCode": ["DE1", "DE4", "DE3", "DE5"], "dcpCode": ["o1", "o4", "o3", "o5"],
        "dcpLatitude": [lat3(10), lat3(30), lat3(20), lat3(35)],
        "dcpLongitude": [lon15(3), lon15(8), lon3(30), lon3(12)],
        "dcpWaterBodyType": ["FW", "FW", "FW", "LF"], "dcpState": ["Yes"] * 4, "dcpIrrigation": ["", "", "", "IR"],
    })  # fmt: skip
    codes = ["DE1", "DE4", "DE3", "DE5", "DE6"]
    rows = {name: cell for name, cell, *_ in PLANTS}
    plants_table = pd.DataFrame({"uwwCode": codes, "uwwLatitude": [lat3(rows[c][0]) for c in codes],
                                 "uwwLongitude": [lon3(rows[c][1]) for c in codes], "uwwState": ["1", "1", "1", "1", "0"],
                                 "uwwWasteWaterTreated": [365.25 * 86400, None, 0, None, None]})  # fmt: skip
    with zipfile.ZipFile(os.path.join(truth_dir, "UWWTD_ref2022_Art15_reported.zip"), "w") as zf:
        zf.writestr("DischargePoints.csv", "﻿" + points.to_csv(index=False, sep=";"))
        zf.writestr("UWWTPS.csv", plants_table.to_csv(index=False))
    hw = pd.DataFrame({  # 7: 10 degrees from DE1 (a wrong ID); 9: the HW plant, reported; 12: the US plant, closed
        "WASTE_ID": [7, 9, 12, 100, 101], "CNTRY_ISO": ["DEU"] * 5, "POP_SERVED": [1000] * 5,
        "WASTE_DIS": [RATE, 864.0, 500.0, RATE, RATE], "QUAL_WASTE": [1, 1, 1, 4, 4],
        "LAT_WWTP": [lat3(10) + 10, lat3(50), lat3(5), 0, 0], "LON_WWTP": [lon3(2), lon3(50), lon3(2), 0, 0],
        "STATUS": ["Closed", "Operational", "Decommissioned", "Not Reported", "Not Reported"],
        "LAT_OUT": np.nan, "LON_OUT": np.nan, "HYRIV_ID": np.nan, "COAST_10KM": 0,
    })  # fmt: skip
    with zipfile.ZipFile(vcfg["paths"]["hydrowaste"], "w") as zf:
        zf.writestr("HydroWASTE_v10/HydroWASTE_v10.csv", hw.to_csv(index=False))
    ccfg = canals(tmp_path, [LineString([(lon3(4), lat3(20)), (lon3(16), lat3(20))]),
                             LineString([(lon3(48), lat3(45)), (lon3(48), lat3(55))])])  # fmt: skip
    ocfg = load_config("outfall")
    ocfg["paths"] = {**ocfg["paths"], "report": str(tmp_path / "report.csv"),
                     "effluent_check": str(tmp_path / "effluent.csv")}  # fmt: skip
    cfg = ocfg | {"validation": {k: v for k, v in vcfg.items() if k not in ("dilution", "outfall", "canals")},
                  "dilution": vcfg["dilution"], "canals": ccfg}  # fmt: skip
    plants = gpd.GeoDataFrame({
        "ISO_2": [p[2] for p in PLANTS], "uwwCode": [p[3] for p in PLANTS], "SOURCE_DS": [p[4] for p in PLANTS],
        "SOURCE_ID": [p[5] for p in PLANTS], "HW_WASTE_ID": [p[6] for p in PLANTS], "2024_zonal_sum": PEOPLE,
        "category_number": 5, "total_area": 0.0,
    }, geometry=[Point(lon3(c), lat3(r)) for _, (r, c), *_ in PLANTS], crs=4326)  # fmt: skip
    discharge = dis.assign(plants.geometry, cfg["dilution"]["discharge"])
    return cfg, rx, plants, discharge


@pytest.mark.real_atomic_output
def test_reported_outfalls_first_with_their_destination_canal_and_effluent(tmp_path):
    cfg, _, plants, discharge = world(tmp_path)
    out = of.release_columns(plants, cfg)
    assert list(out.columns) == [*of.COLUMNS, *of.REACH_COLUMNS] and out.index.equals(plants.index)
    by = out.set_axis([p[0] for p in PLANTS])
    # DE1 reports its outfall on T: the release's outfall is the reported one, its reach T
    assert (by.loc["DE1", "OUT_SOURCE"], by.loc["DE1", "OUT_ID"], by.loc["DE1", "HYRIV_ID"]) == ("UWWTD", "o1", 5)
    assert by.loc["DE1", "OUT_FLAG"] == "reported"
    point = shapely.from_wkb(by.loc["DE1", "OUT_WKB"])
    assert (point.x, point.y) == (pytest.approx(by.loc["DE1", "OUT_LON"]), pytest.approx(by.loc["DE1", "OUT_LAT"]))
    assert (by.loc["DE1", "DEST_CODE"], by.loc["DE1", "DEST_SOURCE"]) == ("river", "reported")
    assert by.loc["DE1", "OUT_DIST_KM"] == pytest.approx(0.89, abs=0.03) and by.loc["DE1", "OUT_N_REPORTED"] == 1
    # DE4: downhill reaches T, but the plant reports M: reported first
    assert discharge.loc[1, "FIRST_HYRIV_ID"] == 5
    assert by.loc["DE4", "HYRIV_ID"] == 2 and by.loc["DE4", "RIVER_DIS"] == 50.0
    w = PEOPLE * RATE / 1000 / 86400
    assert by.loc["DE4", "W_M3S"] == pytest.approx(w)
    # the dilution outfall for every plant, next to the outfall: what discharge_dilution itself gives, with its point
    # as WKB, its reach's discharge and its distance from the plant
    expected = dil.assign_dilution(plants, cfg["dilution"]).set_axis(by.index)
    assert by["DIL_CODE"].tolist() == expected["DIL_CODE"].tolist()
    assert by["DIL_WATER"].tolist() == expected["DIL_WATER"].tolist()
    assert by["DIL_LON"].tolist() == pytest.approx(expected["DIL_LON"].tolist(), nan_ok=True)
    river = by["DIL_WATER"] == "river"
    assert river.any() and by.loc[river, "DIL_HYRIV_ID"].notna().all()
    assert (by.loc[river, "DIL_HYRIV_ID"].astype(float) == expected.loc[river, "DIL_HYRIV_ID"]).all()
    assert (by.loc[river, "DIL_RIVER_DIS"] > 0).all()
    point = shapely.from_wkb(by.loc["DE1", "DIL_WKB"])
    assert (point.x, point.y) == (pytest.approx(by.loc["DE1", "DIL_LON"]), pytest.approx(by.loc["DE1", "DIL_LAT"]))
    plant = plants.geometry.iloc[0]
    km = GEOD.inv(plant.x, plant.y, by.loc["DE1", "DIL_LON"], by.loc["DE1", "DIL_LAT"])[2] / 1000
    assert by.loc["DE1", "DIL_DIST_KM"] == pytest.approx(km, abs=0.001)
    assert by["W_M3S"].tolist() == pytest.approx([w] * len(by))
    assert not {"Q_MEAN", "DF_WG22", "UPA_KM2"} & set(out.columns)  # the river flow is out of the release
    # without a reported outfall away from the plant the outfall is the calculated one, the dilution outfall
    calculated = by["OUT_FLAG"] == "calculated"
    assert set(by.index[calculated]) == {"DE3", "DE6", "HW"} and (by.loc[calculated, "OUT_SOURCE"] == "modelled").all()
    assert by.loc[calculated, "OUT_LON"].tolist() == pytest.approx(by.loc[calculated, "DIL_LON"].tolist())
    assert by.loc[calculated, "OUT_LAT"].tolist() == pytest.approx(by.loc[calculated, "DIL_LAT"].tolist())
    assert by.loc[calculated, "HYRIV_ID"].tolist() == by.loc[calculated, "DIL_HYRIV_ID"].tolist()
    # DE3 reports freshwater at the plant itself: the calculated outfall, the reported destination
    assert (by.loc["DE3", "OUT_SOURCE"], by.loc["DE3", "DEST_CODE"]) == ("modelled", "river")
    assert by.loc["DE3", "DEST_SOURCE"] == "reported" and by.loc["DE3", "OUT_N_REPORTED"] == 0
    # DE5: on land, for irrigation: no river
    assert (by.loc["DE5", "OUT_SOURCE"], by.loc["DE5", "DEST_CODE"]) == ("UWWTD", "irrigation")
    assert pd.isna(by.loc["DE5", "HYRIV_ID"])
    # DE6 reported inactive, the US plant decommissioned in HydroWASTE: closed, whatever their outfall
    assert by.loc["DE6", "DEST_CODE"] == "closed" and by.loc["DE6", "OUT_SOURCE"] == "modelled"
    assert (by.loc["US", "DEST_CODE"], by.loc["US", "OUT_SOURCE"], by.loc["US", "OUT_ID"]) == (
        "closed",
        "US_NPDES",
        "US0000001/001",
    )
    assert by.loc["DE6", "W_M3S"] > 0
    # Canada: its point of entry (no type) lies on T, 60 m from the canal's end: river, on a canal
    assert (by.loc["CA", "OUT_SOURCE"], by.loc["CA", "DEST_CODE"], by.loc["CA", "HYRIV_ID"]) == ("CA_WSER", "river", 5)
    assert by.loc["CA", "CANAL_FLAG"] and by.loc["CA", "CANAL_TYPE"] == "canal"
    assert by.loc["CA", "CANAL_M"] == pytest.approx(60, abs=5) and by.loc["CA", "CANAL_PLANT_M"] == pytest.approx(
        119, abs=5
    )
    # the HW plant: nothing reported, M downhill 480 m away, a canal 120 m away: flagged
    assert (by.loc["HW", "OUT_SOURCE"], by.loc["HW", "DEST_CODE"], by.loc["HW", "DEST_SOURCE"]) == (
        "modelled",
        "river",
        "modelled",
    )
    assert by.loc["HW", "CANAL_FLAG"] and by.loc["HW", "CANAL_PLANT_M"] < 150 < by.loc["HW", "OUT_DIST_KM"] * 1000
    # a reported outfall away from canals and a creek plant 1 km from the canal: not flagged
    assert not by.loc["DE1", "CANAL_FLAG"] and not by.loc["DE4", "CANAL_FLAG"] and pd.isna(by.loc["DE1", "CANAL_TYPE"])
    # reported effluent: DE1's treated volume (UWWTD, 1 m³/s); the HW plant's HydroWASTE discharge (864 m³/day);
    # DE1's HydroWASTE ID is 10 degrees away (not linked), DE3 reports 0 (none)
    assert (by.loc["DE1", "W_REPORTED_M3S"], by.loc["DE1", "W_REPORTED_SRC"]) == (pytest.approx(1.0), "UWWTD")
    assert (by.loc["HW", "W_REPORTED_M3S"], by.loc["HW", "W_REPORTED_SRC"]) == (pytest.approx(0.01), "HydroWASTE")
    assert pd.isna(by.loc["DE3", "W_REPORTED_M3S"]) and pd.isna(by.loc["DE3", "W_REPORTED_SRC"])
    assert by.loc["US", "W_REPORTED_SRC"] == "HydroWASTE"  # decommissioned, its old discharge still reported
    check = of.effluent_check(out, plants["ISO_2"], plants["2024_zonal_sum"], cfg)
    every = check.set_index(["group", "value"])
    assert every.loc[("all", "all"), "plants"] == 3
    assert every.loc[("source", "HydroWASTE"), "plants"] == 2 and every.loc[("source", "UWWTD"), "plants"] == 1
    assert every.loc[("source", "UWWTD"), "median_modelled_over_reported"] == pytest.approx(w)
    assert every.loc[("source", "UWWTD"), "median_reported_l_person_day"] == pytest.approx(86400 * 1000 / PEOPLE)
    assert ("country", "DE") not in every.index  # fewer than effluent_min_plants


def test_france_reports_its_treated_volume_a_day(tmp_path):
    """UWWTD's uwwWasteWaterTreated is m³ a year, but France's is m³ a day (median 0.4 L per p.e. read as a year)."""
    folder = tmp_path / "eea_uwwtd"
    folder.mkdir()
    vcfg = load_config("discharge_validation")
    vcfg["paths"] = {**vcfg["paths"], "uwwtd_dir": str(folder)}
    vcfg["uwwtd_calls"] = [{"file": "a.zip", "points": "DischargePoints.csv", "plants": "UWWTPS.csv"}]
    table = pd.DataFrame({"uwwCode": ["FR001", "DE001", "FR002"], "uwwState": ["1", "1", "0"],
                          "uwwWasteWaterTreated": ["1000", "365250", "0"]})  # fmt: skip
    with zipfile.ZipFile(folder / "a.zip", "w") as zf:
        zf.writestr("UWWTPS.csv", table.to_csv(index=False))
    states, treated = of.uwwtd_plants(vcfg, load_config("outfall")["uwwtd_daily_volume"])
    assert treated == {"FR001": pytest.approx(365_250.0), "DE001": pytest.approx(365_250.0)}  # FR002: 0, none
    assert states == {"FR001": "1", "DE001": "1", "FR002": "0"}


def test_destinations_reported_and_modelled():
    cfg = load_config("outfall")
    got = of.destination_of(["FW", "es", "CW", "LF", "LC", "LF", None, None, None], ["", "", "", "IR", "in", "OT", "", "", ""],
                            [5, np.nan, np.nan, np.nan, np.nan, np.nan, 5, np.nan, np.nan],
                            ["river", "river", "river", "river", "river", "river", "sea", "sea", "river"], cfg)  # fmt: skip
    assert got.tolist() == ["river", "estuary", "sea", "irrigation", "infiltration", "land", "river", "sea", "river"]
    # the calculated outfall's destination and path type from the dilution outfall's water
    water = ["river", "lake", "sea", "sink", "none", None]
    assert of.dilution_destination(water).tolist() == [
        "river",
        "lake",
        "sea",
        "inland_sink",
        "unresolved",
        "unresolved",
    ]
    assert of.dilution_type(water).tolist() == [dis.RIVER, dis.RIVER, dis.SEA, dis.INLAND_SINK, dis.NONE, dis.NONE]


@pytest.mark.real_atomic_output  # both layers go to a new file that replaces the old one
def test_the_release_file_gets_the_outfall_columns_in_place(tmp_path):
    cfg, _, plants, discharge = world(tmp_path)
    rx = load_config("release_export")
    path = tmp_path / "release_file.gpkg"
    rx["paths"] = {**rx["paths"], "release_filepath": str(path)}
    columns = [c for c in rx["columns"] if c not in of.COLUMNS]  # the release before these columns
    n = len(plants)
    data = {c: [None] * n for c in columns}
    data.update({c: plants[c].tolist() for c in ["ISO_2", *of.LINK_COLUMNS, "2024_zonal_sum", "category_number",
                                                 "total_area"]})  # fmt: skip
    data.update({c: discharge[c].tolist() for c in dis.OUTPUT_COLUMNS})
    data.update({"WASTE_ID": list(range(n)), "WKT_WWTP": plants.geometry.to_wkt().tolist()})
    areas = gpd.GeoDataFrame(data, geometry=plants.geometry.buffer(0.001).to_numpy(), crs=4326)
    points = gpd.GeoDataFrame(areas.drop(columns=["WKT_WWTP", "geometry"]), geometry=plants.geometry.to_numpy(),
                              crs=4326)  # fmt: skip
    points["WKT_SERVICE_AREA"] = areas.geometry.to_wkt()
    rx_module.write(areas, points, rx, str(path))

    of.patch_release(cfg, rx, dry_run=True)
    assert "OUT_SOURCE" not in pyogrio.read_info(path, layer=rx["layers"]["points"])["fields"]  # nothing written
    for _ in range(2):  # a second run gives the same file
        of.patch_release(cfg, rx, dry_run=False)
        a = gpd.read_file(path, layer=rx["layers"]["areas"])
        p = gpd.read_file(path, layer=rx["layers"]["points"])
        assert list(a.columns) == [*rx["columns"], "geometry"]
        assert list(p.columns) == [c for c in rx["columns"] if c != "WKT_WWTP"] + ["WKT_SERVICE_AREA", "geometry"]
        assert p["HYRIV_ID"].tolist()[1] == 2 and p["FIRST_HYRIV_ID"].tolist()[1] == 5  # DE4: reported first
        assert p["OUT_SOURCE"].tolist() == a["OUT_SOURCE"].tolist()
        assert p["DEST_CODE"].tolist() == [
            "river",
            "river",
            "river",
            "irrigation",
            "closed",
            "river",
            "river",
            "closed",
        ]
        assert p["CANAL_FLAG"].tolist() == [False, False, False, False, False, True, True, False]
    report = pd.read_csv(tmp_path / "report.csv")
    assert {"OUT_SOURCE", "OUT_FLAG", "DEST_CODE", "CANAL_FLAG", "CANAL_TYPE", "W_REPORTED_SRC", "DIL_CODE",
            "DIL_WATER"} == set(report["column"])  # fmt: skip
    assert report[report["column"] == "OUT_FLAG"].set_index("value")["plants"].to_dict() == {"reported": 5,
                                                                                            "calculated": 3}  # fmt: skip
    assert report[report["column"] == "DIL_CODE"]["plants"].sum() == len(plants)
    assert p["DIL_CODE"].notna().all() and p["DIL_WKB"].tolist() == a["DIL_WKB"].tolist()
    counts = report[report["column"] == "OUT_SOURCE"].set_index("value")["plants"]
    assert counts.to_dict() == {"UWWTD": 3, "modelled": 3, "CA_WSER": 1, "US_NPDES": 1}
    assert (tmp_path / "effluent.csv").exists()
