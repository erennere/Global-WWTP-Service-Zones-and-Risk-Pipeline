"""The discharge locations against real outfalls (wwtp.data_merge.discharge_validation), on the made-up world of
test_discharge: the creek plant drains into tributary T (reach 5), which joins M (reach 2), which becomes reach 3."""

import io
import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from wwtp.data_merge import discharge_validation as dv
from wwtp.starter import load_config

from .test_discharge import base_world, lat3, lat15, lon3, lon15, write_world

pytestmark = pytest.mark.unit
WSER_ID = "Identification de l'installation/ Facility Identification"


def setup(tmp_path, radii=(0, 1, 10)):
    dcfg = write_world(tmp_path, *base_world())
    cfg = load_config("discharge_validation")
    cfg.update({"radii_km": list(radii)})
    cfg["paths"] = {"uwwtd_points": str(tmp_path / "dcp.csv"), "wser": str(tmp_path / "wser.csv"),
                    "echo_dir": str(tmp_path / "echo"), "hydrowaste": str(tmp_path / "hw.csv"),
                    "output_dir": str(tmp_path / "out")}  # fmt: skip
    cfg["discharge"] = dcfg
    plants = [  # cell (row, col), uwwCode, SOURCE_DS, SOURCE_ID, HW_WASTE_ID
        ((10, 2), "DE1", "UWW", "DE1", "7.0"),  # creek -> T
        ((40, 44), "DE2", "UWW", "DE2", None),  # -> M
        ((20, 30), "DE3", "UWW", "DE3", None),  # reported outfall at the plant itself
        ((20, 2), None, "CA_WSER", "4711", None),  # Canada: -> T
        ((50, 50), None, "HW", "9", None),  # no real outfall
        ((5, 2), None, "US_CWNS", "00000000001", None),  # United States: -> T
    ]
    pts = [Point(lon3(c), lat3(r)) for (r, c), *_ in plants]
    release = gpd.GeoDataFrame({"WASTE_ID": range(len(plants)), "ISO_2": ["DE", "DE", "DE", "CA", "DE", "US"],
                                "uwwCode": [p[1] for p in plants], "SOURCE_DS": [p[2] for p in plants],
                                "SOURCE_ID": [p[3] for p in plants], "HW_WASTE_ID": [p[4] for p in plants]},
                               geometry=pts, crs=4326)  # fmt: skip
    rx = load_config("release_export")
    rx["paths"] = {**rx["paths"], "release_filepath": str(tmp_path / "release.gpkg")}
    release.to_file(rx["paths"]["release_filepath"], layer=rx["layers"]["points"], driver="GPKG")
    pd.DataFrame(
        [  # real outfalls: DE1 on T, DE2 on M, DE3 at the plant
            {"source": "UWWTD", "key": "DE1", "outfall": "o1", "lon": lon15(3), "lat": lat3(10), "kind": "FW"},
            {"source": "UWWTD", "key": "DE2", "outfall": "o2", "lon": lon15(8), "lat": lat3(40), "kind": "FW"},
            {"source": "UWWTD", "key": "DE3", "outfall": "o3", "lon": lon3(30), "lat": lat3(20), "kind": "FW"},
            # DE2 also reports an outfall at its own reported location, 3 km from our point: not an outfall
            {
                "source": "UWWTD",
                "key": "DE2",
                "outfall": "o2b",
                "lon": 8.04,
                "lat": 49.93,
                "kind": "FW",
                "plant_lon": 8.04,
                "plant_lat": 49.93,
            },
        ]
    ).to_csv(cfg["paths"]["uwwtd_points"], index=False)
    pd.DataFrame({WSER_ID: ["4711"], "Latitude du point de rejet / Discharge point latitude": [lat3(20)],
                  "Longitude du point de rejet / Discharge point longitude": [lon15(3)],
                  "Latitude": [0.0], "Longitude": [0.0]}).to_csv(cfg["paths"]["wser"], index=False, encoding="cp1252")  # fmt: skip
    pd.DataFrame(
        {"WASTE_ID": [7], "LAT_OUT": [lat15(5)], "LON_OUT": [lon15(8)], "HYRIV_ID": [2], "COAST_10KM": [0]}
    ).to_csv(cfg["paths"]["hydrowaste"], index=False, encoding="latin-1")
    write_echo(cfg)
    return cfg, rx


def write_echo(cfg):
    """ECHO's two zips: the US plant's permit (an external outfall on T, plus rows that must not count) and others."""
    outfall = {"PERMIT_TYPE_CODE": "NPD", "PERMIT_STATUS_CODE": "EFF", "SIC_CODES": "4952", "NAICS_CODES": "",
               "SUB_TYPE_DESC": "External Outfall", "LATLONG_TYPE": "Permitted Feature"}  # fmt: skip
    rows = [
        {**outfall, "EXTERNAL_PERMIT_NMBR": "US0000001", "PERM_FEATURE_NMBR": "001", "LATITUDE83": lat3(5),
         "LONGITUDE83": lon15(3)},
        {**outfall, "EXTERNAL_PERMIT_NMBR": "US0000001", "PERM_FEATURE_NMBR": "999", "LATITUDE83": 49.9,
         "LONGITUDE83": 8.3, "SUB_TYPE_DESC": "Internal Outfall"},
        {**outfall, "EXTERNAL_PERMIT_NMBR": "US0000001", "PERM_FEATURE_NMBR": "", "LATITUDE83": 49.9,
         "LONGITUDE83": 8.3, "LATLONG_TYPE": "Facility"},
        {**outfall, "EXTERNAL_PERMIT_NMBR": "US0000002", "PERM_FEATURE_NMBR": "001", "LATITUDE83": 49.9,
         "LONGITUDE83": 8.3, "SIC_CODES": "2011"},  # a meat packer next door
    ]  # fmt: skip
    facilities = pd.DataFrame({"NPDES_ID": ["US0000001", "US0000002"], "GEOCODE_LATITUDE": [lat3(5) + 0.002] * 2,
                               "GEOCODE_LONGITUDE": [lon3(2)] * 2})  # fmt: skip
    folder = cfg["paths"]["echo_dir"]
    os.makedirs(folder, exist_ok=True)
    for name, member, df in (("npdes_outfalls_layer.zip", "NPDES_OUTFALLS_LAYER.csv", pd.DataFrame(rows)),
                             ("npdes_downloads.zip", "ICIS_FACILITIES.csv", facilities)):  # fmt: skip
        with zipfile.ZipFile(os.path.join(folder, name), "w") as zf:
            text = io.StringIO()
            df.to_csv(text, index=False)
            zf.writestr(member, text.getvalue())


@pytest.mark.real_atomic_output
def test_every_candidate_against_the_real_outfalls(tmp_path):
    cfg, rx = setup(tmp_path)
    plants, summary = dv.run(cfg, rx)
    by = plants.set_index(["candidate", "WASTE_ID"])
    assert set(plants["candidate"]) == {"radius_0km", "radius_1km", "radius_10km", "hydrowaste", "nearest_reach"}
    assert 4 not in plants["WASTE_ID"].tolist()  # no real outfall: not measured
    # United States: linked through the permit holder's location; only its external outfall with feature coordinates
    us = plants[(plants["candidate"] == "radius_0km") & (plants["WASTE_ID"] == 5)]
    assert us["source"].tolist() == ["US_NPDES"] and us["outfall"].tolist() == ["001"] and us["same_reach"].item() == 1
    # DE1: the first river is the real one; the larger river (10 km) and HydroWASTE (M) lie downstream of it
    assert by.loc[("radius_0km", 0), "relation"] == "same reach" and by.loc[("radius_0km", 0), "dist_km"] < 0.05
    assert by.loc[("radius_10km", 0), "relation"] == "ours downstream"
    assert by.loc[("hydrowaste", 0), "relation"] == "ours downstream" and by.loc[("hydrowaste", 0), "type_ok"] == 1
    # DE2 on M: right for the first river; with 10 km the larger reach 3 is downstream
    assert by.loc[("radius_0km", 1), "same_reach"] == 1 and by.loc[("radius_10km", 1), "relation"] == "ours downstream"
    assert by.loc[("radius_0km", 1), "outfall"] == "o2" and by.loc[("radius_10km", 1), "outfall"] == "o2"  # not o2b
    # DE3 reported at the plant: no distance, no river measure; the water body type still counts
    assert np.isnan(by.loc[("radius_0km", 2), "dist_km"]) and pd.isna(by.loc[("radius_0km", 2), "relation"])
    assert by.loc[("radius_0km", 2), "type_ok"] == 1
    # Canada: the discharge-point columns were found (not the plant's Latitude / Longitude)
    assert by.loc[("radius_0km", 3), "source"] == "CA_WSER" and by.loc[("radius_0km", 3), "same_reach"] == 1
    everyone = summary[(summary["group"] == "all")].set_index("candidate")
    assert everyone.loc["radius_0km", "same_reach"] == 1.0 and everyone.loc["radius_10km", "same_reach"] < 1.0
    assert everyone.loc["radius_0km", "plants"] == 5 and everyone.loc["hydrowaste", "with_outfall"] == 1
    head = summary[summary["group"] == "head to head with HydroWASTE"].set_index("candidate")
    assert head.loc["radius_0km", "plants"] == 1  # DE1 only
    assert (tmp_path / "out" / "summary.csv").exists() and (tmp_path / "out" / "plants.csv").exists()


@pytest.mark.real_atomic_output
def test_canada_is_left_out_when_its_columns_are_not_found(tmp_path, caplog):
    cfg, rx = setup(tmp_path, radii=(0,))
    pd.DataFrame({WSER_ID: ["4711"], "Latitude": [lat3(20)], "Longitude": [lon15(3)]}).to_csv(
        cfg["paths"]["wser"], index=False, encoding="cp1252"
    )
    plants, _ = dv.run(cfg, rx)
    assert "CA_WSER" not in set(plants["source"]) and "Canada left out" in caplog.text


@pytest.mark.real_atomic_output
def test_uwwtd_points_are_paged_newest_first_and_kept(tmp_path, monkeypatch):
    cfg = load_config("discharge_validation")
    cfg.update({"uwwtd_services": ["new", "old"], "uwwtd_plant_services": ["plants"], "page_size": 2})
    cfg["paths"] = {**cfg["paths"], "uwwtd_points": str(tmp_path / "dcp.csv")}

    def feature(code, dcp, x):
        return {"attributes": {"uwwCode": code, "dcpCode": dcp, "dcpWaterBodyType": "FW", "dcpLatitude": None,
                               "dcpLongitude": None}, "geometry": {"x": x, "y": 50.0}}  # fmt: skip

    pages = {
        ("new", "0"): {"features": [feature("A", "a1", 1.0), feature("B", "b1", 2.0)], "exceededTransferLimit": True},
        ("new", "2"): {"features": [feature("B", "b2", 3.0)]},
        ("old", "0"): {"features": [feature("B", "b_old", 9.0), feature("UK1", "u1", 4.0)]},
        ("plants", "0"): {
            "features": [
                {
                    "attributes": {"uwwCode": "A", "uwwLatitude": 50.0, "uwwLongitude": 1.0},
                    "geometry": {"x": 1.0, "y": 50.0},
                }
            ]
        },
    }
    calls = []

    class Response:
        def __init__(self, body):
            self.body = body

        def raise_for_status(self):
            pass

        def json(self):
            return self.body

    class Session:
        def get(self, url, params, timeout):
            calls.append(url)
            return Response(pages[(url.split("/")[0], params["resultOffset"])])

    monkeypatch.setattr(dv, "requests_session_with_retries", lambda: Session())
    out = dv.fetch_uwwtd(cfg)
    assert out["outfall"].tolist() == ["a1", "b1", "b2", "u1"]  # B from the newer call only
    assert out.loc[out["outfall"] == "b2", "lon"].item() == 3.0  # the geometry's coordinates
    assert out.loc[out["key"] == "A", "plant_lon"].item() == 1.0 and out["plant_lon"].isna().sum() == 3
    calls.clear()
    assert dv.fetch_uwwtd(cfg)["outfall"].tolist() == ["a1", "b1", "b2", "u1"] and not calls  # kept, not fetched again
