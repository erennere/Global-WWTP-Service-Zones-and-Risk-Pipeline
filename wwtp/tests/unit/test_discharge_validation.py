"""The discharge locations against real outfalls (wwtp.data_merge.discharge_validation), on the made-up world of
test_discharge: the creek plant drains into tributary T (reach 5), which joins M (reach 2), which becomes reach 3."""

import io
import json
import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from wwtp.data_merge import discharge_validation as dv
from wwtp.starter import load_config

from .test_discharge import base_world, lat3, lat15, lon3, lon15, write_world
from .test_discharge_dilution import land_15s

pytestmark = pytest.mark.unit
WSER_ID = "Identification de l'installation/ Facility Identification"


def setup(tmp_path, radii=(0, 1, 10)):
    dcfg = write_world(tmp_path, *base_world())
    cfg = load_config("discharge_validation")
    cfg.update({"radii_km": list(radii)})
    cfg["paths"] = {"validation_dir": str(tmp_path / "truth"), "uwwtd_dir": str(tmp_path / "truth" / "eea_uwwtd"),
                    "wser": str(tmp_path / "wser.csv"), "echo_outfalls": str(tmp_path / "echo" / "outfalls.zip"),
                    "echo_npdes": str(tmp_path / "echo" / "npdes.zip"), "hydrowaste": str(tmp_path / "hw.zip"),
                    "output_dir": str(tmp_path / "out")}  # fmt: skip
    cfg["discharge"] = dcfg
    land_15s(dcfg)
    rcfg = load_config("river_flow")
    rcfg["paths"] = {**rcfg["paths"], "watergap3": str(tmp_path / "wg3.nc"), "north_dir": str(tmp_path / "north")}
    cfg["dilution"] = load_config("discharge_dilution") | {"discharge": dcfg, "river_flow": rcfg,
                                                           "flow_source": "hydrorivers"}  # fmt: skip
    cfg["dilution"]["paths"] = {**cfg["dilution"]["paths"], "hydrowaste": cfg["paths"]["hydrowaste"],
                                "hydrolakes_zip": str(tmp_path / "lakes.zip"), "hydrolakes": str(tmp_path / "lakes.gpkg")}  # fmt: skip
    cfg["outfall"], cfg["canals"] = load_config("outfall"), canals(tmp_path)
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
                                "SOURCE_ID": [p[3] for p in plants], "HW_WASTE_ID": [p[4] for p in plants],
                                "2024_zonal_sum": 5000.0, "category_number": 5, "total_area": 0.0},
                               geometry=pts, crs=4326)  # fmt: skip
    rx = load_config("release_export")
    rx["paths"] = {**rx["paths"], "release_filepath": str(tmp_path / "release.gpkg")}
    release.to_file(rx["paths"]["release_filepath"], layer=rx["layers"]["points"], driver="GPKG")
    # real outfalls (the 2022 call: a zip of Article 15 tables, semicolons): DE1 on T, DE2 on M, DE3 at the plant;
    # DE2 also reports an outfall at its own reported location, 3 km from our point (not an outfall), and DE1 an
    # inactive one. The 2024 call is not there (its download failed).
    os.makedirs(cfg["paths"]["uwwtd_dir"])
    points = pd.DataFrame({
        "uwwCode": ["DE1", "DE2", "DE3", "DE2", "DE1"], "dcpCode": ["o1", "o2", "o3", "o2b", "o1_old"],
        "dcpLatitude": [lat3(10), lat3(40), lat3(20), 49.93, 49.5], "dcpLongitude": [lon15(3), lon15(8), lon3(30), 8.04, 8.5],
        "dcpWaterBodyType": ["FW", "FW", "fw", "FW", "FW"], "dcpState": ["Yes", "Yes", "Yes", "Yes", "No"],
        "dcpIrrigation": ["", "", "", "", "IR"],
    })  # fmt: skip
    plants_table = pd.DataFrame({"UWWCODE": ["DE2"], "UWWLATITUDE": [49.93], "UWWLONGITUDE": [8.04]})
    with zipfile.ZipFile(os.path.join(cfg["paths"]["uwwtd_dir"], "UWWTD_ref2022_Art15_reported.zip"), "w") as zf:
        zf.writestr("DischargePoints.csv", "\ufeff" + points.to_csv(index=False, sep=";"))
        zf.writestr("UWWTPS.csv", plants_table.to_csv(index=False))
    # Canada: one row per facility and point; 4711's point of entry (on T) is its outfall, not its final discharge
    # point at the plant, nor its overflow; 4712 (no plant of ours) has only a final discharge point
    types = ["Final Discharge Point", "Point of Entry", "Combined Sewer Overflow Point", "Final Discharge Point"]
    pd.DataFrame({WSER_ID: ["4711", "4711", "4711", "4712"], "Latitude/ Latitude": [lat3(20), lat3(20), 49.0, 50.0],
                  "Longitude/ Longitude": [lon3(2), lon15(3), 8.0, 8.0],
                  "Type de point (Anglais)/ Type of Point (English)": types}).to_csv(
        cfg["paths"]["wser"], index=False, encoding="cp1252")  # fmt: skip
    with zipfile.ZipFile(cfg["paths"]["hydrowaste"], "w") as zf:  # HydroWASTE as downloaded: the CSV in a zip
        zf.writestr("HydroWASTE_v10/HydroWASTE_v10.csv", pd.DataFrame(
            {"WASTE_ID": [7], "LAT_OUT": [lat15(5)], "LON_OUT": [lon15(8)], "HYRIV_ID": [2], "COAST_10KM": [0],
             "CNTRY_ISO": ["DEU"], "POP_SERVED": [1000], "WASTE_DIS": [200.0], "QUAL_WASTE": [4]}
        ).to_csv(index=False))  # fmt: skip
    # the fetch's manifest: why the 2024 call is not there
    with open(os.path.join(cfg["paths"]["validation_dir"], "manifest.json"), "w") as fh:
        json.dump(
            {"eea_uwwtd/UWWTD_ref2024_Art15_reported_PROVISIONAL.zip": {"error": "ConnectTimeout: no answer"}}, fh
        )
    write_echo(cfg)
    return cfg, rx


def canals(tmp_path, lines=None):
    """osm_canals' settings and file: by default one canal in row 20 from column 4 (2 cells, 120 m, east of the
    Canadian plant) to column 16, next to T (Canada's real outfall, on T in row 20, lies on it)."""
    ccfg = load_config("osm_canals")
    ccfg["paths"] = {**ccfg["paths"], "canals": str(tmp_path / "canals.gpkg")}
    lines = [LineString([(lon3(4), lat3(20)), (lon3(16), lat3(20))])] if lines is None else lines
    gdf = gpd.GeoDataFrame({"osm_type": ["way"] * len(lines), "osm_id": range(1, len(lines) + 1),
                            "kind": ["canal"] * len(lines), "name": [None] * len(lines)}, geometry=lines, crs=4326)  # fmt: skip
    gdf.to_file(ccfg["paths"]["canals"], layer="canals", driver="GPKG")
    return ccfg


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
        {**outfall, "EXTERNAL_PERMIT_NMBR": "US0000001", "PERM_FEATURE_NMBR": "002", "LATITUDE83": lat3(5),
         "LONGITUDE83": -lon15(3)},  # a sign slip: thousands of km away
    ]  # fmt: skip
    facilities = pd.DataFrame({"NPDES_ID": ["US0000001", "US0000002"], "GEOCODE_LATITUDE": [lat3(5) + 0.002] * 2,
                               "GEOCODE_LONGITUDE": [lon3(2)] * 2})  # fmt: skip
    os.makedirs(os.path.dirname(cfg["paths"]["echo_outfalls"]), exist_ok=True)
    for path, member, df in ((cfg["paths"]["echo_outfalls"], "NPDES_OUTFALLS_LAYER.csv", pd.DataFrame(rows)),
                             (cfg["paths"]["echo_npdes"], "ICIS_FACILITIES.csv", facilities)):  # fmt: skip
        with zipfile.ZipFile(path, "w") as zf:
            text = io.StringIO()
            df.to_csv(text, index=False)
            zf.writestr(member, text.getvalue())


@pytest.mark.real_atomic_output
def test_every_candidate_against_the_real_outfalls(tmp_path):
    cfg, rx = setup(tmp_path)
    plants, summary, sources = dv.run(cfg, rx)
    by = plants.set_index(["candidate", "WASTE_ID"])
    large = {f"dilution_large_{float(r):g}km" for r in cfg["large_plant_radii_km"]}
    assert set(plants["candidate"]) == {"radius_0km", "radius_1km", "radius_10km", "hydrowaste", "nearest_reach",
                                        "mixed", "dilution"} | large  # fmt: skip
    # no plant serves large_plant_people: option 3 with the large-plant rule is option 3
    for name in large:
        assert by.loc[name, "reach"].tolist() == by.loc["dilution", "reach"].tolist()
    assert set(summary.loc[summary["group"] == "people served", "value"]) == {"<100,000"}
    # option 3: 5,000 people need 0.05 m³/s, T has 0.3: DE1's outfall on T, as the real one; the plant's code kept
    assert (
        by.loc[("dilution", 0), "relation"] == "same reach" and by.loc[("dilution", 0), "dilution_code"] == "flow_path"
    )
    assert by.loc[("mixed", 0), "relation"] == "same reach"  # the nearest reach (T), not the sea
    # river flow at the real outfall and at the candidate's point (HydroRIVERS here: q of T x upstream area)
    assert by.loc[("radius_0km", 0), "q_wg3_true"] > 0 and by.loc[("radius_0km", 0), "wg3_flow_true"] == "hydrorivers"
    assert by.loc[("radius_0km", 0), "wg3_flow_log10"] < by.loc[("radius_10km", 0), "wg3_flow_log10"]  # T vs M
    flows_csv = pd.read_csv(os.path.join(cfg["paths"]["output_dir"], "flows.csv"))
    assert flows_csv.loc[0, "hydrorivers_m3s"] == "all" and flows_csv.loc[0, "outfalls"] >= 2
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
    # every truth file listed: used or why not, and the plants linked to it
    lines = sources.set_index("input")
    assert (
        lines.loc["UWWTD_ref2022_Art15_reported.zip", "status"] == "used (1 inactive points left out)"
        and lines.loc["UWWTD_ref2022_Art15_reported.zip", "plants_linked"] == 3
    )
    assert (
        lines.loc["UWWTD_ref2024_Art15_reported_PROVISIONAL.zip", "status"]
        == "not downloaded: ConnectTimeout: no answer"
    )
    assert lines.loc["UWWTD_ref2022_Art15_reported.zip", "outfalls"] == 4  # the inactive one left out
    assert lines.loc["outfalls.zip", "plants_linked"] == 1 and lines.loc["wser.csv", "plants_linked"] == 1
    assert lines.loc["outfalls.zip", "too_far"] == 1 and "002" not in set(plants["outfall"])  # the sign slip
    assert lines.loc["hw.zip", "status"] == "used"
    assert lines.loc["lakes.zip", "status"].startswith("not downloaded")  # option 3 ran without lakes
    assert "flow_path" in set(summary.loc[summary["group"] == "option 3 code", "value"])
    assert set(plants.loc[plants["source"] == "CA_WSER", "outfall"]) == {"Point of Entry"}
    assert lines.loc["wser.csv", "outfalls"] == 2  # 4711's point of entry, 4712's final discharge point
    assert "unknown" in set(summary.loc[summary["group"] == "water body type", "value"])  # Canada, US
    assert (tmp_path / "out" / "sources.csv").exists()
    # the modelled destination of every plant: the first river downhill, which passed its check
    assert set(summary.loc[summary["group"] == "modelled destination", "value"]) == {"river"}
    # the canal flag against the real outfalls on canals: Canada's lies on the canal; the canal is 120 m from its
    # plant and nearer than T: flagged from 250 m, not at 100 m
    canal = pd.read_csv(tmp_path / "out" / "canal_check.csv")
    flag = canal[canal["table"] == "flag within m of the plant"]
    flag = flag.set_index(flag["value"].astype(float))
    assert flag.loc[250.0, "on_canal"] == 1 and flag.loc[250.0, "flagged"] == 1
    assert flag.loc[250.0, "precision"] == 1 and flag.loc[250.0, "recall"] == 1
    assert flag.loc[100.0, "flagged"] == 0 and flag.loc[100.0, "recall"] == 0
    assert flag.loc[250.0, "plants"] == 4  # DE1, DE2, Canada, the US; DE3 reports its outfall at the plant
    by_flag = canal[canal["table"] == "flag at canal_near_m"].set_index("value")
    assert by_flag.loc["True", "plants"] == 1 and by_flag.loc["False", "plants"] == 3
    # where the wastewater goes: UWWTD's type against the model, for DE1, DE2 and DE3 (at the plant)
    dest = pd.read_csv(tmp_path / "out" / "destination_check.csv")
    assert dest.set_index(["reported", "modelled"])["plants"].to_dict() == {("river", "river"): 3}


@pytest.mark.real_atomic_output
def test_large_plants_go_to_the_largest_river_within_the_radius(tmp_path):
    """Every plant serves 5,000 people: with large_plant_people 4,000 they all count as large. Within 1 km the
    largest river is the one already traced (radius_1km); within 3 km (not among radii_km) it is traced for them; with
    10 km DE1 goes to M, downstream of its real outfall on T."""
    cfg, rx = setup(tmp_path)
    cfg.update({"large_plant_people": 4000, "large_plant_radii_km": [1, 3, 10]})
    plants, summary, _ = dv.run(cfg, rx)
    by = plants.set_index(["candidate", "WASTE_ID"])
    for r in (1, 10):
        assert by.loc[f"dilution_large_{r}km", "reach"].tolist() == by.loc[f"radius_{r}km", "reach"].tolist()
        assert by.loc[f"dilution_large_{r}km", "lon_cand"].tolist() == pytest.approx(
            by.loc[f"radius_{r}km", "lon_cand"].tolist(), nan_ok=True
        )
    assert "dilution_large_3km" in set(plants["candidate"]) and "radius_3km" not in set(plants["candidate"])
    assert by.loc[("dilution_large_10km", 0), "relation"] == "ours downstream"
    assert set(summary.loc[summary["group"] == "people served", "value"]) == {">=4,000"}


def test_canada_is_left_out_when_its_columns_are_not_found(tmp_path, caplog):
    cfg, rx = setup(tmp_path, radii=(0,))
    pd.DataFrame({WSER_ID: ["4711"], "Latitude/ Latitude": [lat3(20)], "Longitude/ Longitude": [lon15(3)]}).to_csv(
        cfg["paths"]["wser"], index=False, encoding="cp1252"
    )  # no point-type column
    plants, _, sources = dv.run(cfg, rx)
    assert "CA_WSER" not in set(plants["source"]) and "Canada left out" in caplog.text
    assert sources.set_index("truth").loc["CA_WSER", "status"].startswith("unreadable")


@pytest.mark.real_atomic_output
def test_a_region_whose_files_did_not_come_is_left_out_and_listed(tmp_path, caplog):
    cfg, rx = setup(tmp_path, radii=(0,))
    os.remove(cfg["paths"]["echo_npdes"])
    plants, _, sources = dv.run(cfg, rx)
    assert "US_NPDES" not in set(plants["source"]) and {"UWWTD", "CA_WSER"} <= set(plants["source"])
    assert "not downloaded" in sources.set_index("truth").loc["US_NPDES", "status"]
    assert "US_NPDES left out of the validation" in caplog.text


def test_uwwtd_calls_in_order_from_their_zips(tmp_path):
    cfg = load_config("discharge_validation")
    folder = tmp_path / "eea_uwwtd"
    folder.mkdir()
    cfg["uwwtd_calls"] = [
        {"file": "old.zip", "points": "DischargePoints.csv", "plants": "UWWTPS.csv"},
        {"file": "new.zip", "points": "DischargePoints.csv", "plants": "UWWTPs.csv"},
        {"file": "gone.zip", "points": "DischargePoints.csv", "plants": "UWWTPS.csv"},
        {"file": "broken.zip", "points": "DischargePoints.csv", "plants": "UWWTPS.csv"},
    ]
    cfg["paths"] = {**cfg["paths"], "uwwtd_dir": str(folder), "validation_dir": str(tmp_path)}

    def call(name, points, plants, plants_member, sep=","):
        with zipfile.ZipFile(folder / name, "w") as zf:
            zf.writestr("sub/DischargePoints.csv", "\ufeff" + pd.DataFrame(points).to_csv(index=False, sep=sep))
            zf.writestr(plants_member, pd.DataFrame(plants).to_csv(index=False))

    # the first call (tabs, codes with spaces): A, B; C has no location (0, 0); D inactive (No)
    call("old.zip", {"uwwCode": [" A ", "B", "C", "D"], "dcpCode": ["a1", "b1", "c1", "d1"],
                     "dcpLatitude": ["50.0", "51.0", "0", "52"], "dcpLongitude": ["1.0", "2.0", "0", "3"],
                     "dcpWaterBodyType": ["FW", "CW", "FW", "FW"], "dcpState": ["Yes", "Yes", "Yes", "No"],
                     "dcpIrrigation": [None] * 4},
         {"uwwCode": ["A"], "uwwLatitude": [50.0005], "uwwLongitude": [1.0]}, "UWWTPS.csv", sep="\t")  # fmt: skip
    # the second: B again (not taken), E new, F inactive (0), G state 2 (kept)
    call("new.zip", {"Country Code": ["X"] * 4, "dcpState": ["1", "1", "0", "2"], "uwwCode": ["B", "E", "F", "G"],
                     "dcpCode": ["b_new", "e1", "f1", "g1"], "dcpLatitude": [51.5, 53.0, 54.0, 55.0],
                     "dcpLongitude": [2.5, 4.0, 5.0, 6.0], "dcpWaterBodyType": ["FW", "ES", "FW", "LF"],
                     "dcpIrrigation": [None, None, None, "ir"]},
         {"uwwCode": ["E"], "uwwLatitude": [53.0], "uwwLongitude": [4.0]}, "UWWTPs.csv")  # fmt: skip
    with zipfile.ZipFile(folder / "broken.zip", "w") as zf:
        zf.writestr("Agglomerations.csv", "aggCode\nX\n")
    out, lines = dv.load_uwwtd(cfg)
    assert out["outfall"].tolist() == ["a1", "b1", "e1", "g1"]  # C no location, D and F inactive, B from the first
    assert out["key"].tolist() == ["A", "B", "E", "G"] and out["input"].tolist() == ["old.zip"] * 2 + ["new.zip"] * 2
    assert (
        out.loc[out["key"] == "A", "plant_lat"].item() == 50.0005 and out.loc[out["key"] == "E", "kind"].item() == "ES"
    )
    assert out[dv.USE].tolist() == ["", "", "", "IR"]  # G on land, its effluent used for irrigation
    status = {line["input"]: line["status"] for line in lines}
    assert (
        status["old.zip"] == "used (1 inactive points left out)"
        and status["new.zip"] == "used (1 inactive points left out)"
    )
    assert status["gone.zip"].startswith("not downloaded")
    assert (
        status["broken.zip"].startswith("unreadable: KeyError") and "has no DischargePoints.csv" in status["broken.zip"]
    )


def test_fetch_gives_up_on_a_host_that_does_not_answer_and_goes_on(tmp_path, monkeypatch):
    import requests

    from wwtp.pop_validation_scripts import national_data

    cfg = load_config("discharge_validation")
    cfg["sources"] = {"eea_uwwtd": {"required": False, "peek": False, "files": {
        "a.csv": {"kind": "http", "url": "https://down.example/a.csv"},
        "b.csv": {"kind": "http", "url": "https://up.example/b.csv"}}}}  # fmt: skip
    cfg["paths"] = {**cfg["paths"], "validation_dir": str(tmp_path)}
    timeouts = []

    class Response:
        url, headers = "https://up.example/b.csv", {"content-type": "text/csv"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"uwwCode,dcpCode\n"

    class Session:
        headers = {}

        def get(self, url, timeout, stream):
            timeouts.append(timeout)
            if "down" in url:
                raise requests.exceptions.ConnectTimeout("no answer")
            return Response()

    monkeypatch.setattr(national_data, "requests_session_with_retries", lambda: Session())
    records = dv.fetch(cfg)
    assert "ConnectTimeout" in records["eea_uwwtd/a.csv"]["error"] and not (tmp_path / "eea_uwwtd" / "a.csv").exists()
    assert records["eea_uwwtd/b.csv"]["bytes"] > 0
    assert timeouts == [(cfg["connect_timeout_seconds"], cfg["request_timeout_seconds"])] * 2
