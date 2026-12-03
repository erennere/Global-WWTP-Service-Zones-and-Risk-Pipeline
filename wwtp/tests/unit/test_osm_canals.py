"""OpenStreetMap canals and drains (wwtp.data_merge.osm_canals): the planet filtered and exported, distances."""

import json
import shutil
import subprocess

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
from shapely.geometry import LineString

from wwtp.annotation_scripts import osm_planet
from wwtp.data_merge import osm_canals as oc
from wwtp.starter import load_config

pytestmark = pytest.mark.unit

# A tiny planet: a canal and a drain (ways), a river (not taken), a canal basin mapped as a closed way with
# water=canal and a multipolygon relation with water=canal whose member way has no tags
PLANET_XML = """<?xml version='1.0' encoding='UTF-8'?>
<osm version="0.6" generator="test">
  <node id="1" lat="49.0" lon="8.0" version="1"/>
  <node id="2" lat="49.0" lon="8.01" version="1"/>
  <node id="3" lat="49.01" lon="8.01" version="1"/>
  <node id="4" lat="49.01" lon="8.0" version="1"/>
  <node id="5" lat="49.02" lon="8.0" version="1"/>
  <node id="6" lat="49.02" lon="8.02" version="1"/>
  <node id="7" lat="49.03" lon="8.0" version="1"/>
  <node id="8" lat="49.03" lon="8.02" version="1"/>
  <way id="10" version="1"><nd ref="1"/><nd ref="2"/><tag k="waterway" v="canal"/><tag k="name" v="Kanal"/></way>
  <way id="11" version="1"><nd ref="5"/><nd ref="6"/><tag k="waterway" v="drain"/></way>
  <way id="12" version="1"><nd ref="7"/><nd ref="8"/><tag k="waterway" v="river"/></way>
  <way id="13" version="1"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/>
    <tag k="natural" v="water"/><tag k="water" v="canal"/></way>
  <way id="14" version="1"><nd ref="5"/><nd ref="6"/><nd ref="8"/><nd ref="7"/><nd ref="5"/></way>
  <relation id="20" version="1"><member type="way" ref="14" role="outer"/><tag k="type" v="multipolygon"/>
    <tag k="natural" v="water"/><tag k="water" v="canal"/></relation>
</osm>
"""


def settings(tmp_path, **values):
    cfg = load_config("osm_canals")
    cfg.update(values)
    folder = tmp_path / "osm_canals"
    cfg["paths"] = {**cfg["paths"], "canals_dir": str(folder), "canals": str(folder / "canals.gpkg"),
                    "canals_info": str(folder / "canals_info.json")}  # fmt: skip
    return cfg


def test_the_filter_takes_canal_and_drain_ways_and_canal_areas(tmp_path):
    cfg = settings(tmp_path)
    assert oc.filter_expressions(cfg) == ["w/waterway=canal,drain", "wr/water=canal"]
    assert oc.kind_of({"waterway": "drain"}, cfg) == "drain"
    assert oc.kind_of({"natural": "water", "water": "canal"}, cfg) == "water=canal"
    assert oc.kind_of({"waterway": "river"}, cfg) is None and oc.kind_of({"waterway": "ditch"}, cfg) is None


def test_the_export_is_read_in_chunks_without_untagged_members(tmp_path):
    cfg = settings(tmp_path, chunk_features=2)
    lines = [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[8.0, 49.0], [8.01, 49.0]]},
         "properties": {"@type": "way", "@id": 10, "waterway": "canal", "name": "Kanal"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[8.0, 49.02], [8.02, 49.02]]},
         "properties": {"@type": "way", "@id": 11, "waterway": "drain"}},
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[8.0, 49.03], [8.02, 49.03]]},
         "properties": {"@type": "way", "@id": 14}},  # a relation's member: no kind
        {"type": "Feature", "geometry": {"type": "MultiPolygon", "coordinates": [[[[8.0, 49.0], [8.01, 49.0],
         [8.01, 49.01], [8.0, 49.0]]]]}, "properties": {"@type": "relation", "@id": 20, "water": "canal"}},
    ]  # fmt: skip
    path = tmp_path / "export.geojsonseq"
    path.write_text("".join("\x1e" + json.dumps(line) + "\n" for line in lines))
    parts = list(oc.read_export(path, cfg))
    assert [len(p) for p in parts] == [2, 1]
    both = gpd.pd.concat(parts, ignore_index=True)
    assert both["kind"].tolist() == ["canal", "drain", "water=canal"]
    assert both["osm_id"].tolist() == [10, 11, 20] and both["name"].iloc[0] == "Kanal" and both["name"][1:].isna().all()
    assert both.geometry.geom_type.tolist() == ["LineString", "LineString", "MultiPolygon"]


@pytest.mark.real_atomic_output
@pytest.mark.skipif(shutil.which("osmium") is None, reason="osmium-tool is not on the PATH")
def test_the_planet_is_filtered_exported_and_deleted(tmp_path):
    """With osmium itself (the cluster installs it from conda-forge): a planet already in the folder is used."""
    cfg = settings(tmp_path)
    folder = tmp_path / "osm_canals"
    folder.mkdir()
    xml = tmp_path / "planet.osm"
    xml.write_text(PLANET_XML)
    planet = folder / osm_planet.PLANET
    subprocess.run(["osmium", "cat", "-o", str(planet), str(xml)], check=True)
    (folder / (osm_planet.PLANET + ".json")).write_text(
        json.dumps({"source": "https://example.org/planet", "md5": "x"})
    )
    oc.prepare(cfg, load_config("osm_planet"))
    canals = pyogrio.read_dataframe(cfg["paths"]["canals"], layer=oc.LAYER)
    kinds = sorted(canals["kind"])  # the closed way twice (as a line and as an area); the river left out
    assert kinds == ["canal", "drain", "water=canal", "water=canal", "water=canal"]
    assert ("relation", 20) in set(zip(canals["osm_type"], canals["osm_id"]))
    info = json.loads((folder / "canals_info.json").read_text())
    assert info["source"] == "https://example.org/planet" and info["features"]["water=canal"] == 3
    assert info["filter"] == ["w/waterway=canal,drain", "wr/water=canal"]
    assert not planet.exists() and not (folder / oc.EXPORT).exists()  # keep_planet false
    oc.prepare(cfg, load_config("osm_planet"))  # a second run keeps the file


def test_the_nearest_canal_within_the_search_distance(tmp_path):
    cfg = settings(tmp_path)
    (tmp_path / "osm_canals").mkdir()
    gdf = gpd.GeoDataFrame({"osm_type": ["way", "way"], "osm_id": [1, 2], "kind": ["canal", "drain"],
                            "name": [None, None]},
                           geometry=[LineString([(8.0, 50.0), (8.1, 50.0)]), LineString([(9.0, 50.0), (9.1, 50.0)])],
                           crs=4326)  # fmt: skip
    pyogrio.write_dataframe(gdf, cfg["paths"]["canals"], layer=oc.LAYER, driver="GPKG")
    dlat = 0.001  # 111 m north of the canal (its 7 km long straight segment lies 1 m north of 50°N midway)
    lon = np.array([8.05, 9.05, 8.05, np.nan, 20.0])
    lat = np.array([50.0 + dlat, 50.0 - 2 * dlat, 50.05, np.nan, 50.0])
    out = oc.nearest(lon, lat, 500.0, cfg)
    assert out["m"].iloc[0] == pytest.approx(111.2, abs=2.0) and out["kind"].iloc[0] == "canal"
    assert out["m"].iloc[1] == pytest.approx(222.4, abs=3.0) and out["osm"].iloc[1] == "way/2"
    assert out["m"].iloc[2:].isna().all() and out["kind"].iloc[2:].isna().all()  # 5.6 km away; no point; nothing
