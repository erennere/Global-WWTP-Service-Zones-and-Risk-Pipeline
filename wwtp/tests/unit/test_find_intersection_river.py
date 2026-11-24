"""Tests for find_intersection_river (moved from the coverage-campaign files)."""

import os
import sys
import geopandas as gpd
import pytest
from shapely.geometry import LineString, box
from wwtp.pop_at_risk_river_calculations import find_intersection_river as fir

pytestmark = pytest.mark.unit


def test_find_intersection_river_branch_helpers_and_empty_paths(monkeypatch):
    graph = {1: 2, 2: 0, 3: 4, 4: 0}
    assert fir.find_intersection_id(1, 3, graph) is None
    assert fir.find_common_intersection([1, 3], graph) is None

    empty_poly = gpd.GeoDataFrame({"river_list": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")
    rivers = gpd.GeoDataFrame({"HYRIV_ID": [], "NEXT_DOWN": [], "geometry": []}, geometry="geometry", crs="EPSG:4326")
    out = fir.assign_river_juncture(empty_poly.copy(), rivers)
    assert "NXT_DIS" in out.columns


def test_find_intersection_orchestration_and_main_smoke(monkeypatch, tmp_path):
    class _Future:
        def __init__(self, value=None, err=None):
            self._value = value
            self._err = err

        def result(self):
            if self._err is not None:
                raise self._err
            return self._value

    class _Exec:
        def __init__(self, max_workers=None):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, *args, **kwargs):
            try:
                return _Future(value=fn(*args, **kwargs))
            except Exception as e:
                return _Future(err=e)

    polygons = gpd.GeoDataFrame(
        {"HYBAS_ID": [1], "geometry": [box(0, 0, 1, 1)]},
        geometry="geometry",
        crs="EPSG:4326",
    )
    rivers = gpd.GeoDataFrame(
        {
            "HYRIV_ID": [10],
            "NEXT_DOWN": [0],
            "MAIN_RIV": [100],
            "HYBAS_ID": [1],
            "geometry": [LineString([(0, 0), (1, 1)])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    monkeypatch.setattr(fir, "estimate_utm_epsg_for_geom", lambda geom: 3857)
    monkeypatch.setattr(fir, "ProcessPoolExecutor", _Exec)
    monkeypatch.setattr(fir, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(fir, "tqdm", lambda iterable, **kwargs: iterable)
    monkeypatch.setattr(
        fir,
        "optimize_river_lookup",
        lambda *args, **kwargs: gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326"),
    )

    out = fir.orchestrate_settlement_river_intersections(polygons.copy(), rivers.copy(), x_distance=1000, max_workers=1)
    assert "river_list" in out.columns
    assert out["river_list"].iloc[0] == []

    # Main smoke path
    cfg = {
        "x_distance": 5000,
        "basin_column_name": "HYBAS_ID",
        "paths": {
            "non_served_above_threshold_outpath": str(tmp_path / "poly.gpkg"),
            "rivershed_output_path": str(tmp_path / "rivers.gpkg"),
            "non_served_nxt_river_outpath": str(tmp_path / "out.gpkg"),
        },
    }
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(fir, "parse_config_overrides", lambda *a, **k: {})
    monkeypatch.setattr(fir, "load_config", lambda **kwargs: cfg)

    def _read_file(path, columns=None, **kwargs):
        if str(path).endswith("poly.gpkg"):
            return gpd.GeoDataFrame(
                {"HYBAS_ID": [1], "geometry": [box(0, 0, 1, 1)]},
                geometry="geometry",
                crs="EPSG:4326",
            )
        return gpd.GeoDataFrame(
            {
                "HYRIV_ID": [10],
                "NEXT_DOWN": [0],
                "MAIN_RIV": [100],
                "HYBAS_ID": [1],
                "geometry": [LineString([(0, 0), (1, 1)])],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

    monkeypatch.setattr(fir.gpd, "read_file", _read_file)
    monkeypatch.setattr(
        fir,
        "orchestrate_settlement_river_intersections",
        lambda p, r, x_distance, max_workers=1: p.assign(river_list=[[10]]),
    )
    monkeypatch.setattr(fir, "assign_main_riv", lambda p, r: p.assign(MAIN_RIV=[100]))
    monkeypatch.setattr(fir, "orchestrate_river_assignment", lambda p, r, max_workers=1: p.assign(NXT_DIS=[10]))
    monkeypatch.setattr("wwtp.utils.ensure_output_dir_for_file", lambda path: None)
    monkeypatch.setattr(gpd.GeoDataFrame, "to_file", lambda self, path, driver="GPKG", index=False: None)
    monkeypatch.setattr(sys, "argv", ["prog"])

    fir.main()


def test_find_intersection_main_raises_when_missing_crs(monkeypatch, tmp_path):
    cfg = {
        "x_distance": 5000,
        "basin_column_name": "HYBAS_ID",
        "paths": {
            "non_served_above_threshold_outpath": str(tmp_path / "poly.gpkg"),
            "rivershed_output_path": str(tmp_path / "rivers.gpkg"),
            "non_served_nxt_river_outpath": str(tmp_path / "out.gpkg"),
        },
    }
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(fir, "parse_config_overrides", lambda *a, **k: {})
    monkeypatch.setattr(fir, "load_config", lambda **kwargs: cfg)

    no_crs_poly = gpd.GeoDataFrame({"HYBAS_ID": [1], "geometry": [box(0, 0, 1, 1)]}, geometry="geometry")
    ok_rivers = gpd.GeoDataFrame(
        {
            "HYRIV_ID": [1],
            "NEXT_DOWN": [0],
            "MAIN_RIV": [1],
            "HYBAS_ID": [1],
            "geometry": [LineString([(0, 0), (1, 1)])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    monkeypatch.setattr(
        fir.gpd,
        "read_file",
        lambda path, columns=None, **kwargs: (
            no_crs_poly.copy() if str(path).endswith("poly.gpkg") else ok_rivers.copy()
        ),
    )
    monkeypatch.setattr(sys, "argv", ["prog", "--max-workers", "4"])

    with pytest.raises(ValueError):
        fir.main()


def test_find_intersection_main_rejects_non_positive_workers(monkeypatch, tmp_path):
    cfg = {
        "x_distance": 5000,
        "basin_column_name": "HYBAS_ID",
        "paths": {
            "non_served_above_threshold_outpath": str(tmp_path / "poly.gpkg"),
            "rivershed_output_path": str(tmp_path / "rivers.gpkg"),
            "non_served_nxt_river_outpath": str(tmp_path / "out.gpkg"),
        },
    }
    monkeypatch.setattr(os, "chdir", lambda path: None)
    monkeypatch.setattr(fir, "parse_config_overrides", lambda *a, **k: {})
    monkeypatch.setattr(fir, "load_config", lambda **kwargs: cfg)
    monkeypatch.setattr(sys, "argv", ["prog", "--max-workers", "0"])
    monkeypatch.setattr(
        fir.gpd,
        "read_file",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("read_file should not be called for invalid workers")
        ),
    )

    with pytest.raises(ValueError, match="max_workers"):
        fir.main()


class _InlineFuture:
    def __init__(self, fn, args):
        self._fn, self._args = fn, args

    def result(self):
        return self._fn(*self._args)


class _InlineExec:
    """Process pool stand-in: runs each task when its result is asked for."""

    def __init__(self, max_workers=None):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args):
        return _InlineFuture(fn, args)


def _inline_pool(monkeypatch):
    monkeypatch.setattr(fir, "ProcessPoolExecutor", _InlineExec)
    monkeypatch.setattr(fir, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(fir, "tqdm", lambda iterable, **kwargs: iterable)


def test_run_tasks_retries_failed_tasks_and_keeps_all_results(monkeypatch):
    """A broken pool (24 Nov 2026: 5 UTM zones) is retried, not dropped."""
    _inline_pool(monkeypatch)
    calls = {}

    def flaky(x):
        calls[x] = calls.get(x, 0) + 1
        if x == 2 and calls[x] == 1:
            raise RuntimeError("A process in the process pool was terminated abruptly")
        return x * 10

    assert fir._run_tasks(flaky, {k: (k,) for k in (1, 2, 3)}, 4, "t") == {1: 10, 2: 20, 3: 30}
    assert calls[2] == 2


def test_run_tasks_raises_when_a_task_keeps_failing(monkeypatch):
    _inline_pool(monkeypatch)

    def always(x):
        raise MemoryError("worker killed")

    with pytest.raises(RuntimeError, match="failed three times"):
        fir._run_tasks(always, {"32644#0": (1,)}, 4, "River lookup")


def test_lookup_tasks_keep_basins_whole_and_bring_only_their_rivers():
    polygons = gpd.GeoDataFrame(
        {"HYBAS_ID": [1, 1, 2, 3, 3], "utm": [32632, 32632, 32632, 32632, 32633], "geometry": [box(0, 0, 1, 1)] * 5},
        crs="EPSG:4326",
    )
    rivers = gpd.GeoDataFrame(
        {"HYBAS_ID": [1, 2, 3, 9], "HYRIV_ID": [10, 20, 30, 90], "geometry": [LineString([(0, 0), (1, 1)])] * 4},
        crs="EPSG:4326",
    )
    tasks = fir._lookup_tasks(polygons, rivers, task_polygons=2)
    assert sorted(sorted(t[0]) for t in tasks) == [[0, 1], [2, 3], [4]]
    by_labels = {tuple(sorted(t[0])): (sorted(rivers.iloc[t[1]]["HYRIV_ID"]), t[2]) for t in tasks}
    assert by_labels[(0, 1)] == ([10], 32632)
    assert by_labels[(2, 3)] == ([20, 30], 32632)
    assert by_labels[(4,)] == ([30], 32633)


def test_optimize_river_lookup_uses_distance_and_same_basin():
    # 0.001 deg ~ 111 m at the equator
    polygons = gpd.GeoDataFrame({"HYBAS_ID": [1, 2], "geometry": [box(0, 0, 0.01, 0.01), box(0.05, 0, 0.06, 0.01)]},
                                crs="EPSG:4326", index=[7, 8])
    rivers = gpd.GeoDataFrame(
        {
            "HYBAS_ID": [1, 1, 2, 1],
            "HYRIV_ID": [10, 11, 20, 12],
            "geometry": [
                LineString([(0.0105, 0), (0.0105, 0.01)]),  # ~55 m from polygon 7
                LineString([(0.02, 0), (0.02, 0.01)]),  # ~1.1 km from polygon 7
                LineString([(0.0105, 0), (0.0105, 0.01)]),  # near 7 but basin 2
                LineString([(0.0605, 0), (0.0605, 0.01)]),  # near 8 but basin 1
            ],
        },
        crs="EPSG:4326",
    )
    out = fir.optimize_river_lookup(polygons, rivers, 500, 32631)
    assert list(out.index) == [7, 8]
    assert out.crs == polygons.crs
    assert out.loc[7, "river_list"] == [10]
    assert out.loc[8, "river_list"] == []
    wide = fir.optimize_river_lookup(polygons, rivers, 2000, 32631)
    assert sorted(wide.loc[7, "river_list"]) == [10, 11]


def test_orchestrators_return_every_polygon_in_input_order(monkeypatch):
    _inline_pool(monkeypatch)
    polygons = gpd.GeoDataFrame(
        {"HYBAS_ID": [2, 1, 2], "utm": [32631] * 3,
         "geometry": [box(0.05, 0, 0.06, 0.01), box(0, 0, 0.01, 0.01), box(0.2, 0, 0.21, 0.01)]},
        crs="EPSG:4326", index=[5, 3, 9],
    )
    rivers = gpd.GeoDataFrame(
        {"HYBAS_ID": [1, 2, 2], "HYRIV_ID": [10, 20, 21], "NEXT_DOWN": [20, 21, 0], "MAIN_RIV": [21, 21, 21],
         "geometry": [LineString([(0.0105, 0), (0.0105, 0.01)]), LineString([(0.0605, 0), (0.0605, 0.01)]),
                      LineString([(0.5, 0), (0.5, 0.01)])]},
        crs="EPSG:4326",
    )
    out = fir.orchestrate_settlement_river_intersections(polygons, rivers, x_distance=500, max_workers=2)
    assert list(out["HYBAS_ID"]) == [2, 1, 2]
    assert list(out["river_list"]) == [[20], [10], []]
    out["MAIN_RIV"] = [21, 21, None]
    nxt = fir.orchestrate_river_assignment(out, rivers, max_workers=2)
    # a single river is its own juncture; impact_polygons_pop drops NaN and casts to int
    assert nxt["NXT_DIS"].iloc[:2].tolist() == [20, 10]
    assert nxt["NXT_DIS"].isna().iloc[2]
