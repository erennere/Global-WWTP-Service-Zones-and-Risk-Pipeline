"""What `snakemake -n` plans: each target only its part, one-time stages only when named."""

import json
import os
import subprocess
import sys

import pytest

from wwtp import workflow as wf
from wwtp.tests.harness import mock_before_after as harness

pytestmark = [pytest.mark.integration, pytest.mark.slow]
SNAKEFILE = harness.REPO / "workflow" / "Snakefile"
ONE_TIME_RULES = {rule for rules in wf.ONE_TIME_STAGES.values() for rule in rules}


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A data folder with the annotated plants and the download_pop stamp, nothing in between."""
    harness.write_config(harness.REPO, tmp_path / "data", tmp_path / "config.yaml")
    monkeypatch.setenv("WWTP_SERVICE_PIPELINE_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.delenv("WWTP_CONFIG_OVERLAYS", raising=False)
    wf.config.cache_clear()
    for path in (
        wf.config("create_voronoi")["paths"]["annotated_all_filepath"],
        wf.stamp("download_pop"),
        wf.config("sweep_validation")["paths"]["eu_ref_filepath"],  # pipeline input of the sweep validation
        wf.config("discharge")["paths"]["rivers"],  # pipeline input of the discharge columns and their validation
        wf.config("river_flow")["paths"]["watergap3"],  # copied by hand: input of the discharge validation
        wf.config("osm_canals")["paths"]["canals"],  # downloaded once (osm_canals): input of the outfall columns
        wf.config("osm_canals")["paths"]["canals_info"],
    ):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    yield tmp_path
    wf.config.cache_clear()


def _plan(work, *args):
    result = subprocess.run(
        [sys.executable, "-m", "snakemake", "-s", str(SNAKEFILE), "-n", "-c", "1", *args],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=600,
    )
    jobs = set()
    in_stats = False
    for line in result.stdout.splitlines():
        if line.startswith("job "):
            in_stats = True
        elif in_stats and line.startswith("total"):
            break
        elif in_stats and line.split() and not line.startswith("-"):
            jobs.add(line.split()[0])
    return result, jobs


def _kind(job):
    """Rule name without the variant tag or basin level: create_voronoi__v2_lvl6_..._a1 -> create_voronoi."""
    return job.split("__")[0].split("_lvl")[0]


RISK = {
    "create_rasters",
    "find_unserved_pop",
    "find_intersection_river",
    "impact_polygons_pop",
    "find_pop_in_danger_pop",
}
FIGURES = {
    "piechart_figure",
    "piechart_interactive",
    "sizes_interactive_map",
    "composite_area_population_plots",
    "pop_at_risk_figures",
    "interactive_unconnected_industrial_map",
    "figures",
}
INDUSTRIAL = {"find_unconnected_industrial_areas", "download_and_vectorize"}  # configured variant only
COMPARISONS = {"verification_script", "hw_comparison", "eu_comparison"}
SWEEP = {"national_data_fetch", "sweep_validation_references", "sweep_validation", "sweep_layers", "sweep"}
CALIBRATION = {
    "national_data_fetch",
    "national_registers",
    "connection_radius_references",
    "connection_radius_curves",
    "connection_radius_calibrate",
    "connection_radius_plant_check",
    "calibration_results",
}


def test_snakemake_alone_runs_nothing(work):
    result, jobs = _plan(work)
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"help"}


@pytest.mark.parametrize(
    "target, wanted, unwanted",
    [
        ("service_areas", {"create_voronoi", "add_pop"} | COMPARISONS, RISK | INDUSTRIAL | FIGURES | SWEEP),
        ("risk", RISK | INDUSTRIAL, COMPARISONS | FIGURES | SWEEP | {"find_diff_pop"}),
        ("analysis", RISK | INDUSTRIAL | COMPARISONS, FIGURES | SWEEP | {"find_diff_pop"}),
        ("diff_pop", {"find_diff_pop"}, RISK | INDUSTRIAL | FIGURES | SWEEP),  # on demand only (Eren, 24 Nov 2026)
        ("figures", FIGURES | RISK, SWEEP | {"hw_comparison", "eu_comparison", "find_diff_pop"}),
        (
            "sweep",
            SWEEP - {"sweep_layers"},
            FIGURES | RISK | INDUSTRIAL | {"hw_comparison", "eu_comparison", "find_diff_pop"},
        ),
        ("all", FIGURES | RISK | (SWEEP - {"sweep_layers", "sweep"}), set()),  # target rules are not jobs here
        (
            "calibration",  # comes before any sweep: no service areas, no population layers
            CALIBRATION,
            FIGURES | RISK | INDUSTRIAL | COMPARISONS | (SWEEP - CALIBRATION) | {"create_voronoi", "add_pop"},
        ),
        (
            "connection_radius",
            CALIBRATION - {"national_registers", "calibration_results"},  # the fetch: SDG 6.3.1, polygons
            SWEEP - {"national_data_fetch"},
        ),
        (  # the real outfalls downloaded by a local rule of their own, not national_data's
            "discharge_validation",
            {"discharge_truth", "discharge_validation", "hydrography90m", "hydrosheds", "release_export"},
            SWEEP | FIGURES | {"national_data_fetch"},
        ),
    ],
)
def test_each_target_plans_only_its_part(work, target, wanted, unwanted):
    result, jobs = _plan(work, target)
    assert result.returncode == 0, result.stderr[-2000:]
    kinds = {_kind(job) for job in jobs}
    assert wanted <= kinds, wanted - kinds
    assert not kinds & unwanted, kinds & unwanted
    assert not kinds & ONE_TIME_RULES


def test_a_new_plant_size_reruns_the_sized_service_areas_and_the_curves(work):
    """Sizes are rule params: variants that use a plant size and the calibration curves carry them."""
    assert wf.sizing_params(wf.default_variant()).keys() == {"sizes", "radius"}
    rigid = [v for v in wf.sweep_variants() if not v.dynamic_buffering]
    assert {tuple(wf.sizing_params(v)) for v in rigid if v.weight_method == "size"} == {("sizes",)}
    assert {tuple(wf.sizing_params(v)) for v in rigid if v.weight_method != "size"} == {()}
    # the per-country radius and the rural cut only enter where set: the other variants' params stay as they were
    released = [v for v in wf.size_measure_variants() if v.size_measure == "combined_25_spread"][0]
    assert set(json.loads(wf.sizing_params(released)["radius"])) == {
        "exponent", "r10k", "by_connection", "connected_share", "settled_area"
    }
    ur = [v for v in wf.size_measure_variants() if v.size_measure == "combined_25_ur"][0]
    assert {"by_country", "rural_fringe_km", "connection"} <= set(json.loads(wf.sizing_params(ur)["radius"]))
    assert wf.rural_keep_inputs(ur) == [wf.config("create_voronoi", ur)["paths"]["rural_keep"], wf.stamp("hydrosheds_dem")]
    assert wf.rural_keep_inputs(released) == [] and wf.rural_keep_inputs(wf.default_variant()) == []
    before = wf.settings_params("connection_radius", "footprint_to_people", "year")
    assert before == wf.settings_params("connection_radius", "footprint_to_people", "year")
    assert before != wf.settings_params("connection_radius", "year")


def test_a_run_starts_after_the_one_time_stages(work):
    """The annotation intermediates (OSM layers, image stamps) are missing, yet nothing of the chain is planned."""
    result, jobs = _plan(work, "analysis")
    assert result.returncode == 0, result.stderr[-2000:]
    assert any(job.startswith("create_voronoi__") for job in jobs)
    assert not jobs & ONE_TIME_RULES


def test_forcing_a_one_time_stage_needs_it_named(work):
    result, _ = _plan(work, "analysis", "-R", "annotation_grids")
    assert result.returncode != 0 and "No rule to produce annotation_grids" in result.stdout + result.stderr


def test_a_missing_stamp_stops_the_plan_until_its_stage_is_named(work):
    os.remove(wf.stamp("download_pop"))
    result, _ = _plan(work, "analysis")
    assert result.returncode != 0 and "download_pop.done" in result.stdout + result.stderr
    result, jobs = _plan(work, "analysis", "--config", "run_once=download_pop")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "download_pop" in jobs and not jobs & (ONE_TIME_RULES - {"download_pop"})


def test_the_sweep_makes_approach0_once_per_weighting_and_extent(work):
    result, jobs = _plan(work, "sweep")
    assert result.returncode == 0, result.stderr[-2000:]
    voronoi_a0 = {job for job in jobs if job.startswith("create_voronoi__") and job.endswith("__a0")}
    assert voronoi_a0 and all("_lvl6_" in job for job in voronoi_a0)
    # The scoring reads the population layers; a shared service-area file is linked only when asked for.
    shared = {job for job in jobs if job.startswith("share_approach0_pop__")}
    assert shared and all("_lvl6_" not in job for job in shared)


def test_annotation_context_then_overlay(work):
    """Without images: OSM planet, tiles + OSM and the merged layers; the overlay waits for ref.geojson,
    not for the merged layers (it reads each tile's OSM files)."""
    points = wf.annotation_points()
    os.makedirs(os.path.dirname(points), exist_ok=True)
    open(points, "a").close()
    result, jobs = _plan(work, "annotation_context", "--config", "run_once=annotation_context")
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"osm_planet", "annotation_grids", "wastewater_join", "annotation_context"}

    for path in (wf.annotation_grid(), wf.annotation_stamp("osm_extract")):  # tiles done, no merged layers
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    result, _ = _plan(work, "annotation_overlay", "--config", "run_once=annotation_overlay")
    assert result.returncode != 0 and "ref.geojson" in result.stdout + result.stderr  # no images yet

    for ref in (wf.annotation_images_ref(), wf.config("download_bing_annotate")["paths"]["images_ref_list"]):
        os.makedirs(os.path.dirname(ref), exist_ok=True)
        open(ref, "a").close()  # the images' ref.geojson and the list its idx counts rows of (in git)
    result, jobs = _plan(work, "annotation_overlay", "--config", "run_once=annotation_overlay")
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"download_bing_annotate", "annotation_overlay"}


def test_the_validation_reruns_alone_for_the_watergap3_flows(work):
    """The cluster's state: the release was exported after the WaterGAP 3 file and the real outfalls were there
    (release_export reads both since option 3's columns), the validation ran before; the code asks for
    flows.csv and the Hydrography90m tiles. Under --rerun-triggers mtime the download and the validation run,
    not the export."""
    import hashlib
    import json
    import time

    rx = wf.config("release_export", wf.release_variant())
    sources = wf.config("discharge_validation")["sources"]
    truth = wf.stamp("discharge_truth_" + hashlib.sha1(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:8])
    out = wf.config("discharge_validation")["paths"]["output_dir"]
    for path in [wf.stamp("hydrosheds"), truth]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    os.utime(wf.config("river_flow")["paths"]["watergap3"])
    time.sleep(1.1)
    for path in [rx["paths"]["release_filepath"]] + [f"{out}/{name}.csv" for name in ("summary", "plants", "sources")]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    result, jobs = _plan(work, "discharge_validation", "--rerun-triggers", "mtime")
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"hydrography90m", "discharge_validation"}


def test_the_outfall_goes_into_the_existing_release_after_the_canals_then_the_validation_alone(work):
    """The cluster's state on 3 Dec: the release patched, the validation run, no OSM canals yet. The first command
    downloads the canals and patches the release file in place (outfall_release, named for one run), nothing else:
    the canals are no input of release_export, so their download does not make the release again; the second (the
    release file now newer than the canals) runs the validation alone."""
    import hashlib
    import json
    import time

    rx = wf.config("release_export", wf.release_variant())
    sources = wf.config("discharge_validation")["sources"]
    truth = wf.stamp("discharge_truth_" + hashlib.sha1(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:8])
    out = wf.config("discharge_validation")["paths"]["output_dir"]
    canals = wf.config("osm_canals")["paths"]
    for path in (canals["canals"], canals["canals_info"]):  # not downloaded yet
        os.remove(path)
    for path in [wf.stamp("hydrosheds"), truth]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    os.utime(wf.config("river_flow")["paths"]["watergap3"])
    time.sleep(1.1)
    for path in [rx["paths"]["release_filepath"], wf.stamp("hydrography90m")] + [
        f"{out}/{name}.csv" for name in ("summary", "plants", "sources", "flows")
    ]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    result, jobs = _plan(work, "osm_canals", "outfall_release", "--rerun-triggers", "mtime", "--config",
                         "run_once=outfall_release")  # fmt: skip
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"osm_canals", "outfall_release"}

    for path in (canals["canals"], canals["canals_info"]):  # the canals downloaded ...
        open(path, "a").close()
    time.sleep(1.1)
    os.utime(rx["paths"]["release_filepath"])  # ... then the release file patched
    result, jobs = _plan(work, "discharge_validation", "--rerun-triggers", "mtime")
    assert result.returncode == 0, result.stderr[-2000:]
    # canal_check.csv and destination_check.csv are new; the tiles' local rule follows the patched release file
    # (tiles already there are kept): not the export
    assert jobs == {"hydrography90m", "discharge_validation"}


def test_the_release_is_exported_again_once_its_new_inputs_are_newer(work):
    """The cluster's state on 3 Dec: the release from before option 3's columns, the WaterGAP 3 file and the real
    outfalls copied in after it. release_export now reads them: under --rerun-triggers mtime it runs again (with
    the new columns), and what reads the release after it."""
    import hashlib
    import json
    import time

    rx = wf.config("release_export", wf.release_variant())
    sources = wf.config("discharge_validation")["sources"]
    truth = wf.stamp("discharge_truth_" + hashlib.sha1(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:8])
    for path in [rx["paths"]["release_filepath"], wf.stamp("hydrosheds")]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    time.sleep(1.1)
    for path in [truth, wf.stamp("hydrography90m")]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    os.utime(wf.config("river_flow")["paths"]["watergap3"])
    result, jobs = _plan(work, "release_export", "--rerun-triggers", "mtime")
    assert result.returncode == 0, result.stderr[-2000:]
    assert any(job.startswith("release_export") for job in jobs)


def _cluster_on_4_dec(work):
    """The cluster's state on 4 Dec 2026: the release patched by outfall_release (p103), then the Hydrography90m tiles'
    local rule and the validation with all its outputs."""
    import hashlib
    import json
    import time

    rx = wf.config("release_export", wf.release_variant())
    sources = wf.config("discharge_validation")["sources"]
    truth = wf.stamp("discharge_truth_" + hashlib.sha1(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:8])
    out = wf.config("discharge_validation")["paths"]["output_dir"]
    for path in [wf.stamp("hydrosheds"), truth]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    os.utime(wf.config("river_flow")["paths"]["watergap3"])
    for path in (wf.config("osm_canals")["paths"]["canals"], wf.config("osm_canals")["paths"]["canals_info"]):
        os.utime(path)
    time.sleep(1.1)
    for path in [rx["paths"]["release_filepath"], wf.stamp("outfall_release")]:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "a").close()
    time.sleep(1.1)
    open(wf.stamp("hydrography90m"), "a").close()
    time.sleep(1.1)
    for name in ("summary", "plants", "sources", "flows", "canal_check", "destination_check"):
        os.makedirs(out, exist_ok=True)
        open(f"{out}/{name}.csv", "a").close()
    return rx


def test_the_outfall_check_by_plant_size_runs_alone_after_the_validation(work):
    _cluster_on_4_dec(work)
    result, jobs = _plan(work, "outfall_area_check", "--rerun-triggers", "mtime")
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"outfall_area_check"}


def test_the_dilution_outfall_goes_into_the_release_alone(work):
    """From the state of 4 Dec: outfall_release forced (its stamp is newer than its inputs) patches the release
    alone."""
    _cluster_on_4_dec(work)
    result, jobs = _plan(work, "outfall_release", "--rerun-triggers", "mtime", "--forcerun", "outfall_release",
                         "--config", "run_once=outfall_release")  # fmt: skip
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"outfall_release"}


def test_after_the_patched_release_the_check_takes_the_validation_with_it(work):
    """The release patched after the validation: the check by plant size takes the tiles' local rule and the
    validation with it, not the export."""
    import time

    rx = _cluster_on_4_dec(work)
    time.sleep(1.1)
    os.utime(rx["paths"]["release_filepath"])
    result, jobs = _plan(work, "outfall_area_check", "--rerun-triggers", "mtime")
    assert result.returncode == 0, result.stderr[-2000:]
    assert jobs == {"hydrography90m", "discharge_validation", "outfall_area_check"}


def test_the_layer_with_the_rural_cut_waits_for_its_near_town_land(work):
    """size_measure_validation makes every size-measure layer; the one with the rural cut (combined_25_ur) only
    after urban_rural masks."""
    result, jobs = _plan(work, "size_measure_validation")
    assert result.returncode == 0, result.stderr[-2000:]
    kinds = {_kind(job) for job in jobs}
    assert {"urban_rural_masks", "size_measure_validation", "sweep_validation_references", "add_pop"} <= kinds
    assert any(job.startswith("create_voronoi__") and "cb25ur" in job for job in jobs)
    assert not kinds & (RISK | FIGURES | {"sweep_validation", "urban_rural_histograms"})
    result, jobs = _plan(work, "size_measure_layers", "--forceall", "--dag")
    assert result.returncode == 0, result.stderr[-2000:]
    edges = [line for line in result.stdout.splitlines() if "->" in line]
    labels = dict(
        (line.split("[")[0].strip(), line.split('label = "')[1].split('"')[0])
        for line in result.stdout.splitlines()
        if 'label = "' in line
    )
    masks = {k for k, v in labels.items() if v == "urban_rural_masks"}
    cut = {k for k, v in labels.items() if v.startswith("create_voronoi__") and "cb25ur" in v}
    assert masks and cut and any(line.split("->")[0].strip() in masks and line.split("->")[1].strip().rstrip(";") in cut for line in edges)


def test_the_joined_layer_waits_for_the_dem_and_the_others_do_not(work):
    """combined_25_ur joins its pieces along the terrain: its service areas after the DEM download
    (hydrosheds_dem), the other size measures' without it."""
    result, jobs = _plan(work, "size_measure_layers")
    assert result.returncode == 0, result.stderr[-2000:]
    assert "hydrosheds_dem" in jobs and "hydrosheds" not in jobs
    result, jobs = _plan(work, "size_measure_layers", "--forceall", "--dag")
    assert result.returncode == 0, result.stderr[-2000:]
    labels = dict(
        (line.split("[")[0].strip(), line.split('label = "')[1].split('"')[0])
        for line in result.stdout.splitlines()
        if 'label = "' in line
    )
    edges = [(a.strip(), b.strip().rstrip(";")) for a, b in
             (line.split("->") for line in result.stdout.splitlines() if "->" in line)]  # fmt: skip
    after_dem = {labels[b] for a, b in edges if labels.get(a) == "hydrosheds_dem"}
    assert after_dem and all(v.startswith("create_voronoi__") and "cb25ur" in v for v in after_dem)


def test_the_urban_and_rural_shares_of_the_real_layers_are_measured_after_their_service_areas(work):
    result, jobs = _plan(work, "urban_rural_layer_shares")
    assert result.returncode == 0, result.stderr[-2000:]
    shares = sorted(job for job in jobs if job.startswith("urban_rural_layer_shares__"))
    assert len(shares) == 2 and any("cb25ur" in job for job in shares) and any("cb25s_" in job for job in shares)
    assert any(job.startswith("create_voronoi__") and "cb25ur" in job for job in jobs)
    assert not any(job.startswith("add_pop__") for job in jobs)  # the service areas are enough
