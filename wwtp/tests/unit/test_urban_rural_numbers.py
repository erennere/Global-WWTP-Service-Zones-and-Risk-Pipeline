"""Numbers of the Methods text on the urban and rural people."""

import pandas as pd
import pytest

from wwtp.figures_scripts import urban_rural_numbers as un


def _tables():
    shares = lambda urban, rural: pd.DataFrame({  # noqa: E731
        "iso2": ["MX", "TR", "NA"], "status": ["ok", "ok", "ok"], "has_split": [True, True, False],
        "people": [100.0, 300.0, 50.0],
        "served_urban_share": urban, "served_rural_share": rural, "served_total_share": [0.5, 0.5, 0.5],
        "jmp_urban": [0.6, 0.7, 0.5], "jmp_rural": [0.25, 0.44, 0.5], "jmp_total": [0.5, 0.6, 0.5],
    })  # fmt: skip
    scores = pd.DataFrame({
        "candidate": ["b", "r", "b", "r"], "reference": ["gb", "gb", "gb", "gb"], "group": ["all", "all", "ver", "ver"],
        "n": [10, 10, 9, 9], "class_balanced_error_x": [1.40, 1.39, 9.9, 9.9],
    })  # fmt: skip
    national = pd.DataFrame({
        "candidate": ["b", "r"], "reference": ["jmp", "jmp"], "n_countries": [2, 2],
        "mean_abs_error_pp": [7.0, 3.6], "people_weighted_abs_error_pp": [3.9, 2.5], "bias_pp": [-4.0, -3.4],
        "world_served_share": [0.397, 0.39], "world_ref_share": [0.399, 0.399],
    })  # fmt: skip
    plants = pd.DataFrame({
        "ranking": ["smod"] * 4, "method": ["total", "total", "country_trim", "country_trim"],
        "reference": ["us_sewersheds", "ie_agglomerations"] * 2, "class_balanced_error_x": [1.56, 1.45, 1.49, 1.21],
    })  # fmt: skip
    return {
        "country_radius": pd.DataFrame({
            "iso2": ["MX", "TR", "AM", "NA"], "has_split": [True, True, True, False],
            "r10k_source": ["jmp_urban", "jmp_urban", "rule", "jmp_total"], "r10k_km": [4.8, 8.0, 3.1, 2.0],
        }),  # fmt: skip
        "stand_in_plants": plants,
        "stand_in_summary": pd.DataFrame({"ranking": ["smod", "smod"], "method": ["total", "country_trim"],
                                          "plant_error_x": [1.411, 1.332]}),  # fmt: skip
        "shares_before": shares([0.8, 0.9, 0.5], [0.3, 0.5, 0.5]),
        "shares_release": shares([0.6, 0.7, 0.5], [0.17, 0.30, 0.5]),
        "scores": scores, "national": national, "candidate_before": "b", "candidate_release": "r",
    }


def test_the_numbers_come_from_the_tables_and_the_configuration():
    cfg_ur = {"cap_km": 8.0, "year": 2022, "country_ranking": "smod", "country_method": "country_trim",
              "pipeline_ratio": {"MX": 0.9, "TR": 1.0, "AZ": 0.67}}  # fmt: skip
    voronoi = {"radius_calibration": {"m": {
        "by_connection": {"intercept": 1.077, "slope": 0.212, "spread_slope": 0.22, "max_km": 8.0},
        "rural_fringe_km": {"ZA": 0.62, "US": 2.49, "GB": 7.0},
    }}}  # fmt: skip
    n = un.numbers(cfg_ur, voronoi, "m", _tables())
    assert (n["OwnCountries"], n["OwnUrban"], n["OwnTotal"], n["RuleCountries"], n["OwnAtCap"]) == ("3", "2", "1", "1", "1")
    assert (n["CutCountries"], n["CutMedian"], n["CutMin"], n["CutMax"]) == ("3", "2.5", "0.6", "7.0")
    assert n["RatioCountries"] == "3" and n["RatioMedian"] == "0.90"
    assert n["StandInBefore"] == "1.41" and n["StandInOwnIeAgglomerations"] == "1.21"
    # urban gap of the release: |0.6 - 0.6| and |0.7 - 0.7| (the country without the split is left out)
    assert n["LayerCountries"] == "2" and n["GapUrbanRelease"] == "0.0"
    assert float(n["GapRuralRelease"]) == pytest.approx((8 + 14) / 2, abs=0.05)
    assert n["RuralMx"] == "17" and n["RuralJmpTr"] == "44"
    assert n["PlantGbBefore"] == "1.40" and n["PlantGbRelease"] == "1.39"  # group "all" only
    assert n["ErrJmpRelease"] == "3.6" and n["BiasJmpRelease"] == "$-3.4$" and n["WorldRelease"] == "39.0"


def test_the_macros_are_written_for_latex(tmp_path):
    path = un.write({"Cap": "8", "WorldJmp": "39.9"}, str(tmp_path))
    text = open(path).read()
    assert "\\newcommand{\\urCap}{8}" in text and text.startswith("% generated")
