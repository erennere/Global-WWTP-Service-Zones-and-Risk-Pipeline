"""Numbers of the Methods text on the urban and rural people (``paper/methods_calibration.tex``).

Writes ``urban_rural_numbers.tex`` (LaTeX macros ``\\ur...``) to ``calibration_figures.paths.output_dir``,
next to ``calibration_numbers.tex``, from:

- the urban_rural fit (``urban_rural.paths.output_dir``): ``ur_country_radius.csv`` (each country's radius
  and fringe width of the released size measure), ``ur_fit_plants.csv`` and ``ur_fit_plant_summary.csv``
  (the stand-in on the real catchments);
- the urban and rural served shares of the real layers (``layer_shares/<candidate>.csv``);
- the size-measure validation of the real layers (``sweep_validation.paths.output_dir/size_measures``);
- the configuration (``urban_rural``, ``create_voronoi.radius_calibration``, ``release_export``).

The released size measure (``release_export.size_measure``, combined_25_ur) is compared with the one
before it (``urban_rural.released_size_measure``, combined_25_spread).

Snakemake target ``urban_rural_numbers``; ``python -m wwtp.figures_scripts.urban_rural_numbers``.
"""

import argparse
import os

import numpy as np
import pandas as pd

from .. import workflow
from ..starter import load_config
from ..utils import atomic_output

# plant references of the size-measure validation, as the Methods text names them
PLANT_REFERENCES = {"gb": "Gb", "nl": "Nl", "us": "Us", "hw": "Hw", "uwwtd": "Uwwtd"}
NATIONAL_REFERENCES = {"jmp": "Jmp", "eurostat": "Eurostat", "oecd": "Oecd"}
# countries whose rural people stay under JMP's share, named in the text
RURAL_SHORT = ("MX", "TR", "EG", "IT")


def tex_int(value):
    return f"{int(round(float(value))):,}".replace(",", "{,}")


def signed(value, digits=1):
    return f"${float(value):+.{digits}f}$"


def candidate(measure):
    """The size-measure layer of ``measure`` as the validation names it (``<tag>__a<approach>``)."""
    approach = workflow.config("workflow")["size_measure_layers"]["approaches"][0]
    variant = next(v for v in workflow.size_measure_variants() if v.size_measure == measure)
    return f"{variant.tag}__a{approach}"


def gaps(shares):
    """Mean |gap|, people-weighted |gap| and mean gap (pp) of the urban, rural and total served shares."""
    s = shares[(shares["status"] == "ok") & shares["has_split"].astype(bool)]
    out = {"n": len(s)}
    for part in ("urban", "rural", "total"):
        e = (s[f"served_{part}_share"] - s[f"jmp_{part}"]).to_numpy(dtype=float) * 100
        w = s["people"].to_numpy(dtype=float)
        ok = np.isfinite(e)
        out[part] = (float(np.mean(np.abs(e[ok]))), float(np.average(np.abs(e[ok]), weights=w[ok])), float(np.mean(e[ok])))
    return out


def numbers(cfg_ur, voronoi, release_measure, tables):
    radius = tables["country_radius"]
    rc = voronoi["radius_calibration"][release_measure]
    rule = rc["by_connection"]
    own = radius[radius["r10k_source"] != "rule"]
    widths = np.array(sorted((rc.get("rural_fringe_km") or {}).values()), dtype=float)
    ratio = np.array(list((cfg_ur.get("pipeline_ratio") or {}).values()), dtype=float)
    n = {
        "JmpSplit": tex_int(int(radius["has_split"].astype(bool).sum())),
        "JmpCountries": tex_int(len(radius)),
        "OwnCountries": tex_int(len(own)),
        "OwnUrban": tex_int(int((own["r10k_source"] == "jmp_urban").sum())),
        "OwnTotal": tex_int(int((own["r10k_source"] == "jmp_total").sum())),
        "RuleCountries": tex_int(int((radius["r10k_source"] == "rule").sum())),
        "Cap": f"{float(cfg_ur['cap_km']):g}",
        "OwnMin": f"{own['r10k_km'].min():.1f}",
        "OwnMedian": f"{own['r10k_km'].median():.1f}",
        "OwnAtCap": tex_int(int(np.isclose(own["r10k_km"], float(cfg_ur["cap_km"])).sum())),
        "CutCountries": tex_int(len(widths)),
        "CutMedian": f"{np.median(widths):.1f}",
        "CutMin": f"{widths.min():.1f}",
        "CutMax": f"{widths.max():.1f}",
        "ConnectWidth": f"{float(rc.get('connection_width_m') or 0):g}",
        "ConnectUphill": f"{float(rc.get('connection_uphill_m_per_m') or 0):g}",
        "ConnectMergeKm": f"{2 * float(rc.get('connection_merge_m') or 0) / 1000:g}",
        "RatioCountries": tex_int(len(ratio)),
        "RatioMedian": f"{np.median(ratio):.2f}",
        "RatioLow": f"{float(np.quantile(ratio, 0.1)):.2f}",
        "RuleA": f"{float(rule['intercept']):.3f}",
        "RuleB": f"{float(rule['slope']):.3f}",
        "RuleC": f"{float(rule.get('spread_slope') or 0):.3f}",
        "RuleCap": f"{float(rule['max_km']):g}",
        "Year": str(cfg_ur["year"]),
        "CellKm": "1",
        "SmodRelease": "R2023A",
        "SmodEpoch": "2020",
    }
    # the stand-in on the real catchments (smod ranking): the rule of the size measure before against the
    # per-country radius with the rural cut
    plants = tables["stand_in_plants"]
    plants = plants[plants["ranking"] == cfg_ur["country_ranking"]]
    summary = tables["stand_in_summary"]
    summary = summary[summary["ranking"] == cfg_ur["country_ranking"]].set_index("method")
    for method, label in (("total", "Before"), (cfg_ur["country_method"], "Own")):
        rows = plants[plants["method"] == method]
        n[f"StandIn{label}"] = f"{float(summary.loc[method, 'plant_error_x']):.2f}"
        for r in rows.itertuples():
            n[f"StandIn{label}{r.reference.title().replace('_', '')}"] = f"{r.class_balanced_error_x:.2f}"
    # urban and rural served shares of the real layers
    for key, label in (("before", "Before"), ("release", "Release")):
        g = gaps(tables[f"shares_{key}"])
        n["LayerCountries"] = tex_int(g["n"])
        for part in ("urban", "rural", "total"):
            mean_abs, weighted, bias = g[part]
            name = part.title()
            n[f"Gap{name}{label}"] = f"{mean_abs:.1f}"
            n[f"GapWeighted{name}{label}"] = f"{weighted:.1f}"
            n[f"Bias{name}{label}"] = signed(bias)
    release = tables["shares_release"].set_index("iso2")
    for iso2 in RURAL_SHORT:
        if iso2 in release.index:
            n[f"Rural{iso2.title()}"] = f"{release.loc[iso2, 'served_rural_share'] * 100:.0f}"
            n[f"RuralJmp{iso2.title()}"] = f"{release.loc[iso2, 'jmp_rural'] * 100:.0f}"
    # the size-measure validation of the real layers
    scores, national = tables["scores"], tables["national"]
    for key, label in (("before", "Before"), ("release", "Release")):
        cand = tables[f"candidate_{key}"]
        s = scores[(scores["candidate"] == cand) & (scores["group"] == "all")].set_index("reference")
        for ref, name in PLANT_REFERENCES.items():
            if ref in s.index:
                n[f"Plant{name}{label}"] = f"{float(s.loc[ref, 'class_balanced_error_x']):.2f}"
                n[f"PlantN{name}"] = tex_int(s.loc[ref, "n"])
        nat = national[national["candidate"] == cand].set_index("reference")
        for ref, name in NATIONAL_REFERENCES.items():
            if ref in nat.index:
                r = nat.loc[ref]
                n[f"Err{name}{label}"] = f"{float(r['mean_abs_error_pp']):.1f}"
                n[f"ErrWeighted{name}{label}"] = f"{float(r['people_weighted_abs_error_pp']):.1f}"
                n[f"Bias{name}{label}"] = signed(r["bias_pp"])
                n[f"Countries{name}"] = tex_int(r["n_countries"])
        jmp = nat.loc["jmp"]
        n[f"World{label}"] = f"{float(jmp['world_served_share']) * 100:.1f}"
        n["WorldJmp"] = f"{float(jmp['world_ref_share']) * 100:.1f}"
    return n


def read_tables(cfg_ur, sv_dir, before, release):
    out_dir = cfg_ur["paths"]["output_dir"]
    read = lambda path: pd.read_csv(path, keep_default_na=False, na_values=[""])  # noqa: E731  (NA is Namibia)
    return {
        "country_radius": read(os.path.join(out_dir, "ur_country_radius.csv")),
        "stand_in_plants": read(os.path.join(out_dir, "ur_fit_plants.csv")),
        "stand_in_summary": read(os.path.join(out_dir, "ur_fit_plant_summary.csv")),
        "shares_before": read(os.path.join(out_dir, "layer_shares", f"{before}.csv")),
        "shares_release": read(os.path.join(out_dir, "layer_shares", f"{release}.csv")),
        "scores": read(os.path.join(sv_dir, "scores.csv")),
        "national": read(os.path.join(sv_dir, "national_scores.csv")),
        "candidate_before": before,
        "candidate_release": release,
    }


def write(values, out_dir):
    lines = ["% generated by wwtp.figures_scripts.urban_rural_numbers; do not edit"]
    lines += [f"\\newcommand{{\\ur{k}}}{{{v}}}" for k, v in values.items()]
    path = os.path.join(out_dir, "urban_rural_numbers.tex")
    with atomic_output(path) as tmp, open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def run():
    cfg_ur = load_config(script_name="urban_rural")
    voronoi = load_config(script_name="create_voronoi")
    release_measure = load_config(script_name="release_export")["size_measure"]
    before_measure = cfg_ur["released_size_measure"]
    sv_dir = os.path.join(load_config(script_name="sweep_validation")["paths"]["output_dir"], "size_measures")
    tables = read_tables(cfg_ur, sv_dir, candidate(before_measure), candidate(release_measure))
    values = numbers(cfg_ur, voronoi, release_measure, tables)
    return write(values, load_config(script_name="calibration_figures")["paths"]["output_dir"])


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    print(run())


if __name__ == "__main__":
    main()
