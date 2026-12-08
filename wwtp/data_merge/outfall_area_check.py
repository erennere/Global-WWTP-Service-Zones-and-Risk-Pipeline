"""How far Sukanya Randhawa's outfall (option 3) lies from the real one, by plant size (tank area), for the outfalls
found correctly and incorrectly (stage outfall_area_check, after discharge_validation; Eren, 8 Dec 2026).

Settings: config.yaml, section ``outfall_area_check`` (discharge_dilution's ``footprint_area_column`` for the plant
size, release_export for the release file). Command: ``python -m wwtp.data_merge.outfall_area_check``.

The plants with a real outfall away from the plant whose real outfall lies on a HydroRIVERS reach
(discharge_validation's plants.csv, candidate ``candidate``): found correctly where Sukanya's outfall lies on the real
outfall's reach (same_reach), else incorrectly. Their plant size from the release (points layer, by WASTE_ID): the
tank area (total_area, all detected tanks, m²; the footprint option 3 searches the bank from). The distance is the
one between Sukanya's outfall and the real one (dist_km).

Per plant (``outfall_area_plants.csv``): WASTE_ID, country, source of the real outfall, option 3's code, tank area and
its class (``area_breaks_m2``; none: no tanks detected), the distance, found correctly or not, the relation of the
two reaches along HydroRIVERS and both points.

Summary (``outfall_area_summary.csv``): per group (correctly, incorrectly, all) and size class (and all classes):
the plants, their share of the group, the median tank area and the distance (median, quartiles, 90th percentile).

Figure (``outfall_area_check.png`` and ``.pdf``): the distance against the tank area, a) the outfalls found correctly,
b) incorrectly (plants without detected tanks in a strip of their own), with the running median and quartiles
(``bins_per_decade`` log bins of the tank area, at least ``min_bin_plants`` plants); c) both running medians.
"""

from __future__ import annotations

import logging
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyogrio  # noqa: E402

from ..starter import load_config  # noqa: E402
from ..utils import atomic_output, configure_logging  # noqa: E402

logger = logging.getLogger(__name__)

CORRECT, INCORRECT, ALL = "correctly", "incorrectly", "all"
NO_TANKS = "none"
# Figure colours (the dataviz reference palette, light mode): the two groups the first two categorical slots
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
COLOURS = {CORRECT: "#257de0", INCORRECT: "#f47230"}
MIN_KM = 0.001  # the log axis starts at 1 m


# --------------------------------------------------------------------------- #
# Plants                                                                      #
# --------------------------------------------------------------------------- #
def area_classes(area, breaks):
    """Tank area class labels (m²): none for no tanks (0 or missing), else the class of ``breaks``; also the labels in
    order."""
    breaks = [float(b) for b in breaks]
    labels = [f"<{breaks[0]:,.0f}"] + [f"{a:,.0f}-{b:,.0f}" for a, b in zip(breaks[:-1], breaks[1:])]
    labels += [f">={breaks[-1]:,.0f}"]
    area = np.asarray(area, dtype=float)
    out = pd.cut(pd.Series(area), [0, *breaks, np.inf], labels=labels, right=False).astype(object)
    out[~(area > 0)] = NO_TANKS
    return out.to_numpy(object), [NO_TANKS, *labels]


def plant_table(validation, release, cfg, area_column):
    """One row per scored plant (see the module): ``validation`` discharge_validation's plants.csv, ``release`` the
    release's WASTE_ID and ``area_column``. Also the number of plants with a real outfall away from the plant but no
    reach for it (not scored)."""
    v = validation[validation["candidate"] == cfg["candidate"]]
    at_plant = v["at_plant"].astype(str).str.lower() == "true"
    v = v[~at_plant & v["dist_km"].notna()]
    same = pd.to_numeric(v["same_reach"], errors="coerce")
    scored = v[same.notna()].copy()
    if scored.empty:
        raise ValueError(f"no plant of candidate {cfg['candidate']!r} with a real outfall on a reach")
    if release["WASTE_ID"].duplicated().any():
        raise ValueError("the release's WASTE_ID repeats")
    area = pd.to_numeric(release[area_column], errors="coerce").set_axis(release["WASTE_ID"].to_numpy())
    missing = ~scored["WASTE_ID"].isin(area.index)
    if missing.any():
        raise ValueError(f"{int(missing.sum())} validated plants are not in the release (WASTE_ID): run "
                         "discharge_validation again")  # fmt: skip
    tank = area.reindex(scored["WASTE_ID"]).to_numpy(float)
    out = pd.DataFrame({
        "WASTE_ID": scored["WASTE_ID"].to_numpy(), "ISO_2": scored["ISO_2"].to_numpy(object),
        "source": scored["source"].to_numpy(object), "kind": scored["kind"].to_numpy(object),
        "dilution_code": scored["dilution_code"].to_numpy(object), "tank_area_m2": tank,
    })  # fmt: skip
    out["area_class"], order = area_classes(tank, cfg["area_breaks_m2"])
    out["distance_km"] = scored["dist_km"].to_numpy(float)
    out["found"] = np.where(same[same.notna()].to_numpy() == 1, CORRECT, INCORRECT)
    out["relation"] = scored["relation"].to_numpy(object)
    out["sukanya_lon"], out["sukanya_lat"] = scored["lon_cand"].to_numpy(float), scored["lat_cand"].to_numpy(float)
    out["real_lon"], out["real_lat"] = scored["lon"].to_numpy(float), scored["lat"].to_numpy(float)
    return out, order, int(len(v) - len(scored))


# --------------------------------------------------------------------------- #
# Summary                                                                     #
# --------------------------------------------------------------------------- #
def summarize(plants, order):
    """The summary table (see the module)."""
    rows = []
    for group in (CORRECT, INCORRECT, ALL):
        g = plants if group == ALL else plants[plants["found"] == group]
        for value in (ALL, *order):
            d = g if value == ALL else g[g["area_class"] == value]
            km = d["distance_km"]
            rows.append({"found": group, "tank_area": value, "plants": len(d),
                         "share_of_group": len(d) / len(g) if len(g) else np.nan,
                         "median_tank_area_m2": d["tank_area_m2"].median(), "distance_km_median": km.median(),
                         "distance_km_p25": km.quantile(0.25), "distance_km_p75": km.quantile(0.75),
                         "distance_km_p90": km.quantile(0.9)})  # fmt: skip
    return pd.DataFrame(rows)


def running(area, km, cfg):
    """Running median and quartiles of ``km`` in log bins of ``area`` (``bins_per_decade``; bins with at least
    ``min_bin_plants`` plants): bin centre, median, p25, p75."""
    area, km = np.asarray(area, float), np.asarray(km, float)
    lo, hi = np.floor(np.log10(area.min())), np.ceil(np.log10(area.max()))
    edges = 10 ** np.arange(lo, hi + 1e-9, 1 / int(cfg["bins_per_decade"]))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        v = km[(area >= a) & (area < b)]
        if len(v) >= int(cfg["min_bin_plants"]):
            rows.append((np.sqrt(a * b), np.median(v), np.quantile(v, 0.25), np.quantile(v, 0.75)))
    return np.array(rows).reshape(-1, 4)


# --------------------------------------------------------------------------- #
# Figure                                                                      #
# --------------------------------------------------------------------------- #
def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def km_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def scatter_panel(fig, spec, plants, group, ylim, xlim, cfg, rng, letter):
    """The distance against the tank area of one group: a strip for plants without detected tanks, the scatter with
    the running median and quartiles."""
    g = plants[plants["found"] == group]
    tanks = g["tank_area_m2"].to_numpy(float) > 0
    km = np.clip(g["distance_km"].to_numpy(float), MIN_KM, None)
    colour = COLOURS[group]
    inner = spec.subgridspec(1, 2, width_ratios=[1, 7], wspace=0.04)
    strip, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
    for a in (strip, ax):
        style(a)
        km_axis(a)
        a.set_ylim(*ylim)
    strip.scatter(rng.uniform(-0.3, 0.3, (~tanks).sum()), km[~tanks], s=5, color=colour, alpha=0.3, linewidths=0)
    if (~tanks).any():
        q = np.quantile(km[~tanks], [0.25, 0.5, 0.75])
        strip.plot([-0.4, 0.4], [q[1]] * 2, color=INK, linewidth=2)
        strip.plot([-0.4, 0.4], [q[0]] * 2, color=INK, linewidth=1, linestyle=(0, (3, 2)))
        strip.plot([-0.4, 0.4], [q[2]] * 2, color=INK, linewidth=1, linestyle=(0, (3, 2)))
    strip.set_xlim(-0.5, 0.5)
    strip.set_xticks([0], [f"no tanks\n{(~tanks).sum():,}"])
    strip.set_ylabel("distance Sukanya's outfall to the real outfall (km, log)", color=INK_2, fontsize=9.5)
    ax.scatter(g["tank_area_m2"].to_numpy(float)[tanks], km[tanks], s=5, color=colour, alpha=0.3, linewidths=0)
    line = running(g["tank_area_m2"].to_numpy(float)[tanks], km[tanks], cfg)
    ax.plot(line[:, 0], line[:, 1], color=INK, linewidth=2, label="running median")
    ax.plot(line[:, 0], line[:, 2], color=INK, linewidth=1, linestyle=(0, (3, 2)), label="quartiles")
    ax.plot(line[:, 0], line[:, 3], color=INK, linewidth=1, linestyle=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(labelleft=False)
    ax.set_xlabel("plant size: tank area (total_area, m², log)", color=INK_2, fontsize=9.5)
    median = np.median(g["distance_km"])
    ax.set_title(f"{letter}  Found {group}: {len(g):,} plants, median distance {median * 1000:,.0f} m",
                 loc="left", fontsize=11.5, color=INK, pad=8)  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left")
    return ax


def figure(plants, unscored, cfg, path_png, path_pdf):
    """Panels a-c (see the module)."""
    rng = np.random.default_rng(0)
    km = np.clip(plants["distance_km"].to_numpy(float), MIN_KM, None)
    ylim = (10 ** np.floor(np.log10(km.min())), 10 ** np.ceil(np.log10(km.max())))
    area = plants["tank_area_m2"].to_numpy(float)
    area = area[area > 0]
    xlim = (area.min() / 1.5, area.max() * 1.5)
    n_ok = int((plants["found"] == CORRECT).sum())
    fig = plt.figure(figsize=(19, 7.2))
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.85], wspace=0.16)
    fig.suptitle(f"Distance between Sukanya's outfall (option 3) and the real outfall, by plant size: found correctly "
                 f"{n_ok:,} of {len(plants):,} ({n_ok / len(plants):.0%}), incorrectly {len(plants) - n_ok:,}",
                 x=0.01, ha="left", fontsize=14, color=INK)  # fmt: skip
    fig.text(0.01, 0.875, "Found correctly: on the real outfall's HydroRIVERS reach. Plants with a reported outfall more "
             f"than 100 m from the plant, on a reach (UWWTD, US ICIS-NPDES);\n{unscored:,} more have their real outfall "
             "off the rivers (sea, no reach within 1 km) and are left out. Running median and quartiles in log bins of "
             "the tank area.", fontsize=9, color=INK_2, linespacing=1.5)  # fmt: skip
    for k, (group, letter) in enumerate(((CORRECT, "a"), (INCORRECT, "b"))):
        scatter_panel(fig, grid[k], plants, group, ylim, xlim, cfg, rng, letter)
    ax = fig.add_subplot(grid[2])
    style(ax)
    km_axis(ax)
    for group in (CORRECT, INCORRECT):
        g = plants[(plants["found"] == group) & (plants["tank_area_m2"] > 0)]
        line = running(g["tank_area_m2"], np.clip(g["distance_km"], MIN_KM, None), cfg)
        ax.fill_between(line[:, 0], line[:, 2], line[:, 3], color=COLOURS[group], alpha=0.12, linewidth=0)
        ax.plot(line[:, 0], line[:, 1], color=COLOURS[group], linewidth=2, label=f"found {group}")
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("plant size: tank area (total_area, m², log)", color=INK_2, fontsize=9.5)
    ax.set_ylabel("distance (km, log): median, band quartiles", color=INK_2, fontsize=9.5)
    ax.set_title("c  Both, running median and quartiles", loc="left", fontsize=11.5, color=INK, pad=8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    fig.subplots_adjust(left=0.05, right=0.985, top=0.79, bottom=0.12)
    for path in (path_png, path_pdf):
        with atomic_output(path) as tmp:
            fig.savefig(tmp, dpi=int(cfg["figure_dpi"]), facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
def run(cfg, dcfg, release_cfg):
    validation = pd.read_csv(cfg["paths"]["validation_plants"], low_memory=False)
    area_column = dcfg["footprint_area_column"]
    release = pyogrio.read_dataframe(release_cfg["paths"]["release_filepath"], layer=release_cfg["layers"]["points"],
                                     columns=["WASTE_ID", area_column], read_geometry=False)  # fmt: skip
    plants, order, unscored = plant_table(validation, release, cfg, area_column)
    summary = summarize(plants, order)
    out = cfg["paths"]["output_dir"]
    os.makedirs(out, exist_ok=True)
    written = []
    for name, table in (("outfall_area_plants", plants), ("outfall_area_summary", summary)):
        path = os.path.join(out, f"{name}.csv")
        with atomic_output(path) as tmp:
            table.to_csv(tmp, index=False)
        written.append(path)
    png, pdf = (os.path.join(out, f"outfall_area_check.{ext}") for ext in ("png", "pdf"))
    figure(plants, unscored, cfg, png, pdf)
    written += [png, pdf]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summary.to_string(index=False))
    print(f"{unscored} plants with a real outfall off the rivers left out\nwritten: " + ", ".join(written))
    return plants, summary


def main():
    cfg = load_config(script_name="outfall_area_check")
    run(cfg, load_config(script_name="discharge_dilution"), load_config(script_name="release_export"))


if __name__ == "__main__":
    configure_logging()
    main()
