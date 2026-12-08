"""How far the dilution outfall lies from the real one, by plant size (tank area and population), for the outfalls
found correctly and incorrectly (stage outfall_area_check, after discharge_validation; Eren, 8 Dec 2026).

Settings: config.yaml, section ``outfall_area_check`` (release_export for the release file). Command:
``python -m wwtp.data_merge.outfall_area_check``.

The plants with a real outfall away from the plant whose real outfall lies on a HydroRIVERS reach
(discharge_validation's plants.csv, candidate ``candidate``): found correctly where the dilution outfall lies on the
real outfall's reach (same_reach), else incorrectly. The distance is the one between the dilution outfall and the real
one (dist_km). Their sizes from the release (points layer, by WASTE_ID), one per entry of ``sizes``: its column (tank
area: total_area, all detected tanks, m²; population: the people in the service area), its axis label, the label of
the plants without a size (0 or missing) and the class breaks of the summary.

Per plant (``outfall_area_plants.csv``): WASTE_ID, country, source of the real outfall, the dilution rule's code, each
size and its class, the distance, found correctly or not, the relation of the two reaches along HydroRIVERS and both
points.

Summary (``outfall_area_summary.csv``): per size, group (correctly, incorrectly, all) and size class (and all classes):
the plants, their share of the group, the median size and the distance (median, 25th and 75th percentile, 90th
percentile).

Figure (``outfall_area_check.png`` and ``.pdf``, linear axes), one row per size: the distance (m) against the size for
the outfalls found correctly and incorrectly (plants without a size in a strip of their own), with the median and the
25th and 75th percentile (the middle half of the plants) in ``size_bins`` bins of the size holding the same number of
plants; then both medians. The axes end at the ``axis_quantile`` of the size and of each panel's distances; the plants
beyond are counted in the panel.
"""

from __future__ import annotations

import logging
import os
import string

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
NONE = "none"
# Figure colours (the dataviz reference palette, light mode): the two groups the first two categorical slots
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
COLOURS = {CORRECT: "#257de0", INCORRECT: "#f47230"}


# --------------------------------------------------------------------------- #
# Plants                                                                      #
# --------------------------------------------------------------------------- #
def size_classes(size, breaks):
    """Class labels of ``size``: none for 0 or missing, else the class of ``breaks``; also the labels in order."""
    breaks = [float(b) for b in breaks]
    labels = [f"<{breaks[0]:,.0f}"] + [f"{a:,.0f}-{b:,.0f}" for a, b in zip(breaks[:-1], breaks[1:])]
    labels += [f">={breaks[-1]:,.0f}"]
    size = np.asarray(size, dtype=float)
    out = pd.cut(pd.Series(size), [0, *breaks, np.inf], labels=labels, right=False).astype(object)
    out[~(size > 0)] = NONE
    return out.to_numpy(object), [NONE, *labels]


def plant_table(validation, release, cfg):
    """One row per scored plant (see the module): ``validation`` discharge_validation's plants.csv, ``release`` the
    release's WASTE_ID and size columns. Also, per size column, its classes in order, and the number of plants with a
    real outfall away from the plant but no reach for it (not scored)."""
    v = validation[validation["candidate"] == cfg["candidate"]]
    at_plant = v["at_plant"].astype(str).str.lower() == "true"
    v = v[~at_plant & v["dist_km"].notna()]
    same = pd.to_numeric(v["same_reach"], errors="coerce")
    scored = v[same.notna()].copy()
    if scored.empty:
        raise ValueError(f"no plant of candidate {cfg['candidate']!r} with a real outfall on a reach")
    if release["WASTE_ID"].duplicated().any():
        raise ValueError("the release's WASTE_ID repeats")
    missing = ~scored["WASTE_ID"].isin(release["WASTE_ID"])
    if missing.any():
        raise ValueError(f"{int(missing.sum())} validated plants are not in the release (WASTE_ID): run "
                         "discharge_validation again")  # fmt: skip
    out = pd.DataFrame({
        "WASTE_ID": scored["WASTE_ID"].to_numpy(), "ISO_2": scored["ISO_2"].to_numpy(object),
        "source": scored["source"].to_numpy(object), "kind": scored["kind"].to_numpy(object),
        "dilution_code": scored["dilution_code"].to_numpy(object),
    })  # fmt: skip
    rows = release.set_index("WASTE_ID").reindex(scored["WASTE_ID"])
    orders = {}
    for size in cfg["sizes"]:
        column = size["column"]
        values = pd.to_numeric(rows[column], errors="coerce").to_numpy(float)
        out[column] = values
        out[f"{column}_class"], orders[column] = size_classes(values, size["breaks"])
    out["distance_km"] = scored["dist_km"].to_numpy(float)
    out["found"] = np.where(same[same.notna()].to_numpy() == 1, CORRECT, INCORRECT)
    out["relation"] = scored["relation"].to_numpy(object)
    out["model_lon"], out["model_lat"] = scored["lon_cand"].to_numpy(float), scored["lat_cand"].to_numpy(float)
    out["real_lon"], out["real_lat"] = scored["lon"].to_numpy(float), scored["lat"].to_numpy(float)
    return out, orders, int(len(v) - len(scored))


# --------------------------------------------------------------------------- #
# Summary                                                                     #
# --------------------------------------------------------------------------- #
def summarize(plants, orders, cfg):
    """The summary table (see the module)."""
    rows = []
    for size in cfg["sizes"]:
        column = size["column"]
        for group in (CORRECT, INCORRECT, ALL):
            g = plants if group == ALL else plants[plants["found"] == group]
            for value in (ALL, *orders[column]):
                d = g if value == ALL else g[g[f"{column}_class"] == value]
                km = d["distance_km"]
                rows.append({"size": column, "found": group, "size_class": value, "plants": len(d),
                             "share_of_group": len(d) / len(g) if len(g) else np.nan,
                             "median_size": d[column].median(), "distance_km_median": km.median(),
                             "distance_km_p25": km.quantile(0.25), "distance_km_p75": km.quantile(0.75),
                             "distance_km_p90": km.quantile(0.9)})  # fmt: skip
    return pd.DataFrame(rows)


def running(size, km, bins):
    """Median and 25th / 75th percentile of ``km`` in ``bins`` bins of ``size`` holding the same number of plants: per
    bin its median size, the median, the 25th and the 75th percentile of ``km``."""
    order = np.argsort(np.asarray(size, float), kind="stable")
    size, km = np.asarray(size, float)[order], np.asarray(km, float)[order]
    rows = [(np.median(size[i]), np.median(km[i]), np.quantile(km[i], 0.25), np.quantile(km[i], 0.75))
            for i in np.array_split(np.arange(len(size)), min(int(bins), len(size))) if len(i)]  # fmt: skip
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


def thousands(ax, axis):
    getattr(ax, f"{axis}axis").set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def scatter_panel(fig, spec, plants, group, size, xmax, cfg, rng, letter):
    """The distance against one size for one group: a strip for the plants without that size (where there are
    such), the scatter with the median and the 25th and 75th percentiles per size bin; the axes end at
    ``axis_quantile`` (the plants beyond them are counted in the panel)."""
    g = plants[plants["found"] == group]
    x, m = g[size["column"]].to_numpy(float), g["distance_km"].to_numpy(float) * 1000
    has = x > 0
    ymax = float(np.quantile(m, float(cfg["axis_quantile"])))
    colour = COLOURS[group]
    shown = m <= ymax
    if (~has).any():
        inner = spec.subgridspec(1, 2, width_ratios=[1, 7], wspace=0.04)
        strip, ax = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        strip.scatter(rng.uniform(-0.3, 0.3, (~has & shown).sum()), m[~has & shown], s=6, color=colour, alpha=0.35,
                      linewidths=0)  # fmt: skip
        q25, q50, q75 = np.quantile(m[~has], [0.25, 0.5, 0.75])
        strip.plot([-0.4, 0.4], [q50] * 2, color=INK, linewidth=2)
        for q in (q25, q75):
            strip.plot([-0.4, 0.4], [q] * 2, color=INK, linewidth=1, linestyle=(0, (3, 2)))
        strip.set_xlim(-0.5, 0.5)
        strip.set_xticks([0], [f"{size['none']}\n{(~has).sum():,}"])
        ax.tick_params(labelleft=False)
        axes, first = (strip, ax), strip
    else:
        ax = fig.add_subplot(spec)
        axes, first = (ax,), ax
    for a in axes:
        style(a)
        a.set_ylim(0, ymax * 1.02)
        thousands(a, "y")
    first.set_ylabel("distance modelled to real outfall (m)", color=INK_2, fontsize=9.5)
    inside = has & shown & (x <= xmax)
    ax.scatter(x[inside], m[inside], s=6, color=colour, alpha=0.35, linewidths=0)
    line = running(x[has], m[has], cfg["size_bins"])
    keep = line[:, 0] <= xmax
    ax.plot(line[keep, 0], line[keep, 1], color=INK, linewidth=2, marker="o", markersize=4, label="median")
    ax.plot(line[keep, 0], line[keep, 2], color=INK, linewidth=1, linestyle=(0, (3, 2)),
            label="25th and 75th percentile: the middle half of the plants")  # fmt: skip
    ax.plot(line[keep, 0], line[keep, 3], color=INK, linewidth=1, linestyle=(0, (3, 2)))
    ax.set_xlim(0, xmax)
    thousands(ax, "x")
    ax.set_xlabel(size["label"], color=INK_2, fontsize=9.5)
    q25, q50, q75 = np.quantile(m, [0.25, 0.5, 0.75])
    ax.set_title(f"{letter}  Found {group}: {len(g):,} plants\nmedian {q50:,.0f} m; middle half {q25:,.0f}-{q75:,.0f} m",
                 loc="left", fontsize=11.5, color=INK, pad=8)  # fmt: skip
    beyond = int((~shown | (has & (x > xmax))).sum())
    ax.text(0.99, 0.99, f"{beyond:,} plants beyond the axes, not shown", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=INK_2)  # fmt: skip
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(0, 0.94))


def both_panel(fig, spec, plants, size, xmax, cfg, letter):
    """Both groups' medians and middle halves against one size."""
    ax = fig.add_subplot(spec)
    style(ax)
    column = size["column"]
    for group in (CORRECT, INCORRECT):
        g = plants[(plants["found"] == group) & (plants[column] > 0)]
        line = running(g[column], g["distance_km"] * 1000, cfg["size_bins"])
        line = line[line[:, 0] <= xmax]
        ax.fill_between(line[:, 0], line[:, 2], line[:, 3], color=COLOURS[group], alpha=0.12, linewidth=0)
        ax.plot(line[:, 0], line[:, 1], color=COLOURS[group], linewidth=2, marker="o", markersize=4,
                label=f"found {group}")  # fmt: skip
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, None)
    thousands(ax, "x")
    thousands(ax, "y")
    ax.set_xlabel(size["label"], color=INK_2, fontsize=9.5)
    ax.set_ylabel("distance (m): median, band 25th-75th percentile", color=INK_2, fontsize=9.5)
    ax.set_title(f"{letter}  Both: median and middle half per size bin", loc="left", fontsize=11.5, color=INK, pad=8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")


def figure(plants, unscored, cfg, path_png, path_pdf):
    """One row of three panels per size (see the module)."""
    rng = np.random.default_rng(0)
    sizes = cfg["sizes"]
    n_ok = int((plants["found"] == CORRECT).sum())
    fig = plt.figure(figsize=(19, 1.4 + 6.2 * len(sizes)))
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(len(sizes), 3, width_ratios=[1, 1, 0.85], wspace=0.16, hspace=0.42)
    height = fig.get_figheight()
    fig.suptitle(f"Distance between the modelled and the real outfall, by plant size: found correctly {n_ok:,} of "
                 f"{len(plants):,} ({n_ok / len(plants):.0%}), incorrectly {len(plants) - n_ok:,}",
                 x=0.01, y=1 - 0.2 / height, ha="left", va="top", fontsize=14, color=INK)  # fmt: skip
    fig.text(0.01, 1 - 0.62 / height, "Found correctly: on the real outfall's HydroRIVERS reach. Plants "
             "with a reported outfall more than 100 m from the plant, on a reach (UWWTD, US ICIS-NPDES); "
             f"{unscored:,} more have their real outfall\noff the rivers (sea, no reach within 1 km) and are left out. "
             f"Median and percentiles in {int(cfg['size_bins'])} size bins of equal plant numbers; axes end at the "
             f"{float(cfg['axis_quantile']):.0%} percentile.", fontsize=9, color=INK_2, linespacing=1.5, va="top")  # fmt: skip
    letters = iter(string.ascii_lowercase)
    for row, size in enumerate(sizes):
        x = plants[size["column"]].to_numpy(float)
        xmax = float(np.quantile(x[x > 0], float(cfg["axis_quantile"])))
        for k, group in enumerate((CORRECT, INCORRECT)):
            scatter_panel(fig, grid[row, k], plants, group, size, xmax, cfg, rng, next(letters))
        both_panel(fig, grid[row, 2], plants, size, xmax, cfg, next(letters))
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - 1.75 / height, bottom=0.6 / height)
    for path in (path_png, path_pdf):
        with atomic_output(path) as tmp:
            fig.savefig(tmp, dpi=int(cfg["figure_dpi"]), facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Run                                                                         #
# --------------------------------------------------------------------------- #
def run(cfg, release_cfg):
    validation = pd.read_csv(cfg["paths"]["validation_plants"], low_memory=False)
    columns = [size["column"] for size in cfg["sizes"]]
    release = pyogrio.read_dataframe(release_cfg["paths"]["release_filepath"], layer=release_cfg["layers"]["points"],
                                     columns=["WASTE_ID", *columns], read_geometry=False)  # fmt: skip
    plants, orders, unscored = plant_table(validation, release, cfg)
    summary = summarize(plants, orders, cfg)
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
    run(load_config(script_name="outfall_area_check"), load_config(script_name="release_export"))


if __name__ == "__main__":
    configure_logging()
    main()
