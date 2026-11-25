"""Attach nearest river-system intersection metadata to non-served polygons.

Workflow:
1. Spatially match polygons to nearby rivers within a search distance.
2. Assign each polygon a river-system ID (`MAIN_RIV`, the HydroRIVERS main stem).
3. Compute the common downstream juncture (`NXT_DIS`, the first shared downstream segment ID) from matched rivers.
4. Write enriched polygons to output.
"""

import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import geopandas as gpd
import numpy as np
from tqdm import tqdm

from ..starter import add_standard_override_arguments, load_config, parse_config_overrides

from .. import provenance
from ..geo_utils import estimate_utm_epsg_for_geom
from ..utils import atomic_output, configure_logging, run_with_retry

logger = logging.getLogger(__name__)


def build_graph(df):
    """Build HYRIV_ID -> NEXT_DOWN adjacency map for downstream traversal."""
    return dict(zip(df["HYRIV_ID"], df["NEXT_DOWN"]))


def find_intersection_id(id1, id2, graph):
    """Find first common downstream node between two river IDs."""
    visited = set()
    while id1:
        visited.add(id1)
        id1 = graph.get(id1)
    while id2:
        if id2 in visited:
            return id2
        id2 = graph.get(id2)
    return None


def find_common_intersection(ids, graph):
    """Find common downstream intersection for a list of river IDs."""
    if not ids:
        return None
    current = ids[0]
    for id_ in ids[1:]:
        current = find_intersection_id(current, id_, graph)
        if current is None:
            return None
    return current


def _run_tasks(fn, tasks, max_workers, desc):
    """utils.run_with_retry with this module's pool names (tests replace them)."""
    return run_with_retry(
        fn, tasks, max_workers, desc, executor_cls=ProcessPoolExecutor, completed=as_completed, progress=tqdm
    )


TASK_POLYGONS = 2000  # polygons per river-lookup task: whole basins of one UTM zone


def optimize_river_lookup(polygons_gdf, rivers_gdf, x_distance, utm_epsg):
    """Match polygons to the rivers of the same basin within ``x_distance`` metres, in one UTM zone.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        Non-served polygons to enrich.
    rivers_gdf : geopandas.GeoDataFrame
        River segments to match against.
    x_distance : float
        Search distance in metres.
    utm_epsg : int
        Projected CRS used for the lookup.

    Returns
    -------
    geopandas.GeoDataFrame
        Polygon layer (input CRS and index) with a ``river_list`` column.

    The distance is exact (``dwithin``); before, each polygon was buffered by ``x_distance`` first, which for
    whole islands of hundreds of thousands of vertices cost most of the memory. Geopandas without ``dwithin``
    falls back to the buffer.
    """
    out = polygons_gdf.copy()
    if out.empty or rivers_gdf.empty:
        out["river_list"] = [[] for _ in range(len(out))]
        return out
    rivers = rivers_gdf[["geometry", "HYBAS_ID", "HYRIV_ID"]].to_crs(utm_epsg)
    polys = polygons_gdf[["geometry", "HYBAS_ID"]].to_crs(utm_epsg)
    try:
        joined = gpd.sjoin(rivers, polys, how="inner", predicate="dwithin", distance=x_distance)
    except (TypeError, ValueError):
        buffered = polys.copy()
        buffered["geometry"] = polys.geometry.buffer(x_distance)
        joined = gpd.sjoin(rivers, buffered, how="inner", predicate="intersects")
    matched = joined[joined["HYBAS_ID_left"] == joined["HYBAS_ID_right"]]
    river_lists = matched.groupby("index_right")["HYRIV_ID"].apply(list)
    out["river_list"] = [river_lists.get(i, []) for i in out.index]
    return out


def _lookup_tasks(polygons_gdf, rivers_gdf, task_polygons=TASK_POLYGONS):
    """(polygon labels, river positions, UTM) per task: whole basins of one UTM zone, about task_polygons polygons.

    A polygon only matches rivers of its own basin, so a task needs only its basins' rivers. Before, one task
    held a whole UTM zone with every river in the zone's bounding box (India's zones ran out of memory).
    """
    rivers_of = rivers_gdf.groupby("HYBAS_ID").indices
    tasks = []
    for utm, zone in polygons_gdf.groupby("utm", sort=False):
        labels, basins = [], []
        for basin, pos in zone.groupby("HYBAS_ID").indices.items():
            labels.extend(zone.index[pos])
            basins.append(basin)
            if len(labels) >= task_polygons:
                tasks.append((labels, basins, utm))
                labels, basins = [], []
        if labels:
            tasks.append((labels, basins, utm))
    empty = np.array([], dtype=int)
    return [(lab, np.concatenate([rivers_of.get(b, empty) for b in bas]), utm) for lab, bas, utm in tasks]


def _lookup_river_lists(polygons_gdf, rivers_gdf, x_distance, utm_epsg):
    """Worker: optimize_river_lookup, returning only {polygon label: river list} (no geometry back to the parent)."""
    return _river_lists(optimize_river_lookup(polygons_gdf, rivers_gdf, x_distance, utm_epsg))


def _peak_memory_gb():
    """Peak resident memory of this process in GB (Linux reports KB), for the log."""
    import resource

    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 1)


def _river_lists(result):
    """{polygon label: river list} of a lookup result; a result without matches may come back as an empty frame."""
    if "river_list" not in result.columns:
        return {}
    return result["river_list"].to_dict()


def orchestrate_settlement_river_intersections(polygons_gdf, rivers_gdf, x_distance, max_workers=4):
    """Run the river lookup in parallel, a task per group of basins of one UTM zone.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        Non-served polygons to enrich.
    rivers_gdf : geopandas.GeoDataFrame
        River segments used for matching.
    x_distance : float
        Search distance in metres.
    max_workers : int, default=4
        Maximum number of worker processes.

    Returns
    -------
    geopandas.GeoDataFrame
        Every input polygon, in its order, with ``river_list``.

    Failed tasks are run again (see ``_run_tasks``); one that keeps failing stops the step. Before, a failed
    UTM zone was logged and its polygons left out of the output (24 Nov 2026: India, Pakistan, Bangladesh
    and eastern China, after workers ran out of memory).
    """
    if int(max_workers) < 1:
        raise ValueError("max_workers must be >= 1")

    polygons_gdf = polygons_gdf.reset_index(drop=True)
    if "utm" not in polygons_gdf.columns:
        logger.info("Estimating UTM zones")
        polygons_gdf["utm"] = polygons_gdf.geometry.apply(estimate_utm_epsg_for_geom)

    tasks = _lookup_tasks(polygons_gdf, rivers_gdf)
    logger.info("%s polygons, %s tasks (%s UTM zones)", len(polygons_gdf), len(tasks), polygons_gdf["utm"].nunique())
    args = {
        f"{utm}#{n}": (polygons_gdf.loc[labels], rivers_gdf.iloc[river_pos], x_distance, utm)
        for n, (labels, river_pos, utm) in enumerate(tasks)
    }
    found = {}
    for lists in _run_tasks(_lookup_river_lists, args, max_workers, "River lookup").values():
        found.update(lists)
    del args

    polygons_gdf["river_list"] = [found.get(i, []) for i in polygons_gdf.index]
    logger.info(
        "Spatial matching complete: %s of %s polygons with a river within %s m (peak memory %s GB)",
        int(polygons_gdf["river_list"].map(len).gt(0).sum()), len(polygons_gdf), x_distance, _peak_memory_gb(),
    )
    return polygons_gdf


def assign_main_riv(polygon_gdf, rivers_gdf):
    """Assign MAIN_RIV for each polygon using the first matched river ID."""
    # 1. Create the hash map (O(N) to build, O(1) to look up)
    # Using zip is the most memory-efficient way to build this in Python
    my_dict = dict(zip(rivers_gdf["HYRIV_ID"], rivers_gdf["MAIN_RIV"]))

    # 2. Use .apply with a lambda
    # We use .get(l[0]) to handle cases where the ID might be missing gracefully
    polygon_gdf["MAIN_RIV"] = polygon_gdf["river_list"].apply(
        lambda l: my_dict.get(l[0]) if (isinstance(l, list) and len(l) > 0) else None
    )
    return polygon_gdf


def assign_river_juncture(polygons_batch, rivers_batch):
    """Assign downstream junction ID (NXT_DIS) for one polygon batch."""
    if polygons_batch.empty or rivers_batch.empty:
        polygons_batch["NXT_DIS"] = None
        return polygons_batch

    graph = build_graph(rivers_batch)

    polygons_batch["NXT_DIS"] = polygons_batch["river_list"].apply(
        lambda rivs: find_common_intersection(rivs, graph) if rivs else None
    )

    return polygons_batch


def orchestrate_river_assignment(polygons_gdf, rivers_gdf, max_workers=8):
    """Compute river-juncture assignment grouped by ``MAIN_RIV`` in parallel.

    Parameters
    ----------
    polygons_gdf : geopandas.GeoDataFrame
        Polygon layer with ``river_list`` and ``MAIN_RIV`` assignments.
    rivers_gdf : geopandas.GeoDataFrame
        River segments providing downstream topology.
    max_workers : int, default=8
        Maximum number of worker processes.

    Returns
    -------
    geopandas.GeoDataFrame
        Every input polygon, in its order, with the downstream-junction column ``NXT_DIS``.

    The workers get each river system's IDs and downstream links only (no geometry; one groupby instead of a
    filter of all rivers per system). Failed systems are run again (see ``_run_tasks``); one that keeps failing
    stops the step (before, it was logged and its polygons left out).
    """
    if int(max_workers) < 1:
        raise ValueError("max_workers must be >= 1")

    polygons_gdf = polygons_gdf.reset_index(drop=True)
    has_rivers = polygons_gdf["river_list"].map(len) > 0
    polygons_gdf["NXT_DIS"] = None
    work_todo = polygons_gdf[has_rivers]
    topology = pd.DataFrame(rivers_gdf[["HYRIV_ID", "NEXT_DOWN", "MAIN_RIV"]])
    rivers_of = topology.groupby("MAIN_RIV").indices
    empty = topology.iloc[0:0]

    def chunk(riv):
        pos = rivers_of.get(riv)
        return topology.iloc[pos] if pos is not None else empty

    lists = pd.DataFrame(work_todo[["river_list", "MAIN_RIV"]])  # no polygon geometry to the workers
    args = {riv: (group[["river_list"]].copy(), chunk(riv)) for riv, group in lists.groupby("MAIN_RIV")}
    found = {}
    for result in _run_tasks(assign_river_juncture, args, max_workers, "River systems").values():
        found.update(result["NXT_DIS"].to_dict())

    polygons_gdf["NXT_DIS"] = [found.get(i) for i in polygons_gdf.index]
    logger.info(
        "Assigned NXT_DIS for %s polygons (peak memory %s GB)",
        int(polygons_gdf["NXT_DIS"].notna().sum()), _peak_memory_gb(),
    )
    return gpd.GeoDataFrame(polygons_gdf, crs=polygons_gdf.crs, geometry="geometry")


def main():
    """Load inputs, perform river matching + juncture assignment, and save output.

    Parameters
    ----------
    None
        Runtime inputs are read from the configured files and optional CLI
        overrides.

    Returns
    -------
    None
        The enriched polygon layer is written to the configured output path.

    Notes
    -----
    CLI usage is ``python -m ...find_intersection_river <max_workers> [level]
    [version] [buffer] [weight_method] [weight_func]``.

    ``weight_func`` accepts ``mult``, ``add``, or ``""`` for default.
    """
    parser = argparse.ArgumentParser(description="Attach downstream river metadata to non-served polygons.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=32,
        help="Maximum worker processes for the river-intersection steps",
    )
    add_standard_override_arguments(parser)
    args = parser.parse_args()
    overrides = parse_config_overrides(args=args)
    cfg = load_config(script_name="find_intersection_river", **overrides)
    provenance.write_run_manifest(cfg, "find_intersection_river")

    polygons_path = cfg["paths"]["non_served_above_threshold_outpath"]
    rivers_path = cfg["paths"]["rivershed_output_path"]
    output_path = cfg["paths"]["non_served_nxt_river_outpath"]
    basin_col = cfg["basin_column_name"]
    x_distance = float(cfg["x_distance"])
    max_workers = int(args.max_workers)
    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")

    logger.info("Loading data")
    polygons_gdf = gpd.read_file(polygons_path)
    river_columns = ["HYRIV_ID", "NEXT_DOWN", "MAIN_RIV", basin_col, "geometry"]
    rivers_gdf = gpd.read_file(rivers_path, columns=river_columns)
    logger.info(
        "Loaded %s polygons and %s river segments (peak memory %s GB)",
        len(polygons_gdf), len(rivers_gdf), _peak_memory_gb(),
    )

    # Ensure both are in EPSG:4326
    if polygons_gdf.crs is None:
        raise ValueError("polygons_gdf has no CRS defined.")
    if rivers_gdf.crs is None:
        raise ValueError("rivers_gdf has no CRS defined.")

    polygons_gdf = polygons_gdf.to_crs(4326)
    rivers_gdf = rivers_gdf.to_crs(4326)

    if basin_col not in polygons_gdf.columns:
        raise KeyError(
            f"Configured basin column '{basin_col}' missing in polygons; available: {sorted(polygons_gdf.columns)}"
        )
    if basin_col not in rivers_gdf.columns:
        raise KeyError(
            f"Configured basin column '{basin_col}' missing in rivers; available: {sorted(rivers_gdf.columns)}"
        )

    polygons_gdf[basin_col] = pd.to_numeric(polygons_gdf[basin_col], errors="coerce")
    rivers_gdf[basin_col] = pd.to_numeric(rivers_gdf[basin_col], errors="coerce")
    polygons_before = len(polygons_gdf)
    rivers_before = len(rivers_gdf)
    polygons_gdf = polygons_gdf[np.isfinite(polygons_gdf[basin_col])].copy()
    rivers_gdf = rivers_gdf[np.isfinite(rivers_gdf[basin_col])].copy()
    logger.info(
        "Filtered invalid basin IDs on %s: polygons %s -> %s, rivers %s -> %s",
        basin_col,
        polygons_before,
        len(polygons_gdf),
        rivers_before,
        len(rivers_gdf),
    )

    # Internal river-matching code expects HYBAS_ID. Keep data config-driven by
    # projecting the configured basin key into this internal working column.
    if basin_col != "HYBAS_ID":
        polygons_gdf["HYBAS_ID"] = polygons_gdf[basin_col]
        rivers_gdf["HYBAS_ID"] = rivers_gdf[basin_col]

    polygons_gdf["HYBAS_ID"] = polygons_gdf["HYBAS_ID"].astype(np.int64)
    rivers_gdf["HYBAS_ID"] = rivers_gdf["HYBAS_ID"].astype(np.int64)

    logger.info("Running spatial river matching")
    polygons_gdf = orchestrate_settlement_river_intersections(
        polygons_gdf, rivers_gdf, x_distance, max_workers=max_workers
    )

    logger.info("Adding MAIN_RIV to polygons")
    polygons_gdf = assign_main_riv(polygons_gdf, rivers_gdf)

    logger.info("Assigning river junctures")
    polygons_gdf = orchestrate_river_assignment(polygons_gdf, rivers_gdf, max_workers=max_workers)

    logger.info("Writing output to %s", output_path)
    with atomic_output(output_path) as tmp_path:
        polygons_gdf.to_file(tmp_path, driver="GPKG", index=False)
    logger.info("Done")


if __name__ == "__main__":
    configure_logging()
    main()
