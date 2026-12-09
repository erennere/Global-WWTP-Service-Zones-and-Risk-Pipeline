"""The rural cut of the service areas (radius_calibration.<measure>.rural_fringe_km, e.g. combined_25_ur).

In a country of ``rural_fringe_km`` a plant's service area keeps only the near-town land, the urban 1 km
cells and the cells within the country's fringe width of them (``paths.rural_keep``, written by
``python -m wwtp.calibration.urban_rural masks``), and the plant's own disc of that width; the rest of its
circle, rural land away from any town and from the plant, is not served. The width was solved per country
so that the service areas serve JMP's rural share (wwtp.calibration.urban_rural, method country_trim).

Part of the service-area stage (``python -m wwtp.create_voronoi``).
"""

import logging
import os

import geopandas as gpd
import numpy as np
from shapely import box, clip_by_rect, unary_union
from shapely.geometry import Point

logger = logging.getLogger(__name__)

KEEP_LAYER = "near_town"
COUNTRY_COLUMN = "iso2"
WIDTH_COLUMN = "fringe_km"


def load_rural_keep(path, fringe_km):
    """The near-town land of every country of ``fringe_km``: ``{iso2: GeoDataFrame}`` (EPSG:4326).

    Stops when the file is missing, lacks a country of ``fringe_km`` or was made for another width (the
    masks are stale: rerun ``urban_rural masks``).
    """
    if not fringe_km:
        return None
    if not path or not os.path.exists(path):
        raise FileNotFoundError(
            f"rural cut: the near-town land {path!r} is missing; make it with python -m wwtp.calibration.urban_rural masks"
        )
    keep = gpd.read_file(path, layer=KEEP_LAYER)
    if keep.crs is None or keep.crs.to_epsg() != 4326:
        keep = keep.set_crs(4326, allow_override=True) if keep.crs is None else keep.to_crs(4326)
    out, problems = {}, []
    for iso2, width in fringe_km.items():
        rows = keep[keep[COUNTRY_COLUMN] == iso2]
        if rows.empty:
            problems.append(f"{iso2}: no near-town land")
            continue
        made_for = float(rows[WIDTH_COLUMN].iloc[0])
        if not np.isclose(made_for, float(width), atol=1e-6):
            problems.append(f"{iso2}: made for {made_for} km, configured {width} km")
            continue
        out[iso2] = rows[["geometry"]].reset_index(drop=True)
    if problems:
        raise ValueError(
            f"rural cut: {path} does not fit rural_fringe_km ({'; '.join(problems[:5])}"
            f"{' ...' if len(problems) > 5 else ''}); rerun python -m wwtp.calibration.urban_rural masks"
        )
    logger.info("Rural cut: near-town land of %d countries from %s", len(out), path)
    return out


def rural_cut_for(keep, iso2, fringe_km, sites, reach_m):
    """``(near-town land in the sites' CRS or None, fringe width in m)`` for a task of ``iso2``; None: no cut.

    ``sites`` is the task's sites in a metric CRS; only the land within ``reach_m`` of them is taken.
    """
    if keep is None or iso2 not in keep or iso2 not in fringe_km:
        return None
    width_m = float(fringe_km[iso2]) * 1000.0
    minx, miny, maxx, maxy = sites.total_bounds
    extent = gpd.GeoSeries([box(minx - reach_m, miny - reach_m, maxx + reach_m, maxy + reach_m)], crs=sites.crs)
    land = keep[iso2]
    hits = land.sindex.query(extent.to_crs(4326).iloc[0], predicate="intersects")
    if len(hits) == 0:
        return None, width_m
    local = land.iloc[hits].to_crs(sites.crs)
    geom = unary_union(local.geometry.to_numpy()).intersection(extent.iloc[0])
    return (None if geom.is_empty else geom), width_m


def apply_rural_cut(region, site, rural_cut):
    """``region`` limited to the near-town land and the disc of the fringe width around ``site``."""
    if rural_cut is None or region is None or region.is_empty:
        return region
    land, width_m = rural_cut
    disc = Point(site).buffer(width_m) if not isinstance(site, Point) else site.buffer(width_m)
    kept = region.intersection(disc)
    if land is not None:
        kept = kept.union(region.intersection(clip_by_rect(land, *region.bounds)))
    return kept.buffer(0)
