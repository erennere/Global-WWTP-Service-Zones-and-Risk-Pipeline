"""Join the pieces of a service area to its plant along the terrain (radius_calibration.<measure>.connection).

A sewer network is one system: the towns a plant serves are joined to it by pipes, which run through
land that is not connected itself. With the rural cut (``service_areas.rural``) a service area falls
into pieces, one per town; the split between neighbouring plants and the river-basin border can cut a
piece off too. Each piece is joined to the plant by a strip ``width_m`` wide, the trunk sewer, along
the cheapest route for wastewater flowing from the piece to the plant through the plant's own land
(its circle, its share against the neighbouring plants, its basin and country):

- a step of the route costs its length plus ``uphill_m_per_m`` metres for every metre it climbs
  (pumping); going down costs only the length, so the routes follow the valleys downhill, as gravity
  sewers do, and cross a ridge only where it is cheapest;
- the elevation is the void-filled HydroSHEDS DEM (3 arc-seconds, below 60°N); where it has no data
  the route costs its length only;
- the network grows from the plant's own piece (the piece nearest the plant): the piece cheapest to
  join joins next, on its cheapest route to any part of the network already there (a piece or a route),
  so towns join their neighbours and the routes branch like a sewer network;
- a piece the plant's land cannot reach is not served; pieces smaller than one grid cell are left out
  (slivers of the clipping).

Before the joining the shape is tidied (``tidy_area``), so that it does not show the 1 km blocks of the
near-town land: pieces closer than twice ``merge_m`` merge into one (a closing: grown by ``merge_m`` and
shrunk back, which also fills the notches of the blocks), the holes are filled (the land a service area
surrounds is served), the outline is smoothed (Chaikin's corner cutting) and narrow spikes rounded off
(an opening by ``round_m``), all inside the plant's land; within ``BORDER_BAND_M`` of the edge of that
land (the border with a neighbouring plant) the area keeps its own outline, so that no gap opens between
two plants.

The routes run on a grid of ``step_m`` (at least the DEM's 90 m; coarser for very large land, at
most ``MAX_CELLS`` cells). Part of the service-area stage (``python -m wwtp.create_voronoi``).
"""

import glob
import logging
import os

import numpy as np
import shapely
from shapely import LineString, Point, Polygon
from shapely.ops import unary_union

logger = logging.getLogger(__name__)

# largest routing grid (cells of the plant's land); the step grows for larger land
MAX_CELLS = 500_000
# tidying the shape: outline simplified before the smoothing (m), Chaikin iterations, final simplification (m)
PRE_SIMPLIFY_M = 150.0
SMOOTH_ITERATIONS = 3
SMOOTH_SEGMENT_M = 1000.0
SIMPLIFY_M = 20.0
# the band along the edge of the plant's land where the area keeps its own outline (m)
BORDER_BAND_M = 300.0
# the moves from a cell (row, column): its 8 neighbours and the 8 knight moves
MOVES = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1),
         (-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1)]  # fmt: skip
DEM_PATTERN = "*_dem_3s.tif"

def elevation_files(folder):
    """The DEM files (``*_dem_3s.tif``) in ``folder``; [] when there is none."""
    if not folder:
        return []
    return sorted(glob.glob(os.path.join(folder, DEM_PATTERN)))


def read_elevation(files, crs, transform, shape):
    """Elevation (m) on the grid ``transform``/``shape`` in ``crs``, NaN where no file has data."""
    import rasterio
    from rasterio.warp import Resampling, reproject, transform_bounds

    out = np.full(shape, np.nan, dtype="float32")
    height, width = shape
    west, north = transform.c, transform.f
    east, south = transform.c + transform.a * width, transform.f + transform.e * height
    lon0, lat0, lon1, lat1 = transform_bounds(crs, "EPSG:4326", west, south, east, north, densify_pts=21)
    for path in files:
        with rasterio.open(path) as src:
            b = src.bounds
            if b.left > lon1 or b.right < lon0 or b.bottom > lat1 or b.top < lat0:
                continue
            part = np.full(shape, np.nan, dtype="float32")
            reproject(
                source=rasterio.band(src, 1),
                destination=part,
                src_nodata=src.nodata,
                dst_transform=transform,
                dst_crs=crs,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        fill = np.isnan(out) & np.isfinite(part)
        out[fill] = part[fill]
        if np.isfinite(out).all():
            break
    return out


def _polygons(geom):
    """The polygon parts of ``geom`` (drops lines and points of a collection)."""
    if geom is None or geom.is_empty:
        return []
    return [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and not p.is_empty]


def _centres(transform, rows, cols):
    """Coordinates of the cell centres (a grid without rotation)."""
    return transform.c + transform.a * (np.asarray(cols) + 0.5), transform.f + transform.e * (np.asarray(rows) + 0.5)


def _cell(transform, shape, point):
    """``(row, col)`` of the grid cell under ``point``, kept on the grid."""
    col = int((point.x - transform.c) // transform.a)
    row = int((point.y - transform.f) // transform.e)
    return min(max(row, 0), shape[0] - 1), min(max(col, 0), shape[1] - 1)


def _grid(land, step_m):
    """``(transform, shape, step)`` of the routing grid over ``land``."""
    from rasterio.transform import from_origin

    minx, miny, maxx, maxy = land.bounds
    step = max(float(step_m), float(np.sqrt(max(land.area, 1.0) / MAX_CELLS)))
    minx, miny, maxx, maxy = minx - step, miny - step, maxx + step, maxy + step
    width = int(np.ceil((maxx - minx) / step))
    height = int(np.ceil((maxy - miny) / step))
    return from_origin(minx, maxy, step, step), (height, width), step


def _graph(inside, elevation, step, uphill_m_per_m):
    """The routing graph over the cells of ``inside``, searched from the network backwards.

    Returns ``(graph, cells, index)``: a sparse matrix whose edge b -> a carries the cost of wastewater
    flowing from a to b, the grid cells of the nodes and the node of every grid cell (-1 outside).
    Moves: the 8 neighbours and the 8 knight moves (angles of about 27 degrees), a knight move only
    where both cells it passes are inside. A move costs its length plus ``uphill_m_per_m`` times its
    climb max(0, z_b - z_a); no elevation: no climb.
    """
    from scipy.sparse import csr_matrix

    height, width = inside.shape
    flat = inside.ravel()
    cells = np.flatnonzero(flat)
    index = np.full(height * width, -1, dtype=np.int64)
    index[cells] = np.arange(len(cells))
    z = np.asarray(elevation, dtype="float64").ravel()
    rows, cols = np.divmod(cells, width)
    heads, tails, weights = [], [], []
    for dr, dc in MOVES:
        r2, c2 = rows + dr, cols + dc
        ok = (r2 >= 0) & (r2 < height) & (c2 >= 0) & (c2 < width)
        a, b = cells[ok], r2[ok] * width + c2[ok]
        ok = index[b] >= 0
        if abs(dr) + abs(dc) == 3:  # a knight move: the two cells it passes must be inside too
            ra, ca = np.divmod(a, width)
            pr1, pc1 = ra + (dr // 2 if abs(dr) == 2 else 0), ca + (dc // 2 if abs(dc) == 2 else 0)
            pr2, pc2 = ra + (dr - dr // 2 if abs(dr) == 2 else dr), ca + (dc - dc // 2 if abs(dc) == 2 else dc)
            pass1 = np.where(ok, flat[np.clip(pr1, 0, height - 1) * width + np.clip(pc1, 0, width - 1)], False)
            pass2 = np.where(ok, flat[np.clip(pr2, 0, height - 1) * width + np.clip(pc2, 0, width - 1)], False)
            ok &= pass1 & pass2
        a, b = a[ok], b[ok]
        climb = z[b] - z[a]
        climb = np.where(np.isfinite(climb) & (climb > 0), climb, 0.0)
        weights.append(step * np.hypot(dr, dc) + float(uphill_m_per_m) * climb)
        heads.append(index[b])
        tails.append(index[a])
    graph = csr_matrix(
        (np.concatenate(weights), (np.concatenate(heads), np.concatenate(tails))), shape=(len(cells), len(cells))
    )
    return graph, cells, index


def _polygonal(geom):
    """The polygons of ``geom`` as one (Multi)Polygon (drops lines and points of a collection)."""
    parts = _polygons(shapely.make_valid(geom)) if geom is not None and not geom.is_empty else []
    return unary_union(parts) if parts else Polygon()


def fill_holes(geom):
    """``geom`` without holes."""
    return unary_union([Polygon(p.exterior) for p in _polygons(geom)]) if not geom.is_empty else geom


def _chaikin_ring(coords, iterations):
    """A closed ring smoothed by Chaikin's corner cutting (each corner replaced by points at 1/4 and 3/4)."""
    pts = np.asarray(coords, dtype=float)[:-1, :2]
    for _ in range(iterations):
        nxt = np.roll(pts, -1, axis=0)
        cut = np.empty((2 * len(pts), 2))
        cut[0::2] = 0.75 * pts + 0.25 * nxt
        cut[1::2] = 0.25 * pts + 0.75 * nxt
        pts = cut
    return np.vstack([pts, pts[:1]])


def smooth(geom, iterations=SMOOTH_ITERATIONS, segment_m=SMOOTH_SEGMENT_M):
    """``geom``'s outlines smoothed by Chaikin's corner cutting (no raster steps).

    The outline is first cut into segments of at most ``segment_m``, so that a corner is rounded on that
    scale whatever the length of its edges.
    """
    out = []
    for p in _polygons(shapely.segmentize(geom, float(segment_m)) if segment_m else geom):
        if len(p.exterior.coords) < 4:
            continue
        holes = [_chaikin_ring(r.coords, iterations) for r in p.interiors if len(r.coords) >= 4]
        out.append(shapely.make_valid(Polygon(_chaikin_ring(p.exterior.coords, iterations), holes)))
    return _polygonal(unary_union(out)) if out else geom


def tidy_area(area, land, site, merge_m=500.0, round_m=200.0):
    """``area`` with close pieces merged, outlines smoothed, holes filled, inside ``land`` (module docstring).

    Pieces closer than 2 x ``merge_m`` merge (grown by ``merge_m`` and shrunk back, which also fills the
    notches of the 1 km blocks); holes are filled; the outline is simplified to ``PRE_SIMPLIFY_M``, smoothed
    (Chaikin) and its narrow spikes rounded off (an opening by ``round_m``); then cut to ``land`` (None: no
    limit) and simplified to ``SIMPLIFY_M``. The piece nearest ``site`` is kept even where the rounding would
    take it (a plant's disc narrower than ``round_m``).
    """
    pieces = _polygons(area)
    if not pieces:
        return area
    site = site if isinstance(site, Point) else Point(site)
    out = area
    if merge_m:
        out = out.buffer(float(merge_m), quad_segs=4).buffer(-float(merge_m), quad_segs=4)
    out = smooth(fill_holes(_polygonal(out)).simplify(PRE_SIMPLIFY_M))
    if round_m:
        out = out.buffer(-float(round_m), quad_segs=4).buffer(float(round_m), quad_segs=4)
    if land is not None and not land.is_empty:
        out = out.intersection(land)
        # along the edge of the plant's land (the border with a neighbouring plant, the basin, the country,
        # the circle) the area keeps its own outline: smoothed on both sides, the border between two
        # plants would open a gap that no plant serves (in dense cities a lot of people)
        edge = shapely.intersection(area.boundary, land.boundary.buffer(1.0))
        if not edge.is_empty:
            out = unary_union([out, shapely.intersection(area, edge.buffer(BORDER_BAND_M))])
    out = _polygonal(out)
    own = min(pieces, key=lambda p: p.distance(site))
    if out.is_empty or out.distance(site) > own.distance(site) + float(round_m or 0) + 1.0:
        out = unary_union([out, own])
    return _polygonal(out.simplify(SIMPLIFY_M, preserve_topology=True))


def connect_pieces(area, land, site, crs, width_m, step_m=90.0, dem_files=(), uphill_m_per_m=100.0):
    """``area`` with its pieces joined to the plant at ``site`` along the terrain (module docstring).

    ``area`` (the service area), ``land`` (the land the plant may use, holding ``area``) and ``site``
    are in the metric ``crs``. Returns ``(geometry, number of pieces left out)``.
    """
    from rasterio.features import rasterize
    from scipy.sparse.csgraph import dijkstra

    pieces = _polygons(area)
    if not pieces:
        return area, 0
    min_area = float(step_m) ** 2
    big = [p for p in pieces if p.area >= min_area]
    left_out = len(pieces) - len(big)
    if not big:
        big, left_out = [max(pieces, key=lambda p: p.area)], len(pieces) - 1
    if len(big) == 1:
        return (big[0] if left_out else area), left_out
    pieces = big
    site = site if isinstance(site, Point) else Point(site)
    if land is None or land.is_empty:
        land = unary_union(pieces)
    land = shapely.make_valid(unary_union([land, *pieces]))
    transform, shape, step = _grid(land, step_m)
    # the cells wholly inside the land (a route between their centres stays inside it), and every cell a
    # piece touches
    core = land.buffer(-0.71 * step)
    inside = np.zeros(shape, dtype=bool)
    if not core.is_empty:
        inside = rasterize([(core, 1)], out_shape=shape, transform=transform, fill=0, all_touched=False,
                           dtype="uint8") > 0  # fmt: skip
    shapely.prepare(land)
    label = rasterize(
        [(p, i + 1) for i, p in enumerate(pieces)], out_shape=shape, transform=transform, fill=0, all_touched=True,
        dtype="int32",
    ).ravel()
    first = int(np.argmin([p.distance(site) for p in pieces]))
    own = []
    for i, p in enumerate(pieces):
        cells_i = np.flatnonzero(label == i + 1)
        if len(cells_i) == 0:  # thinner than the grid: the cell under it
            row, col = _cell(transform, shape, site if i == first else p.representative_point())
            cells_i = np.array([row * shape[1] + col])
            label[cells_i] = i + 1
        own.append(cells_i)
    inside = inside.ravel() | (label > 0)
    elevation = read_elevation(list(dem_files), crs, transform, shape)
    graph, cells, index = _graph(inside.reshape(shape), elevation, step, uphill_m_per_m)
    # the network grows from the plant's own piece: the piece cheapest to join joins it next, on its
    # cheapest route to any part of the network (a piece or a route already there)
    n = shape[0] * shape[1]
    cost = np.full(n, np.inf)
    nxt = np.full(n, -1, dtype=np.int64)
    joined = np.zeros(n, dtype=bool)

    def grow(new_cells, limit):
        joined[new_cells] = True
        dist, pred, _ = dijkstra(
            graph, directed=True, indices=index[new_cells], return_predecessors=True, min_only=True, limit=limit
        )
        better = dist < cost[cells]
        cost[cells[better]] = dist[better]
        has = better & (pred >= 0)
        nxt[cells[has]] = cells[pred[has]]
        nxt[cells[better & (pred < 0)]] = -1

    grow(own[first], np.inf)
    network = pieces[first]
    todo = [i for i in range(len(pieces)) if i != first]
    width = shape[1]
    while todo:
        best = [own[i][np.argmin(cost[own[i]])] for i in todo]
        j = int(np.argmin([cost[k] for k in best]))
        i, k = todo.pop(j), best[j]
        if not np.isfinite(cost[k]):
            left_out += 1 + len(todo)  # none of the rest can be reached either
            break
        path = [k]
        while not joined[path[-1]] and nxt[path[-1]] >= 0:
            path.append(int(nxt[path[-1]]))
        rows, cols = np.divmod(np.asarray(path), width)
        xs, ys = _centres(transform, rows, cols)
        parts = [shapely.shortest_line(pieces[i], Point(xs[0], ys[0])),
                 shapely.shortest_line(Point(xs[-1], ys[-1]), network)]  # fmt: skip
        if len(path) > 1:
            line = LineString(np.column_stack([xs, ys]))
            smooth = line.simplify(step)
            parts.append(smooth if land.contains(smooth) else line)
        route = shapely.line_merge(unary_union([p for p in parts if p is not None and p.length > 0]))
        joins = [network, pieces[i]]
        if not route.is_empty:
            # round ends and joins: the strip's pieces overlap where the route turns or meets the network
            joins.append(route.buffer(0.5 * float(width_m), quad_segs=2))
        network = unary_union(joins)
        if todo:
            remaining = max(cost[own[t]].min() for t in todo)
            grow(np.unique(np.concatenate([own[i], np.asarray(path, dtype=np.int64)])), remaining)
    return shapely.make_valid(network.buffer(0)), left_out
