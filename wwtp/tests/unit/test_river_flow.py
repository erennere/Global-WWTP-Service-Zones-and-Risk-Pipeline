"""River flow from WaterGAP 3 pins (wwtp.data_merge.river_flow), on a made-up network at 15 arc-seconds.

The window is 3 x 4 WaterGAP 3 cells (5 arc-minutes = 20 x 20 cells of 15 arc-seconds), from 10°E, 50°N. A main
river runs east along row 30 (the middle row of WaterGAP 3 cells) and leaves the window at the east edge. In each
WaterGAP 3 cell of the top and bottom rows the water runs to the cell's middle column, then down (up) that column
to the main river; in the middle row it runs straight to the main river. The window's outer ring drains out of
the window. WaterGAP 3's flow of a cell is the gain of its land times the upstream area of its exit on this
network, so the pins agree with our rivers.
"""

import numpy as np
import pytest

from wwtp.data_merge import discharge as dis
from wwtp.data_merge import river_flow as rf

pytestmark = pytest.mark.unit

RES = dis.RES_15S
WEST, NORTH = 10.0, 50.0
H, W, K = 60, 80, 20  # rows, columns, cells per 5 arc-minute cell
MAIN = 30
CFG = {"min_anchor_km2": 0.0, "keep_loss_share": 0.5, "max_runoff_mm_year": 3000, "max_rounds": 4}
E, S, N, WW = 1, 4, 64, 16


def network():
    d = np.zeros((H, W), np.uint8)
    for r in range(H):
        for c in range(W):
            mid = (c // K) * K + K // 2
            if r == MAIN:
                d[r, c] = E
            elif r < K or r >= 2 * K:  # top / bottom WaterGAP 3 rows: to the middle column, then to the river
                d[r, c] = (E if c < mid else WW) if c != mid else (S if r < MAIN else N)
            else:
                d[r, c] = S if r < MAIN else N
    d[0, :], d[-1, :], d[:, 0], d[:, -1] = N, S, WW, E  # the outer ring leaves the window
    d[MAIN, :] = E
    d[MAIN, 0] = WW  # the main river starts in the window
    return d


def upstream_area(d):
    order = rf.levels(rf.downstream(d), np.ones(d.size, bool))
    area = np.repeat(rf.cell_areas(NORTH, RES, H), W)[:, None].copy()
    rf.accumulate(order, area)
    return area[:, 0].reshape(d.shape)


def watergap(d, gain_by_row):
    """WaterGAP 3 cells of the window; flow of a cell = gain (m³/s per km², months) x upstream area of its exit,
    exits found as the engine does."""
    upa = upstream_area(d)
    ds = rf.downstream(d)
    rows, cols = np.arange(3), np.arange(4)
    row5 = np.repeat(rows, 4) + round((90 - NORTH) * 12)
    col5 = np.tile(cols, 3) + round((WEST + 180) * 12)
    q = np.zeros((12, 12))
    flow = np.zeros((H * W, 12))
    flow[:] = rf.cell_areas(NORTH, RES, H).repeat(W)[:, None] * gain_by_row[np.arange(H * W) // W // K]
    order = rf.levels(ds, np.ones(H * W, bool))
    rf.accumulate(order, flow)
    flow = flow.reshape(H, W, 12)
    for i in range(12):
        r, c = divmod(i, 4)
        block = upa[r * K : (r + 1) * K, c * K : (c + 1) * K]
        cell = ds.reshape(H, W)[r * K : (r + 1) * K, c * K : (c + 1) * K]
        rr, cc = np.mgrid[r * K : (r + 1) * K, c * K : (c + 1) * K]
        leaves = (cell < 0) | ((cell // W) // K != r) | ((cell % W) // K != c)
        j = np.argmax(np.where(leaves, block, -1))
        q[i] = flow[rr.flat[j], cc.flat[j]]
    grid = np.arange(12).reshape(3, 4)
    wg = {"row5": row5, "col5": col5, "q": q.astype("float32"), "grid": grid, "r0": int(row5.min()),
          "c0": int(col5.min()), "years": [2020]}  # fmt: skip
    return wg, upa, flow


def test_flows_follow_watergap_where_networks_agree():
    d = network()
    gain = np.tile(np.linspace(0.005, 0.015, 12), (3, 1))  # m³/s per km², the same land everywhere
    wg, upa, truth = watergap(d, gain)
    out = rf.flow_window(d, upa, WEST, NORTH, RES, wg, None, None, CFG)
    inner = (slice(1, H - 1), slice(1, W - 1))
    np.testing.assert_allclose(out["mean"][inner], truth.mean(axis=2)[inner], rtol=1e-4)
    np.testing.assert_allclose(out["low"][inner], truth.min(axis=2)[inner], rtol=1e-4)
    assert out["pins"]["dropped_loss"] == out["pins"]["dropped_high"] == 0
    assert (out["flag"][inner] == rf.WG3).all()


def test_low_flow_is_the_rivers_driest_month_not_the_sum_of_driest_months():
    d = network()
    season = np.sin(np.linspace(0, 2 * np.pi, 12, endpoint=False))
    gain = np.vstack([0.01 * (1 + 0.8 * season), 0.01 * np.ones(12), 0.01 * (1 - 0.8 * season)])
    wg, upa, truth = watergap(d, gain)
    out = rf.flow_window(d, upa, WEST, NORTH, RES, wg, None, None, CFG)
    end = (MAIN, 3 * K - 1)  # a main-river pin
    np.testing.assert_allclose(out["low"][end], truth[end].min(), rtol=1e-4)
    top, bottom = (K - 1, K // 2), (2 * K, K // 2)  # two tributaries with opposite seasons
    assert out["low"][end] > out["low"][top] + out["low"][bottom]


def test_a_pin_on_the_wrong_river_is_dropped_and_the_next_one_holds():
    d = network()
    wg, upa, truth = watergap(d, np.full((3, 12), 0.01))
    q = wg["q"].copy()
    wg["q"][5], wg["q"][1] = q[1], q[5]  # WaterGAP 3 sends the main river through the top cell above it
    cfg = CFG | {"max_runoff_mm_year": 1000}  # the land gains 315 mm a year here; the top cell would gain 1,600
    out = rf.flow_window(d, upa, WEST, NORTH, RES, wg, None, None, cfg)
    assert out["pins"]["dropped_loss"] >= 1 and out["pins"]["dropped_high"] >= 1
    pin = (MAIN, 3 * K - 1)  # the next main-river pin downstream
    np.testing.assert_allclose(out["mean"][pin], truth[pin].mean(), rtol=1e-4)


def test_water_from_outside_the_window_or_watergap3_is_flagged():
    d = network()
    d[MAIN, 0] = E  # the main river now enters from the west edge
    wg, upa, _ = watergap(d, np.full((3, 12), 0.01))
    wg["grid"][1, 0] = -1  # the first main-river cell is outside WaterGAP 3
    fallback = np.full((H, W), 0.02)
    out = rf.flow_window(d, upa, WEST, NORTH, RES, wg, fallback, None, CFG)
    assert out["flag"][MAIN, 5] == rf.HYDRORIVERS and np.isnan(out["low"][MAIN, 5])
    assert out["flag"][MAIN, K + 2] == rf.OPEN  # downstream, before the next pin
    assert out["flag"][MAIN, 2 * K + 2] == rf.WG3  # past the next pin
    assert out["mean"][MAIN, 5] == pytest.approx(0.02 * upa[MAIN, 5], rel=1e-5)  # its own upstream area


def test_no_watergap3_gives_the_fallback_only():
    d = network()
    upa = upstream_area(d)
    out = rf.flow_window(d, upa, WEST, NORTH, RES, None, np.full((H, W), 0.01), None, CFG)
    np.testing.assert_allclose(out["mean"][MAIN, W - 2], 0.01 * upa[MAIN, W - 2], rtol=1e-4)
    assert (out["flag"] == rf.HYDRORIVERS).all() and out["pins"]["pins"] == 0


def test_the_tiles_upstream_area_follows_their_directions_and_takes_the_water_coming_in():
    # a window of 2 x 4 cells in a ring of one cell; everything drains east. The tiles' own accumulation (several
    # directions per cell) is 99 everywhere: inside the window it counts for nothing
    d = np.full((4, 6), E, np.uint8)
    own = np.full((4, 6), 99.0, np.float32)
    own[1, 0] = 10.0  # a river coming in from the west
    d[0, 2], own[0, 2] = S, 7.0  # a creek coming in from the north
    d[2, 0] = N  # drains into the ring: comes in through the ring cell (1, 0) and its 10 km² already
    top = 50.0 + dis.RES_3S
    upa = rf.routed_upa(d, own, top, dis.RES_3S)
    a1, a2 = rf.cell_areas(top, dis.RES_3S, 4)[1:3]
    assert upa.shape == (2, 4)
    assert upa[0].tolist() == pytest.approx([10 + a1, 17 + 2 * a1, 17 + 3 * a1, 17 + 4 * a1])
    assert upa[1].tolist() == pytest.approx([a2, 2 * a2, 3 * a2, 4 * a2])
