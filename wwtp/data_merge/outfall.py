"""The plant's outfall in the release: reported first, where the wastewater goes, the dilution outfall, a canal flag
and the reported effluent (one-time stage outfall_release; release_export computes the same for every new release).

Settings: config.yaml, section ``outfall``, with discharge_validation (the real outfalls), discharge_dilution (the
dilution outfall and the effluent; discharge, river_flow) and osm_canals (the canals). Command:
``python -m wwtp.data_merge.outfall release [--dry-run]``: the columns added to both layers of the existing release
file, in release_export's column order (in place; a second run gives the same file; after discharge_release when
the discharge columns change). ``--dry-run`` prints the report and writes nothing.

Hanh Nguyen's points (3 Dec 2026; Eren: build them). Per plant:

1. Outfall (OUT_*). A reported outfall first (OUT_SOURCE UWWTD, US_NPDES or CA_WSER): the plant's real outfalls as
   discharge_validation links them (UWWTD by uwwCode, Canada WSER by facility ID, US ICIS-NPDES by the permit
   holder's location), beyond ``at_plant_m`` of the plant and of its reported location and within
   ``max_outfall_km``; one into surface water before one on land (``land_kinds``), then the one nearest to the
   plant. Its reach is the HydroRIVERS reach nearest to it within ``snap_m`` (none farther: a stream too small for
   HydroRIVERS, or no river). Otherwise the calculated outfall (OUT_SOURCE modelled): the dilution outfall of step 4
   (Eren, 9 Dec 2026; before: the first river downhill). OUT_FLAG says which: reported or calculated. OUT_LON /
   OUT_LAT / OUT_WKB the outfall's point (WKB as hex text, as FIRST_WKB), OUT_ID names the reported outfall (UWWTD
   dcpCode; permit or facility / point otherwise), OUT_DIST_KM its distance from the plant, OUT_N_REPORTED the
   plant's reported outfalls away from it.
2. Where the wastewater goes (DEST_CODE, DEST_SOURCE). closed: the plant is reported closed (UWWTD uwwState in
   ``uwwtd_closed_states``, HydroWASTE STATUS in ``hydrowaste_closed_status``); its wastewater goes elsewhere.
   Else reported (``reported_destinations``: UWWTD's water body type of the chosen outfall, or of one reported at
   the plant itself; on land refined by its use, ``land_uses``; without a type: river where a reach was found
   within ``snap_m``, else the sea where the dilution outfall is at the sea, else river). Else modelled, from the
   dilution outfall (``dilution_destination``): river, lake, sea, inland_sink, or unresolved (no outfall found).
3. HYRIV_ID / RIVER_DIS: the reach of the outfall and its DIS_AV_CMS (discharge's own stay in FIRST_* / LARGE_*).
4. The dilution outfall (discharge_dilution.assign_dilution; Eren, 8-9 Dec 2026), the calculated outfall of step 1:
   where the river dilutes the plant's effluent at least df_min times, within the path cap of its size; a plant
   serving at least ``large_plant_people`` goes to the largest river downstream within ``large_plant_km``. DIL_CODE
   how it was found (riverbank, flow_path, lake_or_coast, cap_reached, heavy_adjacent, large_plant, sink, no_data,
   error), DIL_WATER what it discharges into (river, lake, sea, sink, none), DIL_HYRIV_ID its HydroRIVERS reach
   (river or lake, within discharge_dilution's ``reach_snap_m``) and DIL_RIVER_DIS that reach's DIS_AV_CMS, DIL_LON
   / DIL_LAT / DIL_WKB its point, DIL_DIST_KM its distance from the plant, for every plant (also where a reported
   outfall is the release's). The validation compares it with the real outfalls (candidate dilution;
   outfall_area_check by plant size). W_M3S: the modelled effluent (step 1 of discharge_dilution).
5. Canal flag (osm_canals): CANAL_PLANT_M and CANAL_M, the distance from the plant and from the outfall to the
   nearest OpenStreetMap canal or drain within ``canal_search_m``. CANAL_FLAG: a reported outfall within
   ``canal_on_m`` of one (it discharges into it); a calculated one when a canal lies within ``canal_near_m`` of the
   plant and nearer to it than its outfall (the water may reach the canal first). CANAL_TYPE: that canal's kind.
6. Reported effluent: W_REPORTED_M3S, W_REPORTED_SRC: UWWTD's uwwWasteWaterTreated (m³ a year, a day for the
   reporters of ``uwwtd_daily_volume``; the first call with a value above 0), else HydroWASTE's WASTE_DIS (m³ a
   day) where it is reported (``hydrowaste_reported_quality``) and its plant lies within ``hydrowaste_link_km``.
   W_M3S stays the modelled effluent; the check (``paths.effluent_check``): W_M3S over W_REPORTED_M3S by source,
   country and plant size.

Report (``paths.report``): counts per outfall source, destination, canal flag and kind, reported effluent source,
the dilution outfall's code and water.
"""

from __future__ import annotations

import argparse
import logging
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from pyproj import Geod

from ..utils import atomic_output, configure_logging
from . import discharge as dis
from . import discharge_dilution as dil
from . import discharge_validation as dv
from . import osm_canals

logger = logging.getLogger(__name__)
GEOD = Geod(ellps="WGS84")

OUT_COLUMNS = ["OUT_SOURCE", "OUT_FLAG", "OUT_ID", "OUT_LON", "OUT_LAT", "OUT_WKB", "OUT_DIST_KM", "OUT_N_REPORTED",
               "DEST_CODE", "DEST_SOURCE"]  # fmt: skip
# The dilution outfall (step 4); its point also as WKB (hex text), as discharge's FIRST_WKB
DIL_COLUMNS = ["DIL_CODE", "DIL_WATER", "DIL_HYRIV_ID", "DIL_RIVER_DIS", "DIL_LON", "DIL_LAT", "DIL_WKB",
               "DIL_DIST_KM"]  # fmt: skip
EFFLUENT_COLUMNS = ["W_M3S", "W_REPORTED_M3S", "W_REPORTED_SRC"]
CANAL_COLUMNS = ["CANAL_FLAG", "CANAL_TYPE", "CANAL_M", "CANAL_PLANT_M"]
# Every column this stage writes; it also sets HYRIV_ID and RIVER_DIS (the outfall's reach)
COLUMNS = [*OUT_COLUMNS, *DIL_COLUMNS, *EFFLUENT_COLUMNS, *CANAL_COLUMNS]
REACH_COLUMNS = ["HYRIV_ID", "RIVER_DIS"]
# The plant's columns: country and effluent (discharge_dilution), its links to the reported data
LINK_COLUMNS = ["uwwCode", "SOURCE_DS", "SOURCE_ID", "HW_WASTE_ID"]
MODELLED, REPORTED, CALCULATED = "modelled", "reported", "calculated"
# DEST_CODE set here (the reported ones come from the config)
RIVER, LAKE, SEA, INLAND_SINK, CLOSED, UNRESOLVED = "river", "lake", "sea", "inland_sink", "closed", "unresolved"
# The dilution outfall's water (DIL_WATER) as a modelled destination, and as discharge's path type (an untyped
# reported outfall without a reach goes to the sea where the dilution outfall does)
WATER_DESTINATION = {"river": RIVER, "lake": LAKE, "sea": SEA, "sink": INLAND_SINK}
WATER_TYPE = {"river": dis.RIVER, "lake": dis.RIVER, "sea": dis.SEA, "sink": dis.INLAND_SINK}


# --------------------------------------------------------------------------- #
# Reported outfalls                                                           #
# --------------------------------------------------------------------------- #
def choose_reported(truth, cfg):
    """Per plant (index: plant) the reported outfall of step 1 among those away from the plant: surface water before
    land (``land_kinds``), then the nearest to the plant. Also, per plant, the outfall reported at the plant itself
    (its type tells where the wastewater goes when no outfall lies away from it)."""

    def first(rows):
        if rows.empty:
            return rows.set_index("plant")
        rows = rows.assign(_land=rows["kind"].isin(cfg["land_kinds"]).to_numpy())
        rows = rows.sort_values(["plant", "_land", "plant_m"], kind="stable")
        return rows.drop_duplicates("plant").drop(columns="_land").set_index("plant")

    at = truth["at_plant"].astype(bool) if len(truth) else pd.Series(dtype=bool)
    return first(truth[~at]), first(truth[at])


def destination_of(kind, use, reach, modelled, cfg):
    """DEST_CODE of reported outfalls: their water body type (``reported_destinations``), on land their use
    (``land_uses``); without a type: river where a reach was found, else sea where the calculated outfall is at the
    sea (``modelled``: discharge's path types), else river."""
    kind = pd.Series(kind, dtype=object).fillna("").astype(str).str.upper().to_numpy()
    use = pd.Series(use, dtype=object).fillna("").astype(str).str.upper().to_numpy()
    reach = np.asarray(reach, dtype=float)
    modelled = np.asarray(modelled, dtype=object)
    known = cfg["reported_destinations"]
    out = np.array([known[k] if k in known else "" for k in kind], dtype=object)
    on_land = np.isin(kind, list(cfg["land_kinds"]))
    for code, label in cfg["land_uses"].items():
        out[on_land & (use == code)] = label
    untyped = out == ""
    out[untyped] = np.where(np.isfinite(reach[untyped]), RIVER, np.where(modelled[untyped] == SEA, SEA, RIVER))
    return out


def dilution_destination(water):
    """DEST_CODE of the calculated outfall from the dilution outfall's water (DIL_WATER): river, lake, sea,
    inland_sink; unresolved where it found none (no data, an error)."""
    water = pd.Series(water, dtype=object).fillna("").astype(str).to_numpy()
    return np.array([WATER_DESTINATION[w] if w in WATER_DESTINATION else UNRESOLVED for w in water], dtype=object)


def dilution_type(water):
    """discharge's path type (river, sea, inland_sink, none) of the dilution outfall's water (a lake: river)."""
    water = pd.Series(water, dtype=object).fillna("").astype(str).to_numpy()
    return np.array([WATER_TYPE[w] if w in WATER_TYPE else dis.NONE for w in water], dtype=object)


# --------------------------------------------------------------------------- #
# Reported plants: closure and effluent                                       #
# --------------------------------------------------------------------------- #
def uwwtd_plants(vcfg, daily):
    """Per uwwCode: uwwState (the first call that has the plant) and uwwWasteWaterTreated in m³ a year (the first
    call with a value above 0; times 365.25 for reporters in ``daily``, which report a volume a day). Calls whose zip
    is not there are left out (discharge_validation lists them)."""
    states, treated = {}, {}
    daily = {str(c).upper() for c in daily}
    for call in vcfg["uwwtd_calls"]:
        path = os.path.join(vcfg["paths"]["uwwtd_dir"], call["file"])
        if not os.path.exists(path):
            logger.warning("UWWTD %s not there: its plants' state and treated volume left out", call["file"])
            continue
        q = dv.read_table(path, call["plants"], vcfg)
        dv.need(q, ["uwwcode", "uwwstate", "uwwwastewatertreated"], call["plants"])
        code = dv.codes(q["uwwcode"])
        state = dv.codes(q["uwwstate"])
        volume = pd.to_numeric(q["uwwwastewatertreated"], errors="coerce")
        for c, s in zip(code, state):
            if c and c not in states:
                states[c] = s
        for c, v in zip(code, volume):
            if c and c not in treated and np.isfinite(v) and v > 0:
                treated[c] = float(v) * (365.25 if c[:2].upper() in daily else 1.0)
    return states, treated


def hydrowaste_records(points, cfg):
    """Each plant's HydroWASTE record (STATUS, WASTE_DIS m³/day, QUAL_WASTE) by HW_WASTE_ID, where its plant lies
    within ``hydrowaste_link_km`` of ours (NaN / None elsewhere)."""
    dcfg = cfg["dilution"]
    hw = dil.read_hydrowaste(dcfg["paths"]["hydrowaste"], dcfg["hydrowaste_encoding"],
                             ["WASTE_ID", "LAT_WWTP", "LON_WWTP", "STATUS", "WASTE_DIS", "QUAL_WASTE"])  # fmt: skip
    rows = hw.drop_duplicates("WASTE_ID").set_index("WASTE_ID").reindex(dis.reach_ids(points["HW_WASTE_ID"]))
    has = rows["LAT_WWTP"].notna().to_numpy()
    far = np.zeros(len(points), bool)
    if has.any():
        dist = GEOD.inv(points.geometry.x.to_numpy()[has], points.geometry.y.to_numpy()[has],
                        rows["LON_WWTP"].to_numpy(float)[has], rows["LAT_WWTP"].to_numpy(float)[has])[2]  # fmt: skip
        far[np.flatnonzero(has)[dist > float(cfg["hydrowaste_link_km"]) * 1000]] = True
    linked = has & ~far
    if far.any():
        logger.info("HydroWASTE: %d plants carry the ID of a plant farther than %g km: not linked", int(far.sum()),
                    float(cfg["hydrowaste_link_km"]))  # fmt: skip
    return pd.DataFrame({"status": np.where(linked, rows["STATUS"].astype(object).to_numpy(), None),
                         "waste_dis": np.where(linked, pd.to_numeric(rows["WASTE_DIS"], errors="coerce"), np.nan),
                         "qual_waste": np.where(linked, pd.to_numeric(rows["QUAL_WASTE"], errors="coerce"), np.nan)},
                        index=points.index)  # fmt: skip


def reported_plants(points, cfg):
    """Per plant: closed (bool), W_REPORTED_M3S and W_REPORTED_SRC (UWWTD first, then HydroWASTE's reported)."""
    states, treated = uwwtd_plants(cfg["validation"], cfg["uwwtd_daily_volume"])
    code = points["uwwCode"].astype(object).where(points["uwwCode"].notna(), None)
    code = [str(c).strip() if c is not None else None for c in code]
    hw = hydrowaste_records(points, cfg)
    closed_states = {str(s) for s in cfg["uwwtd_closed_states"]}
    closed = np.array([c in states and states[c] in closed_states for c in code], bool)
    closed |= hw["status"].isin(cfg["hydrowaste_closed_status"]).to_numpy()
    uwwtd = np.array([treated[c] / (365.25 * 86400) if c in treated else np.nan for c in code], dtype=float)
    reported = (hw["qual_waste"] == int(cfg["hydrowaste_reported_quality"])) & (hw["waste_dis"] > 0)
    hydrowaste = np.where(reported, hw["waste_dis"] / 86400, np.nan)
    w = np.where(np.isfinite(uwwtd), uwwtd, hydrowaste)
    source = np.where(np.isfinite(uwwtd), "UWWTD", np.where(np.isfinite(hydrowaste), "HydroWASTE", None))
    return pd.DataFrame({"closed": closed, "W_REPORTED_M3S": w, "W_REPORTED_SRC": source.astype(object)},
                        index=points.index)  # fmt: skip


# --------------------------------------------------------------------------- #
# The dilution outfall                                                        #
# --------------------------------------------------------------------------- #
def wkb_hex(lon, lat):
    """Points as WKB, hex text (none where a coordinate is missing), as discharge's FIRST_WKB."""
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    has = np.isfinite(lon) & np.isfinite(lat)
    out = np.full(len(lon), None, dtype=object)
    out[has] = shapely.to_wkb(shapely.points(lon[has], lat[has]), hex=True)
    return out


def dilution_outfall(points, px, py, table, dcfg):
    """DIL_COLUMNS and W_M3S (the effluent, m³/s) per plant, index 0..n-1: the dilution outfall
    (``discharge_dilution.assign_dilution``) with its reach's DIS_AV_CMS (``table``: discharge's reach table), its
    point as WKB and its distance from the plant (``px``, ``py``; km)."""
    found = dil.assign_dilution(points, dcfg).reset_index(drop=True)
    lon, lat = found["DIL_LON"].to_numpy(float), found["DIL_LAT"].to_numpy(float)
    reach = found["DIL_HYRIV_ID"].to_numpy(float)
    out = pd.DataFrame(index=found.index)
    out["DIL_CODE"], out["DIL_WATER"] = found["DIL_CODE"].to_numpy(object), found["DIL_WATER"].to_numpy(object)
    out["DIL_HYRIV_ID"] = pd.array(pd.Series(reach).round(), dtype="Int64")
    out["DIL_RIVER_DIS"] = dv.flows(reach, table)
    out["DIL_LON"], out["DIL_LAT"] = lon, lat
    has = np.isfinite(lon) & np.isfinite(lat)
    out["DIL_WKB"] = wkb_hex(lon, lat)
    dist = np.full(len(out), np.nan)
    both = has & np.isfinite(px) & np.isfinite(py)
    if both.any():
        dist[both] = GEOD.inv(px[both], py[both], lon[both], lat[both])[2] / 1000
    out["DIL_DIST_KM"] = np.round(dist, 3)
    out["W_M3S"] = found["DIL_W"].to_numpy(float)
    return out


# --------------------------------------------------------------------------- #
# Every plant                                                                 #
# --------------------------------------------------------------------------- #
def release_columns(plants, cfg):
    """COLUMNS and REACH_COLUMNS for every plant, index as ``plants``.

    ``plants``: GeoDataFrame with ISO_2, LINK_COLUMNS and discharge_dilution's ``size_column``, ``category_column``,
    ``footprint_area_column``. ``cfg``: ``outfall_config()``."""
    vcfg, dcfg = cfg["validation"], cfg["dilution"]
    points = plants.to_crs(4326).reset_index(drop=True)
    points["WASTE_ID"] = np.arange(len(points))  # for the truth table only
    for column in LINK_COLUMNS:
        points[column] = points[column].astype(object).where(points[column].notna(), None)
    n = len(points)
    valid = (points.geometry.notna() & ~points.geometry.is_empty).to_numpy()
    px, py = np.full(n, np.nan), np.full(n, np.nan)
    px[valid], py[valid] = points.geometry[valid].x.to_numpy(), points.geometry[valid].y.to_numpy()
    table = dis.reach_table(dcfg["discharge"])

    # 4 first: the dilution outfall (the calculated outfall) and the modelled effluent
    dil_out = dilution_outfall(points, px, py, table, dcfg)

    # 1. the calculated outfall: the dilution outfall
    lon, lat = dil_out["DIL_LON"].to_numpy(float).copy(), dil_out["DIL_LAT"].to_numpy(float).copy()
    reach = pd.to_numeric(dil_out["DIL_HYRIV_ID"], errors="coerce").to_numpy(float)
    modelled_type = dilution_type(dil_out["DIL_WATER"])
    dest = dilution_destination(dil_out["DIL_WATER"])
    dest_source = np.full(n, MODELLED, dtype=object)
    out_source = np.full(n, MODELLED, dtype=object)
    out_id = np.full(n, None, dtype=object)

    # ... the reported one first
    truth, sources = dv.linked_truth(points, vcfg)
    with pd.option_context("display.width", 200):
        logger.info("reported outfalls:\n%s", sources.to_string(index=False))
    away, at_plant = choose_reported(truth, cfg)
    n_reported = np.zeros(n, int)
    if len(truth):
        counts = truth[~truth["at_plant"].astype(bool)].groupby("plant").size()
        n_reported[counts.index.to_numpy(int)] = counts.to_numpy()
    if len(at_plant):  # a type reported at the plant itself: where the wastewater goes, at the calculated point
        idx = at_plant.index.to_numpy(int)
        dest[idx] = destination_of(at_plant["kind"], at_plant[dv.USE], reach[idx], modelled_type[idx], cfg)
        dest_source[idx] = REPORTED
    if len(away):
        idx = away.index.to_numpy(int)
        lon[idx], lat[idx] = away["lon"].to_numpy(float), away["lat"].to_numpy(float)
        reach[idx] = dis.reach_ids(away["true_reach"])
        dest[idx] = destination_of(away["kind"], away[dv.USE], reach[idx], modelled_type[idx], cfg)
        dest_source[idx], out_source[idx] = REPORTED, away["source"].to_numpy(object)
        keys, codes = away["key"].astype(str).to_numpy(), away["outfall"].astype(str).to_numpy()
        out_id[idx] = np.where(away["source"].to_numpy() == "UWWTD", codes,
                               np.char.add(np.char.add(keys.astype(str), "/"), codes.astype(str)))  # fmt: skip

    # 2. ... unless the plant is reported closed
    reported = reported_plants(points, cfg)
    closed = reported["closed"].to_numpy()
    dest[closed], dest_source[closed] = CLOSED, REPORTED

    out = pd.DataFrame(index=range(n))
    is_reported = out_source != MODELLED
    out["OUT_SOURCE"] = out_source
    out["OUT_FLAG"] = np.where(is_reported, REPORTED, CALCULATED).astype(object)
    out["OUT_ID"] = out_id
    out["OUT_LON"], out["OUT_LAT"] = lon, lat
    out["OUT_WKB"] = wkb_hex(lon, lat)
    has_point = np.isfinite(lon) & np.isfinite(lat) & valid
    dist_km = np.full(n, np.nan)
    if has_point.any():
        dist_km[has_point] = GEOD.inv(px[has_point], py[has_point], lon[has_point], lat[has_point])[2] / 1000
    out["OUT_DIST_KM"] = np.round(dist_km, 3)
    out["OUT_N_REPORTED"] = n_reported
    out["DEST_CODE"], out["DEST_SOURCE"] = dest, dest_source

    # 3. the outfall's reach
    out["HYRIV_ID"] = pd.array(pd.Series(reach).round(), dtype="Int64")
    out["RIVER_DIS"] = dv.flows(reach, table)

    # 4. the dilution outfall's own columns, the modelled effluent
    for column in DIL_COLUMNS:
        out[column] = dil_out[column].to_numpy()
    out["W_M3S"] = dil_out["W_M3S"].to_numpy()

    # 5. the canal flag
    ccfg = cfg["canals"]
    search = float(cfg["canal_search_m"])
    at_plant_canal = osm_canals.nearest(px, py, search, ccfg)
    at_outfall_canal = osm_canals.nearest(np.where(has_point, lon, np.nan), np.where(has_point, lat, np.nan),
                                          search, ccfg)  # fmt: skip
    out["CANAL_M"] = np.round(at_outfall_canal["m"].to_numpy(float), 1)
    out["CANAL_PLANT_M"] = np.round(at_plant_canal["m"].to_numpy(float), 1)
    on_canal = is_reported & (out["CANAL_M"].to_numpy() <= float(cfg["canal_on_m"]))
    plant_m = out["CANAL_PLANT_M"].to_numpy()
    nearer = ~np.isfinite(dist_km) | (plant_m < dist_km * 1000)
    near_canal = ~is_reported & (plant_m <= float(cfg["canal_near_m"])) & nearer
    out["CANAL_FLAG"] = on_canal | near_canal
    out["CANAL_TYPE"] = np.where(on_canal, at_outfall_canal["kind"].to_numpy(object),
                                 np.where(near_canal, at_plant_canal["kind"].to_numpy(object), None))  # fmt: skip

    # 6. the reported effluent
    out["W_REPORTED_M3S"] = reported["W_REPORTED_M3S"].to_numpy()
    out["W_REPORTED_SRC"] = reported["W_REPORTED_SRC"].to_numpy()
    logger.info("outfalls: %s; destinations: %s; canal flag: %d; reported effluent: %s",
                out["OUT_FLAG"].value_counts().to_dict(),
                (out["DEST_CODE"] + " (" + out["DEST_SOURCE"] + ")").value_counts().to_dict(),
                int(out["CANAL_FLAG"].sum()), out["W_REPORTED_SRC"].value_counts().to_dict())  # fmt: skip
    out.index = plants.index
    return out[[*COLUMNS, *REACH_COLUMNS]]


# --------------------------------------------------------------------------- #
# Reports                                                                     #
# --------------------------------------------------------------------------- #
def effluent_check(out, iso2, people, cfg):
    """Modelled effluent (W_M3S) over the reported (W_REPORTED_M3S), plants with both above 0: per group (all, source,
    country with at least ``effluent_min_plants``, plant size) the plants, the median ratio and its quartiles, the
    share within ``effluent_factor``, and the median litres per person and day of both (people: ``people``)."""
    d = pd.DataFrame({"w": out["W_M3S"].to_numpy(float), "r": out["W_REPORTED_M3S"].to_numpy(float),
                      "source": out["W_REPORTED_SRC"].to_numpy(object), "country": np.asarray(iso2, dtype=object),
                      "people": np.asarray(people, dtype=float)})  # fmt: skip
    d = d[(d["w"] > 0) & (d["r"] > 0)]
    d["log_ratio"] = np.log10(d["w"] / d["r"])
    per = np.where(d["people"] > 0, 86400 * 1000 / d["people"], np.nan)
    d["reported_l"], d["modelled_l"] = d["r"] * per, d["w"] * per
    breaks = [float(b) for b in cfg["effluent_size_breaks"]]
    labels = [f"<{breaks[0]:g}"] + [f"{a:g}-{b:g}" for a, b in zip(breaks[:-1], breaks[1:])] + [f">={breaks[-1]:g}"]
    d["size"] = pd.cut(d["people"], [-np.inf, *breaks, np.inf], labels=labels, right=False).astype(str)
    factor = np.log10(float(cfg["effluent_factor"]))
    groups = [("all", "all", d)] + [("source", k, g) for k, g in d.groupby("source")]
    groups += [("country", k, g) for k, g in d.groupby("country") if len(g) >= int(cfg["effluent_min_plants"])]
    groups += [("people served", k, g) for k, g in d.groupby("size")]
    rows = [{"group": group, "value": value, "plants": len(g),
             "median_modelled_over_reported": 10 ** g["log_ratio"].median(),
             "p25": 10 ** g["log_ratio"].quantile(0.25), "p75": 10 ** g["log_ratio"].quantile(0.75),
             f"within_x{cfg['effluent_factor']:g}": (g["log_ratio"].abs() <= factor).mean(),
             "median_reported_l_person_day": g["reported_l"].median(),
             "median_modelled_l_person_day": g["modelled_l"].median()}
            for group, value, g in groups]  # fmt: skip
    return pd.DataFrame(rows)


def release_report(out):
    """Counts per outfall source, destination (with its source), canal flag and kind, reported effluent source, and
    the dilution outfall's code and water."""
    dest = out["DEST_CODE"].astype(str) + " (" + out["DEST_SOURCE"].astype(str) + ")"
    flag = (
        out["CANAL_FLAG"].map({True: "flagged", False: "not flagged"})
        + " ("
        + out["OUT_SOURCE"].where(out["OUT_SOURCE"] == MODELLED, REPORTED)
        + ")"
    )
    parts = [s.fillna("none").value_counts().rename("plants").rename_axis("value").reset_index().assign(column=c)
             for c, s in (("OUT_SOURCE", out["OUT_SOURCE"]), ("OUT_FLAG", out["OUT_FLAG"]), ("DEST_CODE", dest),
                          ("CANAL_FLAG", flag),
                          ("CANAL_TYPE", out["CANAL_TYPE"]), ("W_REPORTED_SRC", out["W_REPORTED_SRC"]),
                          ("DIL_CODE", out["DIL_CODE"]), ("DIL_WATER", out["DIL_WATER"]))]  # fmt: skip
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# The existing release file                                                   #
# --------------------------------------------------------------------------- #
def patch_release(cfg, release_cfg, dry_run):
    """COLUMNS and REACH_COLUMNS into both layers of the existing release file, in release_export's column order (in
    place; a second run gives the same file), read at the file's discharge columns; the report and the effluent
    check."""
    path, layers = release_cfg["paths"]["release_filepath"], release_cfg["layers"]
    dcfg = cfg["dilution"]
    needed = ["WASTE_ID", "ISO_2", *LINK_COLUMNS, dcfg["size_column"], dcfg["category_column"],
              dcfg["footprint_area_column"]]  # fmt: skip
    plants = gpd.read_file(path, layer=layers["points"], columns=needed, engine="pyogrio")
    found = release_columns(plants, cfg)
    report = release_report(found)
    check = effluent_check(found, plants["ISO_2"], pd.to_numeric(plants[dcfg["size_column"]], errors="coerce"), cfg)
    with pd.option_context("display.width", 200, "display.max_rows", 800, "display.float_format", "{:.3f}".format):
        print(report.to_string(index=False))
        print(f"\n== effluent: modelled over reported\n{check.to_string(index=False)}")
    if dry_run:
        return found
    order = plants["WASTE_ID"].reset_index(drop=True)
    del plants
    areas = gpd.read_file(path, layer=layers["areas"], engine="pyogrio")
    points = gpd.read_file(path, layer=layers["points"], engine="pyogrio")
    for layer in (areas, points):
        if not layer["WASTE_ID"].reset_index(drop=True).equals(order):
            raise ValueError(f"{path}: the two layers do not hold the same plants in the same order")
    for c in [*COLUMNS, *REACH_COLUMNS]:
        areas[c], points[c] = found[c].set_axis(areas.index), found[c].set_axis(points.index)
    columns = list(release_cfg["columns"])
    areas = areas[[*columns, areas.geometry.name]]
    points = points[[*[c for c in columns if c != "WKT_WWTP"], "WKT_SERVICE_AREA", points.geometry.name]]
    for target, table in ((cfg["paths"]["report"], report), (cfg["paths"]["effluent_check"], check)):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with atomic_output(target) as tmp:
            table.to_csv(tmp, index=False)
    with atomic_output(path) as tmp:
        areas.to_file(tmp, driver="GPKG", layer=layers["areas"], engine="pyogrio")
        points.to_file(tmp, driver="GPKG", layer=layers["points"], engine="pyogrio", mode="a")
    print(f"written: {path}, {cfg['paths']['report']}, {cfg['paths']['effluent_check']}")
    return found


def outfall_config():
    """Section outfall with discharge_validation (with discharge), discharge_dilution (with discharge and
    river_flow: the dilution outfall) and osm_canals, as release_columns takes it."""
    from ..starter import load_config

    dilution = dil.dilution_config()
    validation = load_config(script_name="discharge_validation") | {"discharge": dilution["discharge"]}
    return load_config(script_name="outfall") | {"validation": validation, "dilution": dilution,
                                                  "canals": load_config(script_name="osm_canals")}  # fmt: skip


def main():
    from ..starter import load_config

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["release"])
    parser.add_argument("--dry-run", action="store_true", help="the report only, write nothing")
    args = parser.parse_args()
    patch_release(outfall_config(), load_config(script_name="release_export"), args.dry_run)


if __name__ == "__main__":
    configure_logging()
    main()
