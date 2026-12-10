# Urban and rural served shares: a calibration against JMP urban and rural (9 Dec 2026)

Question (Eren, 9 Dec): the radius rule is calibrated against JMP's **total** share connected to treatment
(`san_sew_sm_t`). Fine where nearly everyone is connected, not where few are: there the connected people
are almost all urban, and a rule that only matches the total can serve the wrong people. Use an urban /
rural layer (GHSL), see how much of the urban and the rural people the service areas cover, and calibrate
against JMP's urban and rural values.

Code: `wwtp/calibration/urban_rural.py`, section `urban_rural`, target `snakemake urban_rural`
(rules `urban_rural_fetch`, `urban_rural_histograms`, `urban_rural_fit`), tests `test_urban_rural.py`.

## How big the issue is (JMP alone, 166 countries with a total, 121 with urban and rural)

Median by connected share (safely managed via sewer, year nearest 2022):

| total connected | countries | total | urban | rural | urban share of people | urban share of the connected |
|---|---|---|---|---|---|---|
| < 20 % | 65 | 1.5 % | 2.9 % | 0.2 % | 44 % | 88 % |
| 20-50 % | 22 | 27 % | 41 % | 6 % | 68 % | 94 % |
| 50-80 % | 16 | 63 % | 74 % | 28 % | 76 % | 87 % |
| 80-95 % | 13 | 88 % | 94 % | 74 % | 78 % | 83 % |
| > 95 % | 5 | 97 % | 99 % | 95 % | 88 % | 88 % |

Examples: India total 5.2 %, urban 13.3 %, rural 0.7 % (92 % of the connected are urban); China 60 / 77 / 30;
Brazil 42 / 47 / 5; Mexico 55 / 62 / 25; South Africa 48 / 68 / 4.5; US 84 / 93 / 40; Germany 95 / 98 / 82.
`total = U urban + (1 - U) rural` holds within 1 pp in every country, so the split adds information on
**which** people, not on how many. 45 countries have no split (most of them above 80 % connected; also VEN,
LBY, LBN, MYS, KWT, QAT): they keep the total.

## Method

- **Stand-in** as in `connection_radius`: WorldPop 2022 at 1 km, each cell to the plant with the smallest
  distance / sqrt(size), served inside `min(r10k (k S / 10,000) ** 0.3, 50 km)`. A cell is served exactly when
  `r10k k ** 0.3 >= t`, `t = distance / (S / 10,000) ** 0.3` (its threshold). The cluster job stores the people
  per (urban rank percentile, threshold bin), so every rule, scale k and urban cut is computed afterwards
  without the cells; and for the rural cells (below JMP's urban share) the people per (fringe distance bin,
  threshold bin), fringe distance = the smaller of the distance to the nearest urban cell and to the
  cell's own plant (edges 0.5 ... 50 km).
- **Urban cells, harmonised with the national definition.** National urban definitions differ (India's
  urban share is 36 % nationally, far more by GHSL), so JMP's urban share is not applied to GHSL's urban
  class. Instead the cells are ranked from the most urban down and the first `U` (JMP's urban share) of the
  people are urban. Rankings: `density` (people per km2) and `smod` (GHS-SMOD class first: 30, 23, 22, 21,
  13, 12, 11, then density). GHS-SMOD's own classes are stored too (check).
- **Methods** (per country the needed r10k divided by k ** e, then `log r10k = a + b logit C + c log A`, cap
  8 km, each SDG region predicted from the others):
  - `total`: served share = JMP total (the released calibration);
  - `urban`: urban served share = JMP urban, C = urban (one reach);
  - `joint`: one reach, least squares of urban and rural served people against JMP;
  - `two_reach`: urban cells and rural cells each with their own reach (C = urban, C = rural).
  - `fringe` (added the same day, Eren: a town's plants also serve the rural land around the town core):
    one reach from the urban share (C = urban); inside the circle a rural cell is served only within the
    fringe width g of the urban fabric, or of its own plant (a village plant serves its village);
    `log g = a + b logit(C rural) + c log(A)`, g from JMP's rural share. `two_reach` measures the rural reach
    from the plant, so it serves the rural cells next to the plant (often at the town's edge, facing
    open country) before the peri-urban ring on the town's far side; the fringe width measures from the
    town, so it serves the ring on every side. The fringe stays inside the plant's circle (its network
    reach): where only part of the town is served, the ring next to unserved quarters stays unserved.
    In well-connected countries g comes out large (rural served widely), as the released rule.
    Countries whose rural target cannot be reached even with every rural cell in the circles are listed
    (`inside_fringe` false): their rural connected people live beyond the network reach (villages with
    plants missing from our list, or long rural sewers).
- **Checks** (all of them, before anything is chosen): errors of urban, rural and total served shares against
  JMP (left-out region, also people-weighted) and of the total against SDG 6.3.1, Eurostat, OECD; the plant
  error on the real catchments (US, GB, NL, IE, ES) with the paired bootstrap against `total`; Mexico's census
  localities: served share of the people in urban (>= 2,500 people, INEGI) and in rural localities against
  their drainage share (an upper bound), and how many of INEGI's urban people fall in our urban cells (which
  ranking matches the national definition).

## Test on real cells so far (GB, NL; the 12 Nov scratch files, density ranking, old sizes)

| | released r10k | served urban / rural / total | JMP urban / rural / total | r10k needed: total, urban, rural |
|---|---|---|---|---|
| GB | 7.44 km | 0.989 / 0.879 / 0.972 | 0.989 / 0.837 / 0.965 | 6.7, 7.5, 6.4 km |
| NL | 7.33 km | 0.995 / 0.931 / 0.990 | 0.975 / 0.950 / 0.973 | 6.1, 5.6, 7.9 km |

Per plant (GB catchments; NL CBS): one reach on the total x1.575 / x1.343, one reach on urban x1.587 / x1.339,
two reaches x1.565 / x1.340. As expected for well-connected countries the split changes little (rural
within 4 pp). The countries where it matters (low and middle connection) need the WorldPop rasters of the
cluster: `snakemake urban_rural`.

## Decision rule for when the results are back (set before seeing them)

1. Diagnostic of the released rule (`ur_released.csv`): served urban and rural shares against JMP, by
   connection class. The issue is real if, below 50 % connected, the rural share is too high and the urban
   one too low (bias > 5 pp, or the urban part of the served people > 10 pp below JMP's).
2. A method replaces `total` only if, leaving each region out, it lowers the mean of the people-weighted urban
   and rural errors, raises the total error against JMP and SDG 6.3.1 by at most 1 pp, and is not worse per
   plant (not worse in >= 95 % of the bootstrap samples).
3. Between a one-reach method (`urban`, `joint`: only the rule's predictor and coefficients change) and the
   urban/rural geometry, the geometry only if it is clearly better (> 1 pp on the urban/rural error).
   Between `fringe` and `two_reach`, `fringe` unless `two_reach` is clearly better: it is the physical one
   (the plant check and Mexico's rural localities tell). In create_voronoi `fringe` is the circle as now,
   intersected with (urban cells buffered by g, plus the plant buffered by g).
4. Ranking: the one whose urban cells agree better with INEGI's urban localities and fit better.

## Results of the global run (9 Dec, 173 countries, 121 of them with JMP's split)
Cluster run of 9 Dec 17:16 (p117), histograms on SLURM 16414963 in 10 min; the GHS-SMOD download timed
out once at JRC and succeeded on Snakemake's retry. The ES agglomeration polygons are missing on the
cluster, so the plant check has US, GB, IE, NL. Fit rerun with p118 on the cluster's histograms.

**Released rule (diagnostic, in sample).** No systematic composition problem: below 50 % connected the
urban part of the served people is 0.885-0.892 against JMP's 0.935 (pre-set alarm: 10 pp), urban -2.3 pp,
rural +1.5 to +2.3 pp (alarm: 5 pp); 50-80 % connected: rural -4.5 to -6.1 pp. Large single misses,
served against JMP: ZA rural 25.6 / 4.5 %, IR rural 12.2 / 0.4 %, US rural 48.7 / 39.5 %, BR total
57.6 / 41.7 %, EG urban 90 / 62 %, MX rural 17.1 / 25.1 %, TR rural 31.6 / 44.3 %.

**Methods** (smod ranking; density ranking the same within 0.3 pp; JMP errors region left out except the
trim width, which is solved per country like k; plant error = class-balanced error on the catchments,
paired bootstrap against `total`):

| method | mean pw urban/rural pp | urban pw | rural pw | total MAE | SDG 6.3.1 MAE | plant error | worse than total |
|---|---|---|---|---|---|---|---|
| total (released) | 3.41 | 4.37 | 2.46 | 6.32 | 10.71 | x1.411 | - |
| urban | 3.43 | 4.53 | 2.32 | 6.70 | 10.76 | x1.432 | 100 % |
| joint | 3.15 | 4.15 | 2.16 | 6.14 | 10.48 | x1.406 | 0 % |
| two_reach | 3.73 | 4.53 | 2.93 | 6.54 | 10.90 | x1.376 | 0 % |
| fringe | 4.16 | 4.53 | 3.79 | 6.61 | 11.61 | x1.378 | 0 % |
| total_trim | 2.70 | 4.37 | 1.03 | 6.15 | 11.03 | x1.370 | 0 % |
| **joint_trim** | **2.42** | 4.15 | **0.69** | **6.03** | 10.88 | **x1.369** | 0 % |

Per catchment set (smod; total -> joint_trim): US x1.561 -> x1.482, IE x1.447 -> x1.356, GB x1.412 ->
x1.408, NL unchanged (x1.227, x1.257). Mexico's localities unchanged (Mexico is not trimmed: the reach
serves 17 % of the rural people, JMP 25 %; INEGI's drainage share counts septic tanks, so it is a weak
reference anyway).

What the numbers say:
- `fringe` with one fitted width fails nationally: in about 60 % of the countries even the whole circle
  serves fewer rural people than JMP reports (no fringe width reaches the target), those countries drop
  out of the width fit, the width is fitted on the rest (median ~1 km) and rural people are under-served
  by 5.5 pp on average. Fitting with the unreachable countries at the 50 km cap (`fringe_censored`,
  script only) fixes the national rural error but loses the per-plant gain (x1.432). One width across
  countries cannot do both.
- What works is the asymmetric version of the same geometry: keep the reach, and only where it serves
  more rural people than JMP reports, serve rural cells only within a width of the urban fabric or of
  their own plant, the width solved for that country from JMP's rural share (k is already solved per
  country from JMP's total). 52 of 121 split countries are trimmed (3.35 bn people), median width 0.9 km;
  width ~0.1-0.6 km where JMP's rural share is ~0 (BD, NP, IR, ZA, KE), 2-3 km in US, IE, EG, 5-7 km in
  DE, RU, GB. Countries where the reach serves too few rural people (MX, TR, CN) are not touched.
- The national JMP rural error of the trims is not an independent test (the width is set from it). The
  independent test is the plant check: better than `total` in every bootstrap sample, the gain where
  the released rule over-serves rural land (US, IE).
- `joint` alone (coefficients a 1.015, b 0.220, c 0.255 against 0.952, 0.229, 0.285) passes the pre-set
  rule but the gain is small; it adds 0.03 pp per plant on top of the trim's 0.04.

**Recommendation:** `joint_trim`. In create_voronoi: r10k from the joint coefficients; then, per country
with JMP's split whose served rural share exceeds JMP's, the circle intersected with (urban cells buffered
by g) union (plant buffered by g) for the rural cells, g from the fit output (`ur_fit_countries.csv`,
method joint_trim, `fringe_km`). Countries without the split or served too little keep the circle.

## Built into the pipeline (9 Dec, evening; Eren: "do these but dont add new plants for mexico")
Eren chose the per-country radius with the rural cut (fit method `country_trim`): it beat `joint_trim`
on the catchments (x1.331 against x1.369; Ireland x1.205, US x1.483) and lowers the SDG 6.3.1 error
(10.71 -> 9.99 pp), which is not fitted. No Mexican plants added (CONAGUA's inventory is a separate data
fix, not done).

- Size measure `combined_25_ur` (path token `cb25ur`): the sizes and national scale of combined_25;
  `radius_calibration.combined_25_ur.by_country` = each country's r10k at which its urban people are served
  as JMP urban (JMP total without the split), capped at 8 km (121 countries; 9 outside the grid take
  `by_connection`, the rule of combined_25_spread); `rural_fringe_km` = the trim width of the 47 countries
  whose circles serve more rural people than JMP rural. Values from the fit of the cluster histograms of
  9 Dec (`ur_country_radius.yaml`; the cluster fit writes it again).
- `python -m wwtp.calibration.urban_rural masks` (rule `urban_rural_masks`): per cut country the urban
  1 km blocks (smod ranking, JMP's urban share of the people) and every block whose centre lies within the
  width of an urban block's centre, polygons in `calibration/urban_rural/near_town.gpkg` (layer near_town,
  columns iso2, fringe_km); `near_town_status.csv` with the rural share of the people the land keeps.
- create_voronoi (`service_areas/rural.py`): in a cut country every service area is limited to that land
  and the disc of the width around its plant, after the circle. It stops when the land is missing or was
  made for other widths (stale masks). Other size measures unchanged (their rule params and inputs too).
- Pipeline check: `snakemake size_measure_validation` scores every size-measure layer (approach 1, level
  6) against the released one (combined_25_spread) with the sweep validation: per plant GB, NL, US
  catchments (and HydroWASTE / UWWTD), per country JMP, Eurostat, OECD; `data/sensitivity/
  sweep_validation/size_measures/results.zip`. JMP is not an independent test of combined_25_ur (its values
  come from JMP); the catchments and Eurostat / OECD are.
- The release stays on combined_25_spread until that check is back (release_export.size_measure).

## Pipeline check (cluster, 9 Dec 20:06-21:37 CET, p119; size_measure_validation)
All 11 steps ran without errors; cluster fit = config values; masks ok for all 47 countries (kept rural
share 0-94 %, mean 21 %); create_voronoi loaded the near-town land of 47 countries. bffp and bfcb25 were
rebuilt on the way (all_annotated_v3.gpkg newer than their layers).

| per plant (class-balanced x) | released cb25s | cb25ur |
|---|---|---|
| GB catchments (independent) | 1.398 | 1.393 |
| NL units (independent) | 1.259 | 1.250 |
| US sewersheds (calibration) | 1.605 | 1.540 |
| HydroWASTE reported (independent) | 1.830 | 1.759 |
| UWWTD agglomerations (independent) | 1.973 | 2.084 (worse; served/reported 0.55 -> 0.52) |

| per country | released: MAE / bias pp | cb25ur |
|---|---|---|
| JMP total (102; not independent for cb25ur) | 6.95 / -3.97 | 4.63 / -4.62 |
| Eurostat (31, independent) | 10.04 / -6.77 | 9.56 / -8.96 |
| OECD (41, independent) | 11.37 / -9.27 | 11.62 / -11.49 |
| world served share (JMP 39.9 %) | 39.7 % | 37.4 % |

The over-served countries of the released layer come down to JMP (EG +23 -> -6 pp, BR +14 -> -1, CO +12
-> 0, JP +8 -> -1); no country is > 5 pp above JMP any more (was 11). The under-service of the pipeline
against the stand-in stays (30 countries > 5 pp below JMP, as before; IT -11, SA -11, CA -6, TR -5, MX -4,
CN -3.5): the radii are tuned on the stand-in, which has no basin boundaries and no split between
neighbouring plants, so the pipeline serves fewer people than the stand-in in most countries. Before, the
over-served countries hid this in the world total. Not released; next step proposed: tune each
country's radius against the pipeline's own served share (one correction round + check).

## Correction round (Eren, 9 Dec: "ok do it")
The radii of round 1 were tuned on the stand-in, which has no basin boundaries and no split between
neighbouring plants; the pipeline layer served fewer people (median 3 % fewer; AZ 33 %, LV 21 %, LT 19 %).
- Pipeline ratio per country = the round-1 layer's served share (size-measure validation,
  national_countries.csv) / the stand-in's served share at the same radii (ur_country_radius.csv of round
  1), clipped to 0.67-1.5: `urban_rural.pipeline_ratio` (94 countries; `python -m
  wwtp.calibration.urban_rural ratio --national ... --candidate v3_lvl6_bfcb25ur_sz_mult__a1
  --country-radius ...`). Countries not in that validation (fewer plants or no JMP year) keep ratio 1.
- The country methods aim at JMP / ratio (total, urban and rural alike; at most 0.999), with the national
  scale k still from JMP's own total (`scale_targets`, `k_total`). Where no radius of the grid serves the
  target, the cap (8 km) instead of the rule (round 1 fell back to the rule there; AE, CL, GE, KR, KW, QA,
  SI, YE now take the cap); only AM (the smallest radius already serves more than JMP) keeps the rule.
- New values in `radius_calibration.combined_25_ur`: 129 countries with their own r10k, 50 with a rural
  cut (CN now cut, 3.82 km). Stand-in check unchanged: plant error x1.332 (US x1.490, IE x1.209), SDG 6.3.1
  9.33 pp.
- Measured on the real layers too (`urban_rural layer_shares`, target `urban_rural_layer_shares`): per
  country the served share of urban and rural people of the released and the combined_25_ur layer, on the
  100 m raster with the 1 km urban blocks of the stand-in (layer_shares/*.csv).
- Round-1 validation results kept in Claude's container (the cluster run overwrites size_measures/).

## Correction round on the cluster (9 Dec 22:16-23:48 CET, p120; ur_layers2.out)
9 of 9 steps, no errors; cluster fit = config values; masks ok for all 50 countries.

Urban and rural served shares of the real layers (layer_shares, 102 countries with JMP's split; mean |gap| /
people-weighted / mean bias, pp):

| | released cb25s | cb25ur corrected |
|---|---|---|
| urban | 8.26 / 4.51 / -3.76 | 2.78 / 1.09 / -2.50 |
| rural | 5.24 / 3.33 / -1.57 | 3.92 / 1.58 / -3.78 |
| total | 5.68 / 3.41 / -2.75 | 2.63 / 1.00 / -2.56 |

Size-measure validation (round 1 in brackets):
- per plant: GB 1.398 -> 1.395 (1.393), NL 1.259 -> 1.255 (1.250), US 1.605 -> 1.549 (1.540), HydroWASTE
  1.830 -> 1.791 (1.759), UWWTD 1.973 -> 2.034 (2.084; still worse).
- JMP total (102): MAE 6.95 -> 3.56 (4.63), median 3.75 -> 0.51, bias -3.97 -> -3.44; world 39.7 % -> 39.0 %
  (37.4 %), JMP 39.9 %.
- Eurostat (independent): MAE 10.04 -> 8.18, people-weighted 6.71 -> 4.97, bias -6.77 -> -7.27.
- OECD (independent): MAE 11.37 -> 10.37, people-weighted 8.13 -> 8.76, bias -9.27 -> -10.00.
- SDG regions: all within +-2.2 pp except Northern Africa and Western Asia (-4.2) and Australia/NZ (-23.9, as
  released).
- Still under JMP rural: MX 17 vs 25 %, TR 30 vs 44 %, EG 28 vs 36 %, IT 46 vs 74 % (IT's urban was
  over-served by the released rule, 89 vs 78 %; now 78 %), SA, CA at the 8 km cap.
Recommendation: switch the release to combined_25_ur (awaiting Eren).

## Release switched to combined_25_ur (Eren, 9 Dec: "yes")
- `release_export.size_measure: 'combined_25_ur'`: the release file becomes
  data/release/HeiGIT_WWTP_v3_lvl6_bfcb25ur_sz_mult.gpkg (the bfcb25s file stays as it is).
- The column documentation (docs/release/column_documentation.py) describes the per-country radius
  (buffer_length) and the rural cut (Method, What is new) when the size measure has them.
- Cluster: release_export (with the discharge and outfall columns), discharge_validation and
  outfall_area_check on the new file, and the non-served urban areas of the new variant for Figure 1 c
  (create_rasters, find_unserved_pop, fig1_non_served_release). Then Figure 1 again from the new release
  (container, as on 25 Nov: claude/fig1_v3_release_method.md).
- `urban_rural.released_size_measure` stays combined_25_spread: its rule is the fit's baseline and
  combined_25_ur's fallback (the same by_connection).
- Still to update by hand: paper/methods_calibration.tex and the methodology write-up describe the spread rule.

## Methods text (Eren, 10 Dec: "update the methods text")
- `paper/methods_calibration.tex`: the Service radius section says the rule is the first step and is kept
  where no per-country radius can be set; new subsection "Urban and rural people" (urban and rural cells,
  radius per country, rural land near towns, correction for the full pipeline, results); GHS-SMOD in the bib.
- Numbers as macros `\ur...` from `wwtp/figures_scripts/urban_rural_numbers.py` (target
  `urban_rural_numbers`, local): ur_country_radius.csv, ur_fit_plants.csv / ur_fit_plant_summary.csv,
  layer_shares/*.csv, size_measures/scores.csv and national_scores.csv, configuration.
- The calibration_numbers.tex on the laptop (13 Nov) lacks \calUnsizedQuantile and
  \calUnsizedQuantileCountries (text edited after it): rerun calibration_figures. Its rule numbers are
  those of calibration_figures.size_measure 'reported'.

## Found on the way

- Since 1 Dec (3077e68, discharge validation) `connection_radius.paths.validation_dir` resolved to
  discharge_validation's `{data_dir}/validation_data/outfalls` (the first section that sets it wins). A rerun of
  the plant check would have lost the Irish and Spanish agglomerations and Mexico's census (looked for under
  `outfalls/`). The released calibration (20 Nov) ran before and is not affected. Now set explicitly in
  `connection_radius` and `urban_rural`.

## 10 Dec: service areas joined to their plant (connection)

Eren (10 Dec, on the Jordan map): "regions should be connected" -> towns a plant serves are joined by
pipes, so "a real connection", on the "shortest route that follows topology".

What the release layer showed (bfcb25ur against bfcb25s, pieces of at least 0.05 km2):
- plants with a service area in more than one piece: 3.1 % -> 12.2 % (US 2 -> 19 %, GB 5 -> 8 %);
  in JO, MA, UA, KZ, KG, IR, TN, UZ, MD, CL, ZA, BY 62 %, a piece > 5 km away for 20 %, > 10 km for 8 %.
- real sewer areas: EPA sewersheds (sourced, one CWNS ID; 3,263) 25 % in pieces, a piece > 1 km away
  13 %, > 5 km 3.7 %, > 10 km 1.2 %; GB catchments per UWWTD plant (Hoffmann et al.; 1,768) 15 %, 6 %,
  0.7 %, 0.1 %. So pieces are real (As-Samra serves Amman and Zarqa through a 32 km conveyor; MIGA:
  2.265 M people, 40 km from Amman; our layer 2.44 M, the released 0.79 M), but not as often as in
  those 12 countries.

Built (wwtp/service_areas/connect.py; radius_calibration.combined_25_ur.connection_width_m 10,
connection_uphill_m_per_m 100; paths.elevation_dir = the HydroSHEDS folder; stage hydrosheds_dem):
- in the solver after the final clipping, every region in pieces: grid over the plant's own land (its
  region before the rural cut, clipped to basin and country; cells wholly inside), moves to the 8
  neighbours and the 8 knight moves; a move costs its length + 100 m per m climbed (DEM bilinear on
  the grid; no DEM: length only);
- the network grows from the piece nearest the plant: the piece cheapest to join next, on its cheapest
  route to the network already there (Dijkstra from the network, again from each new piece and route
  with the limit of the pieces still to join); route simplified (kept unsimplified where that would
  leave the land), strip 10 m; unreachable pieces dropped; pieces smaller than a cell dropped.
- test on the release layer's own pieces, land = circle minus the other plants' areas, no DEM: Jordan 26
  areas joined, 1.3 km2 of strips; Ukraine 347, 37 km2; no area in pieces after.
- Eren (10 Dec, while building): the routes should follow the topology -> DEM cost (100 m of route per
  m climbed); "simplify those island geometries ... simple-connected, not like raster cells"; "if they are
  close enough, merge them" -> tidy_area before the joining: closing 500 m (pieces < 1 km apart merge,
  block notches filled), holes filled, simplify 150 m, Chaikin x3, opening 200 m, cut to the plant's land,
  simplify 20 m; the plant's own piece kept. Jordan (layer of 9 Dec, 100 m WorldPop 2022, land = circle
  minus the other areas): people 7.481 M -> 7.511 M (+0.4 %), area +11 %, no area in pieces after.
- Routes: the network grows from the plant's piece (Prim-like, Dijkstra from the network, 8 neighbours +
  knight moves, cells wholly inside the land). The first version (a tree of routes to the plant) drew
  starbursts; Jordan's strips 13.4 -> 1.3 km2.
- Cluster run of 10 Dec (release_ur2.out): DEM download 19 min (6 continents, URL right); create_voronoi
  13:32-14:10 (35,438 regions tidied, 4,947 joined, 2,517 pieces out of reach). Served people 2,510 ->
  2,482 M (-1.1 %), JMP MAE 3.56 -> 3.79 pp, world 39.0 -> 38.5 %, Eurostat 8.18 -> 8.50, OECD 10.37 ->
  10.73; GB x1.395 -> 1.406, US 1.549 -> 1.547, HW 1.791 -> 1.783, UWWTD 2.034 -> 2.046. The loss was
  systematic (median plant -63 people; cut countries' one-piece areas -1.7 %): tidying both sides of the
  border between two plants opened a gap (Jordan: 58 k people near shared borders lost); Chaikin on long
  edges cut corners up to a quarter of the edge. Fix (p124): outline cut into 1 km segments before Chaikin;
  within 300 m of the edge of the plant's land the area keeps its own outline. Jordan: border loss 58 k ->
  0.4 k people, people +1.2 %.
