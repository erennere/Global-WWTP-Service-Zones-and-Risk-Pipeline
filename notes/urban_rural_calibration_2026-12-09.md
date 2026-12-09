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

## Found on the way

- Since 1 Dec (3077e68, discharge validation) `connection_radius.paths.validation_dir` resolved to
  discharge_validation's `{data_dir}/validation_data/outfalls` (the first section that sets it wins). A rerun of
  the plant check would have lost the Irish and Spanish agglomerations and Mexico's census (looked for under
  `outfalls/`). The released calibration (20 Nov) ran before and is not affected. Now set explicitly in
  `connection_radius` and `urban_rural`.
