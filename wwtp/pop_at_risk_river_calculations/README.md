# pop_at_risk_river_calculations

## Sections
| Section | Purpose |
| --- | --- |
| `What This Module Does` | Explains the aim of the downstream-risk stage |
| `How It Fits In` | Shows where this stage sits in the full workflow |
| `Scripts in This Folder` | Summarises the role, inputs, and outputs of each script |
| `Execution Flow` | Gives a compact visual view of the risk workflow |
| `Run Instructions` | Lists the commands most users will actually run |
| `Smart Behaviors` | Notes practical details about execution and modelling choices |
| `Parameters` | Collects the configuration settings specific to this stage |
| `Known Issues / TODOs` | Flags current caveats and limitations |

## What This Module Does
This module computes downstream population risk after Voronoi and population attachment are complete. It identifies non-served population, links those areas to river systems, propagates impact downstream, and aggregates the final at-risk results.

## How It Fits In
It runs after the population-enriched Voronoi stage. Its inputs come from the Voronoi outputs, WorldPOP rasters, watershed layers, and HydroRIVERS data, and its outputs feed the risk figures and reporting stages.

## Required Starter Data Files

Before running this stage, these inputs must exist.

| Data file | Why needed | Default path status |
| --- | --- | --- |
| Population-enriched Voronoi outputs | core service-area layer with population | produced by `add_pop` |
| WorldPOP rasters | exposure surface for aggregation | `data/population/unzipped/` (populated by `download_pop`) |
| HydroBASINS watershed layer | basin grouping and clipping | `data/hydroshed_river_levels/hydrobase_lvl*.gpkg` (missing for default level=7) |
| HydroRIVERS network | river assignment and downstream propagation | `data/hydrorivers.gpkg` (missing) |
| HydroWASTE or reference dataset | validation comparison input | `data/cleaned_hydrowaste.csv` (present) |

Note: `find_intersection_river.py` reads the river search distance from `find_intersection_river.x_distance` in config (default `5000`).

Parallel steps and failures: `find_intersection_river.py` splits the work into tasks of whole basins of one UTM zone
(about 2,000 polygons, with only those basins' rivers) and matches rivers within `x_distance` exactly (`dwithin`, no
buffered copies). Before, one task held a whole UTM zone; on 24 Nov 2026 the zones of India, Pakistan, Bangladesh and
eastern China ran out of memory and were left out of the output with only a log line. Now a failed task (here and in
`impact_polygons_pop.py`'s plume and dissolve steps) is run again in a smaller pool, then on its own; if it still fails,
the step stops with an error (`wwtp.utils.run_with_retry`). The output keeps every polygon, in input order.

## Scripts in This Folder
| Script | Role | What it does | Key inputs | Key outputs |
| --- | --- | --- | --- | --- |
| `create_rasters.py` | Python worker | Served / not-served totals per country and the non-served islands (8-connected non-served populated pixels of one basin, whole islands above `threshold_value`) of `population_year` | population layer of figures.approach, WorldPop rasters of that year, basins | country stats CSV, islands CSV |
| `find_unserved_pop.py` | Python worker | Keeps the islands within `urban_buffer` of an urban centre and `wwtp_buffer` of a plant; one zoom-8 tile per island (its representative point) | islands CSV, GHS-UCDB, plants | non-served GeoPackage |
| `find_diff_pop.py` | Python worker | Computes population differences for later impact logic | served/unserved products and references | difference layers and tables |
| `assign_rivers_to_basin.py` | Python worker | Assigns river segments to basins | river and watershed layers | basin-linked river GeoPackage |
| `find_intersection_river.py` | Python worker | Links non-served polygons to nearby rivers | non-served polygons and basin-linked rivers | river-linked non-served polygons |
| `impact_polygons_pop.py` | Python worker | Propagates downstream impact and builds polygons | river-linked non-served features and propagation parameters | impact polygons and summaries |
| `find_pop_in_danger_pop.py` | Python worker | Aggregates final at-risk population results | impact polygons and population rasters | final at-risk parquet |

## Execution Flow
```mermaid
graph TD
  A[(population layer of figures.approach)] --> B[create_rasters, one job per shard]
  B --> C[create_rasters --merge-shards]
  C --> H[find_unserved_pop]
  A --> I[find_diff_pop]
  J[assign_rivers_to_basin] --> K[find_intersection_river]
  H --> K
  K --> L[impact_polygons_pop]
  L --> O[find_pop_in_danger_pop]
  O --> P[(results_pop_at_risk/*.parquet)]
```
`create_rasters` splits the countries into `create_rasters.shards` jobs (`--job-index i --total-jobs N`); each writes `<name>_shard<i>of<N>.csv` and a last job (`--merge-shards N`) concatenates them.

## Run Instructions
```bash
snakemake --profile workflow/profiles/slurm all                       # the whole chain for the configured variant
python -m wwtp.pop_at_risk_river_calculations.create_rasters --job-index 0 --total-jobs 1   # one stage, unsharded
python -m wwtp.pop_at_risk_river_calculations.impact_polygons_pop --max-workers 8 --radius 1000
```

Outputs go under `data/risk_calculation/...` and `data/results_pop_at_risk/...`; job logs under `{data_dir}/workflow/logs/`.

## Smart Behaviors
- `create_rasters` shards never write the same file; a shard rerun resumes from its own CSV (countries already listed are skipped).
- `create_rasters.py` skips countries that already have completed outputs; island rows of a country without stats (an interrupted run) are removed first.
- `create_rasters` works per basin: one read and one rasterisation per basin window, islands labelled and summed from the pixels, only kept islands turned into polygons; a striped raster wider than 8,192 pixels is copied to a tiled file in the temp folder first. `--countries LU,NL --out-dir DIR` is a check run (target `create_rasters_check`).
- `find_diff_pop` is not part of `risk` (nothing reads it); run it with the target `diff_pop`.
- `assign_rivers_to_basin.py` skips assignment work if one of the join inputs is empty.
- `find_intersection_river.py` uses `find_intersection_river.x_distance` to control river matching distance.
- `impact_polygons_pop.py` uses propagation parameters from `impact_polygons_pop_params`, including `org_per_pop`, `c_limit`, `base_k`, `theta`, `step_m`, `least_discharge_cms`, and `impact_radii`.

Delete the corresponding risk output directory to force a rerun.

## Parameters
| Config key | Default | Effect |
| --- | --- | --- |
| `create_rasters.annotations.default_mode` | `sequential` | Launcher execution mode |
| `create_rasters.population_year` | `2026` | WorldPop year of the whole risk chain (create_rasters, find_pop_in_danger_pop, find_diff_pop) and of Figure 1's served population |
| `create_rasters.zoom_level` | `8` | Tile zoom level (find_unserved_pop, find_pop_in_danger_pop) |
| `create_rasters.min_pixels` | `9` | Minimum raster island size |
| `create_rasters.threshold_value` | `1000` | An island is kept when it holds more people than this (the whole island; find_unserved_pop inherits it) |
| `create_rasters.check_countries` | `LU, NL, DE, KE, IN` | Countries of the check run (target `create_rasters_check`) |
| `find_intersection_river.x_distance` | `5000` | Max distance for matching non-served polygons to nearby rivers |
| `impact_polygons_pop.impact_polygons_pop_params.org_per_pop` | `60.0` | Organic load per person |
| `impact_polygons_pop.impact_polygons_pop_params.c_limit` | `5.0` | Concentration threshold |
| `impact_polygons_pop.impact_polygons_pop_params.impact_radii` | `[1000, 2000]` | Corridor radii |
| `impact_polygons_pop.impact_polygons_pop_params.base_k` | `0.23` | Decay coefficient |
| `impact_polygons_pop.impact_polygons_pop_params.theta` | `1.047` | Decay shape parameter |
| `impact_polygons_pop.impact_polygons_pop_params.step_m` | `100.0` | Propagation step |
| `impact_polygons_pop.impact_polygons_pop_params.least_discharge_cms` | `0.269` | Minimum discharge fallback |
| `find_pop_in_danger_pop.zoom_level` | null | Tile zoom level override |
| `create_rasters.paths.non_served_outpath` | template | Non-served polygon output |
| `find_unserved_pop.paths.non_served_above_threshold_outpath` | template | Thresholded non-served output |
| `assign_rivers_to_basin.paths.rivershed` | template | River network input |
| `find_intersection_river.paths.non_served_nxt_river_outpath` | template | River-linked non-served output |
| `impact_polygons_pop.paths.impact_pop_polygons_outpath` | template | Impact polygon output |
| `find_pop_in_danger_pop.paths.pop_at_risk_output_filepath` | template | Final at-risk parquet |

## Known Issues / TODOs
- No explicit `TODO` or `FIXME` markers were found in this module.
