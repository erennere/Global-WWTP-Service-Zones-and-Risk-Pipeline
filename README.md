# Global-WWTP-Service-Zones-and-Risk-Pipeline

The repository is a pipeline developed to explore whether AI can fill data gaps regarding Wastewater Treatment Plants (WWTPs) globally, for example the population served and the type of WWTP (residential, industrial, etc.). The core idea is to approximate WWTP service areas via Voronoi tessellations, provided that WWTP coverage is adequate enough that cells do not erroneously extend into areas served by uncovered WWTPs absent from the dataset.

WWTPs are not just point infrastructure in this project: they are spatial service units whose catchments can be approximated, refined, and compared against reference datasets. This pipeline is designed to run at multi-country scale and combines correction, harmonization, Voronoi allocation, population attribution, river-linked risk propagation, validation, industrial coverage analysis, and reporting. Most runtime behavior is controlled from `wwtp/config.yaml`; a Snakemake workflow (`workflow/Snakefile`) runs every stage on one machine or as SLURM jobs.

## Table of Contents

- [Data Sources](#data-sources)
- [Approaches](#approaches)
- [Weighted Voronoi Tessellation](#weighted-voronoi-tessellation)
- [Clipping / Buffering](#clipping--buffering)
- [Analyses](#analyses)
- [What This Repository Contains](#what-this-repository-contains)
- [Running the Pipeline](#running-the-pipeline)
- [Project Data Flow](#project-data-flow)
- [Environment Creation](#environment-creation)
- [Starter Data Files You Need Before Running](#starter-data-files-you-need-before-running)
- [Checks: pre-commit and CI](#checks-pre-commit-and-ci)
- [Configuration Parameters You Usually Need To Change](#configuration-parameters-you-usually-need-to-change)
- [What Is Missing Or External To The Repository](#what-is-missing-or-external-to-the-repository)
- [Section Documentation](#section-documentation)

## Data Sources

### Primary WWTP Dataset: HydroWASTE
HydroWASTE is a spatially explicit global database of 58,502 WWTPs and their characteristics, developed by combining national and regional datasets with auxiliary information to derive or complete missing attributes including population served, effluent flow rate, and treatment level.

Reference:
Ehalt Macedo, H., Lehner, B., Nicell, J., Grill, G., Li, J., Limtong, A., Shakya, R. (2022). Distribution and characteristics of wastewater treatment plants within the global river network. Earth System Science Data, 14(2): 559-577. https://doi.org/10.5194/essd-14-559-2022

A drawback of HydroWASTE is that some points represent the discharge location rather than the WWTP itself. To address this, the repository uses a pre-corrected file configured as `correct_locations_w_OSM.paths.paul_corrected_filepath` in `wwtp/config.yaml`.

The remaining locations are scanned in OpenStreetMap within a 5 km radius (`correct_locations_w_OSM.rad = 5000`). OSM geometry is assigned if found, otherwise the location is discarded.

### European Dataset: Waterbase-UWWTD
A similar location-correction approach is applied to the European dataset. The Waterbase-UWWTD (Urban Waste Water Treatment Directive) dataset, provided by the European Environment Agency (EEA), includes data on individual WWTPs and collecting systems: their localisation, capacity and actual load treated, type of treatment, and aggregated performance data.

Reference:
European Environment Agency. Waterbase - UWWTD: Urban Waste Water Treatment Directive - reported data. https://www.eea.europa.eu/data-and-maps/data/waterbase-uwwtd-urban-waste-water-treatment-directive

Extra points were also added for the United States, Canada, Germany, and Thailand.

### Watershed Basins: HydroBASINS / HydroSHEDS
Using Voronoi tessellation alone does not account for river topology. It is costly to transport water across different watersheds, so WWTPs are assigned to watershed basins before analysis.

HydroSHEDS is a mapping product providing hydrographic information for regional and global-scale applications in a consistent format, offering geo-referenced datasets at various scales including river networks, watershed boundaries, drainage directions, and flow accumulations; it is based on elevation data obtained in 2000 by NASA's Shuttle Radar Topography Mission (SRTM). HydroBASINS provides polygons of nested, hierarchical watersheds ranging from level 1 to level 12, using Pfafstetter codes.

Reference:
Lehner, B., Grill, G. (2013). Global river hydrography and network routing: baseline data and new approaches to study the world's large river systems. Hydrological Processes, 27(15): 2171-2186. https://doi.org/10.1002/hyp.9740

HydroBASINS Technical Documentation:
https://data.hydrosheds.org/file/technical-documentation/HydroBASINS_TechDoc_v1c.pdf

HydroBASIN zip files for a level `X` should be placed under `data/hydroshed_river_levels/lvl{X}`. The level is a free parameter: higher levels group more WWTPs together, while lower levels increase individual differences and reduce inter-WWTP interaction.

### Population Data: WorldPOP
WorldPOP 100 m rasters from 2014 to 2024 are downloaded and saved per country. Each Voronoi cell is intersected with the raster to obtain population estimates.

## Approaches

Three approaches are implemented. In all cases, Voronoi cells are created for each buffer and set of points individually.

- Approach 1 builds buffers around WWTPs, then groups and dissolves intersecting buffers. The dissolved buffer serves as the basin for the WWTPs therein.
- Approach 2 groups WWTPs based on a buffer layer, in this repository watershed boundaries from HydroBASINS.
- Approach 3 groups WWTPs based on city identification. Cities are buffered; the population inside is divided among WWTPs within using Voronoi cells. It exists in the codebase but is not the main production path.

Although the present application is wastewater infrastructure, the methodological structure is not specific to WWTPs. The framework can be transferred to other infrastructure domains whenever the analytical problem is to approximate a service area, allocate an exposed or served population, and compare competing facilities under spatial constraints. In practical terms, such a transfer usually requires changing five elements rather than redesigning the whole pipeline: the point layer representing service-providing sites, the boundary or grouping layer that constrains plausible service exchange, the weighting proxy that represents relative service capacity or attractiveness, the population or exposure surface being allocated, and the validation dataset used to assess realism.

For example, the same workflow could be adapted to hospitals, schools, health posts, fire stations, solid-waste facilities, warehouses, or other distributed service infrastructure. In a healthcare setting, WWTP points would be replaced by hospital or clinic locations, watershed boundaries could be replaced by administrative regions, catchments, travel sheds, or road-constrained service zones, and the weighting term could be derived from bed count, staffing, floor area, or treatment capacity instead of lagoon area or pond count. In an education setting, facilities could be schools, the population surface could be school-age population rather than total population, and validation could be performed against enrolment or district planning data. The same logic applies to emergency response, logistics, and other networked public-service systems: the geometry engine remains similar, while the domain-specific meaning of sites, constraints, and weights changes.

The important methodological point is that the repository separates the generic allocation machinery from the domain-specific inputs. The Voronoi engine, buffering logic, weighting transforms, and downstream population intersection are reusable components; what changes from one application to another is the interpretation of the inputs and the choice of constraint layer. This is why the repository exposes configurable hooks such as `create_voronoi.calculate_area_fn`, `create_voronoi.calculate_buffer_fn`, and `create_voronoi.prepare_data_fn`: they allow the same spatial allocation framework to be retuned for alternative service systems without rewriting the core geometry pipeline.

## Weighted Voronoi Tessellation

Standard Voronoi tessellation treats all locations equally, which does not reflect real differences between WWTPs. A custom weighted distance function is implemented. The code creates an xy-plane with resolution `n_steps` meters between points and checks which area of influence each point falls into.

Three distance functions are available:
- Euclidean distance.
- Multiplicative Euclidean.
- Additive Euclidean.

Weights are normalized within each buffer and computed from ML-derived tags such as the number of ponds and total treatment pond area, combined as `total_area * sqrt(number_of_ponds)`.

Weight transformation functions are controlled by `create_voronoi.weight_method` and currently supported values are:
- `size` (default): sqrt of the plant size in people (`create_voronoi.size_measure`); needs `weight_func: mult`
- `linear`
- `square_root`
- `logarithmic`
- `sigmoid`

## Clipping / Buffering

To avoid disproportionately large Voronoi cells, especially in sparse areas, cells are clipped to a buffer around each location after creation.

- Static buffering: disable dynamic buffering with `create_voronoi.dynamic_buffering: false`. The `--buffer` flag overrides the config value at runtime.
- Dynamic buffering: enable with `create_voronoi.dynamic_buffering: true`. Each plant's radius grows with its size in people (`create_voronoi.size_measure`: `reported`, `footprint` or `combined_10` to `combined_90`; numbers in `create_voronoi.radius_calibration`). The size is the reported one or the footprint estimate (`footprint_to_people`, with a country offset and a country value for plants without a usable footprint; under `footprint` a substitute tank area instead, the country's low quantile, so that no reported number enters), for the combined measures `reported ** (1 - w) * estimate ** w` where a plant has both (`footprint_to_people.combined_footprint_weight`), times the country's `size_scale`, which makes the sizes of a country add up to its connected people.

The sweep analysis scripts support sensitivity analysis across combinations of model parameters. The configurable hooks that govern those runs are `create_voronoi.calculate_area_fn`, `create_voronoi.calculate_buffer_fn`, and `create_voronoi.prepare_data_fn`, which are resolved at runtime through `wwtp/pipelines.py`.

## Analyses

### Population Validation
Calculated population estimates are compared against HydroWASTE, using only locations where `QUAL_POP == 1` from official sources, and against European Waterbase-UWWTD data, which reports Population Equivalent rather than actual observed population.

Three validation tiers are differentiated:
- Basins with a single WWTP.
- Basins with multiple sources where at least a threshold fraction of plants appear in both datasets.
- Basins with multiple sources regardless of threshold coverage.

For both datasets, a Normalized Difference Index and a linear regression are produced.

### Population at Risk
This branch propagates organic material from unserved settlements downstream.

The workflow identifies non-served population outside WWTP service areas, assigns river segments to basins, links non-served polygons to nearby rivers, propagates organic load downstream until concentration falls below `impact_polygons_pop_params.c_limit`, and then intersects the resulting impact corridors with WorldPOP.

### Industrial Area Analysis
For this analysis, a 10 m industrial land dataset from Zenodo is downloaded and vectorized. Industrial areas are assigned to watersheds and compared against Voronoi coverage generated from industrial WWTPs selected through the annotation-derived category fields. Industrial areas not served by any such WWTP are identified and reported.

The remaining sections shift from method to use: they first show how the repository is organised, then outline the standard execution order and end-to-end data flow, and finally summarise the setup and configuration details needed to run the workflow.

## What This Repository Contains

The repository is organized around one canonical processing chain and several optional analysis or reporting branches.

| Area | Location | Purpose |
| --- | --- | --- |
| Runtime configuration | `wwtp/config.yaml` | Global parameter and path control |
| Config resolver | `wwtp/starter.py` | Resolves inherited config values and named `--level`/`--version`/... overrides |
| Main technical index | `wwtp/README.md` | Stage index and cross-stage settings |
| Merge stage | `wwtp/data_merge/` | Build the canonical WWTP dataset |
| Annotation stage | `wwtp/annotation_scripts/` | Generate grids, OSM context, and annotation merges |
| Workflow | `workflow/Snakefile`, `workflow/profiles/`, `wwtp/workflow.py` | Run the stages in order, locally or on SLURM; sweeps |
| Voronoi stage | `wwtp/create_voronoi.py` (command line), `wwtp/service_areas/` (size, weights, solver, contours, joins, overlaps, orchestrate) | Create service areas |
| Population stage | `wwtp/add_pop.py` | Attach WorldPOP counts to service areas |
| Risk stage | `wwtp/pop_at_risk_river_calculations/` | Compute non-served population and downstream risk |
| Validation stage | `wwtp/pop_validation_scripts/` | Compare outputs against HydroWASTE and Waterbase-UWWTD |
| Industrial stage | `wwtp/industrial_analysis/` | Measure industrial land not covered by eligible WWTPs |
| Figures stage | `wwtp/figures_scripts/` | Build maps, plots, and publication outputs |
| Sweep stage | `wwtp/sensitivity_analysis_scripts/` | Validate the parameter sweep (plants: real catchments; countries: JMP, Eurostat, OECD) and choose a candidate |

Each major processing directory has its own README that explains the role of the stage, the purpose of each script, the local data flow, and the configuration settings that matter for that part of the pipeline.

## Running the Pipeline

Snakemake runs every stage through its own command line (`python -m wwtp.<stage>`) and knows each stage's input and output files, so it runs only what is missing or out of date, in order, in parallel where it can. From the repository root, in the pipeline's environment (`pip install -e ".[workflow]"`):

A run does only the part it names; `snakemake` alone lists the targets and runs nothing. A run started with `nohup` on a login node survives logging out: the Snakefile replaces the session's `$TMPDIR` (removed at logout, which used to stop the run with `PermissionError: '/scratch/...'` or a missing `...-pulp.mps`) with `workflow.paths.tmp_dir` on the project disk; cluster jobs keep their own node-local `$TMPDIR`. `--profile workflow/profiles/local` runs on this machine, `--profile workflow/profiles/slurm` as SLURM jobs (one job per stage and shard); `-n` only shows the plan.

```bash
snakemake --profile workflow/profiles/slurm service_areas  # configured variant: service areas, population layers, HydroWASTE/UWWTD comparisons
snakemake --profile workflow/profiles/slurm risk       # configured variant, the rest: non-served population, river risk, population differences, industrial areas
snakemake --profile workflow/profiles/slurm analysis   # service_areas + risk
snakemake --profile workflow/profiles/slurm figures    # its figures (plus whatever of the analysis they still need)
snakemake --profile workflow/profiles/slurm sweep      # whole sweep grid: service areas + population, validation and the recommended candidate
snakemake --profile workflow/profiles/slurm size_measure_layers   # the configured variant with the size measures of workflow.size_measure_layers (footprint, combined): their population layers
snakemake --profile workflow/profiles/slurm size_measure_validation   # those layers against the released one (GB, NL, US catchments; JMP, Eurostat, OECD): data/sensitivity/sweep_validation/size_measures/results.zip
snakemake --profile workflow/profiles/slurm release_export  # one population layer in the release format (HeiGIT_WWTP_...gpkg: WWTP_SERVICE_AREAS + WWTP_LOCATIONS; variant: section release_export), with the discharge columns and the outfall (reported first, destination, the dilution outfall (DIL_*), effluent, canal flag)
snakemake --profile workflow/profiles/slurm osm_canals outfall_release --config run_once=outfall_release  # each plant's outfall (reported first, else the calculated one, the dilution outfall with 1 km to the largest river for plants of 100,000 people or more; OUT_FLAG reported / calculated, OUT_WKB), where the wastewater goes (DEST_CODE), the dilution outfall (DIL_*), modelled and reported effluent, canal flag added to the existing release file, in place (OSM canals once, first)
snakemake --profile workflow/profiles/slurm outfall_area_check  # after discharge_validation: the distance between the dilution outfall and the real one by plant size (tank area, population), found correctly and incorrectly (data/release/discharge_validation/outfall_area_*)
snakemake --profile workflow/profiles/slurm national_data   # downloads the validation references and national plant registers (login node) and describes them
snakemake --profile workflow/profiles/slurm all        # analysis + figures + sweep
snakemake --profile workflow/profiles/slurm fig1       # Figure 1 from its prepared inputs
snakemake --profile workflow/profiles/slurm annotations --config run_once=annotations  # grids, OSM context, images, labels
snakemake --profile workflow/profiles/slurm annotation_context --config run_once=annotation_context  # annotation without images: tiles, OSM per tile, merged layers
snakemake --profile workflow/profiles/slurm annotation_overlay --config run_once=annotation_overlay  # the text overlay, once the images are there
snakemake --profile workflow/profiles/slurm work_list --config run_once=work_list   # national plants (AU, CA, JP, NZ) + the plants that need a new image
snakemake --profile workflow/profiles/slurm plants_v3 --config run_once=plants_v3   # plant list v3, once the new images' results are there
snakemake --profile workflow/profiles/slurm calibration  # before any sweep: national_data + plant sizes by country, national size scale, radius rule; one zip to send back
```

`calibration` is the one cluster run the calibration needs, and it makes no service areas: `national_data`, then for every country the served share against the radius scale (`connection_radius_curves`, with the plant sizes before the national scale) and from it and our plants the tables behind `create_voronoi.footprint_to_people` (country offsets, size-free plants by country), `size_scale` and `radius_calibration.*.by_connection` (`connection_radius_calibrate`: fitted on JMP leaving one SDG region out, checked against SDG 6.3.1, Eurostat and OECD; two radius rules, the connected share alone and with the country's settled area as well, `connection_radius.radius_models`; the settled area per country goes to `create_voronoi.settled_area`). `connection_radius_plant_check` runs every configuration on the real catchments (US EPA sewersheds, GB catchments, NL CBS and purification units, Irish and Spanish agglomerations) and Mexico's census localities, and chooses (`plant_choice.csv`; nothing is written to config.yaml). Everything to send back is in `data/calibration/connection_radius/calibration_results.zip`, with the national_data results (`register_plants.csv`: every register plant and its distance to ours). The sweep runs after those values are set. `connection_radius` makes only the tables. `snakemake urban_rural` splits the same stand-in into urban and rural cells (ranked from the most urban down until JMP's urban share of the people; GHS-SMOD downloaded once) and fits and checks calibrations against JMP's urban and rural shares (`data/calibration/urban_rural/urban_rural_results.zip` to send back; `notes/urban_rural_calibration_2026-12-09.md`). Its result is the size measure `combined_25_ur`: each country's own radius from JMP's urban share and, where the circles serve more rural people than JMP reports, service areas cut to the land near towns (`urban_rural_masks`, `near_town.gpkg`) and around the plant. `snakemake calibration_figures` draws the three Extended Data figures of the calibration and writes the numbers its Methods text quotes (`data/figures/calibration/`, from the tables; section `calibration_figures`); `paper/methods_calibration.tex` is that text (`paper/calibration_standalone.tex` compiles it on its own). After the sweep, `snakemake validation_figures` draws the validation of the recommended candidate: per-country maps of the per-plant error by plant size (GB, NL, US catchments; HydroWASTE reported values), maps of our national shares against JMP, OECD and Eurostat, a regions-and-countries figure, and the tables behind them (`data/figures/validation/validation_results.zip`; section `validation_figures`).

The annotation works on one set of plants, `NEW_01_GENERATEGRIDS.paths.annotation_points_filepath` (now `data/heigit_sizes/plants_without_size_and_new_plants.gpkg`: the plants without a HeiGIT size and the new plants; every plant needs a unique integer `idx`), with its own folders (`data/annotations/new_plants/`). `annotation_context` needs no images: the OSM planet, downloaded once and filtered to the tags of the annotation (`osm_planet`, osmium-tool, installed by itself if missing), the tiles and the OSM features of each tile cut from it (`annotation_grids`; the same features the Overpass query gave, all from one dated snapshot) and the merged OSM layers (`wastewater_join`). `annotation_overlay` draws the OSM labels on the images (`download_bing_annotate`, one job per shard) once they are in `download_bing_annotate.paths.annotations_images_dir` (Sukanya's `/mnt/sds-hd/sd17f001/sukanya/wtp_seg/2026_global_extra/Images_z17_512/`: `<row>.png` and `ref.geojson`, whose `idx` is the plant's row in the list the images were made from, `download_bing_annotate.paths.images_ref_list`); it stops before submitting anything while `ref.geojson` is missing, and draws only the plants listed there. Each image is placed by its own point in `ref.geojson` (`<n>.png` is the feature whose `idx` is n: `annotations.image_names`), and its OSM features come from the tile at its place: its own tile when that is centred on it, else another tile centred on it, else all tiles overlapping it. Nothing stops the run: every image gets a row in the match report (`download_bing_annotate.paths.match_report_dir`: plant, image, distance to the plant, OSM tiles and how they were found, features, labels, error). Since 19 Nov 2026 the set is the 5,384 new plants (`Images_z17_3072/Images_z17_512`: 3072 px at 1.194 m/px, i.e. NEW_01's 3,669 m tile; `ref.geojson` rows = `data/heigit_sizes/new_plants_reference_2026-11-19.csv`); its overlay goes to its own folder. The Overpass download (`NEW_02_...`, public servers) is no longer part of the workflow: the free servers answered too slowly for 17,500 tiles (`snakemake overpass_benchmark`, 18 Nov 2026); it stays for small sets. Its stamps carry the points file's name, so an earlier set never counts as done. `merge_annotations` and the QA scripts stay on the first global run (`all_merged_v2.gpkg`, its inference results and images).

The sweep validation's reference files (GB catchments, CBS, EPA sewersheds, JMP, Eurostat, OECD) are downloaded by the local rule `national_data_fetch` (URLs in `national_data.sources`); it needs internet on the node that runs Snakemake and keeps files that are already in `data/validation_data/`. `national_data` also writes `data/validation_data/national_data/register_plants.gpkg` (every plant of the national registers with its distance to ours), `peek.md` (structure of every downloaded file) and `results.zip`.

The plant list v3 (`wwtp/data_merge/README.md`): `work_list` makes the national plants (`data/national_plants/`: Australia, Canada, Japan, New Zealand from their registers, OpenStreetMap and HydroWASTE) and the work list (`data/heigit_sizes/plants_without_size_and_new_plants.gpkg`: v2 plants without detected tanks, the national plants, and the plants of the corrected EU file `data/extra_points/final_W_europe_WWT_dec3.geojson` that v2 lacks; the EU file is the truth for locations in its countries). The work list is the annotation set. Once its images have tank detections and site categories, `plants_v3` writes `data/all_annotated_v3.gpkg`: v2 with the removed, moved and new plants, the new results, same sites (500 m) merged, plants without a location left out and every plant renumbered (`idx_v2` keeps the old number). The analysis runs on it with `correct_locations_w_OSM.version: '3'` (the first section: a version set on a later section, e.g. `create_voronoi`, changes only that section, and the calibration and `add_pop` stayed on v2).

`sweep_layers` builds only the service areas + population of the sweep grid, without the validation (`sweep_validation`: plants against GB and NL catchments, countries and SDG regions against JMP, Eurostat and OECD; see `wwtp/sensitivity_analysis_scripts/README.md`; result in `data/sensitivity/sweep_validation/summary.md`). Approach 0 never reads the basins, so the sweep computes it once per weighting and extent (at the configured level) and hard-links those files to the other levels' names (`share_approach0_pop__*`): 144 instead of 216 `create_voronoi` and `add_pop` jobs. The linked layers keep the shared level's `HYBAS_ID`/`basin_area` columns; the sweep validation scores approach 0 once and takes the groups from the configured level.

- The configured variant is the one `create_voronoi` sets in `wwtp/config.yaml` (level, version, buffer, weighting, size measure); the sweep grid is the `sweep` section. Change either there or in an overlay, not on the command line, so the files Snakemake expects match what the stages write.
- One-time stages are never part of a run unless named: `combine_locations`, the image annotation (`annotation_grids`, `wastewater_join`, `download_bing_annotate`, `merge_annotations`, together `annotations`; `annotation_context` = the first two, `annotation_overlay` = the text overlay), `download_pop`, and the plant list v3 (`work_list` = `national_plants` + `make_work_list`; `plants_v3` = `make_plants_v3`). A run takes their outputs as they are (`all_annotated_v2.gpkg`, the WorldPop rasters behind `{data_dir}/workflow/stamps/download_pop.done`) and stops before submitting anything if one is missing. Include them for one run with `--config run_once=annotations,download_pop` after the targets (`--config` takes every word that follows it, so `snakemake analysis --config run_once=merge_annotations`), or for good in `workflow.run_once`; forcing them (`-R annotation_grids`) also needs them named. If the WorldPop rasters are already in place without the stamp, `touch` it.
- `analysis` (= `service_areas` + `risk`) builds, for the configured variant: basins, service areas (approaches 0 and 1, and 2 with `city_voronoi`), population layers, the non-served population (`create_rasters` as `workflow`-configured country shards plus a merge), rivers, impact polygons, population at risk, the population differences, the HydroWASTE/UWWTD comparisons and unconnected industrial areas. `figures` draws the variant's figures; `fig1` stays out of `all` because its inputs are prepared by hand.
- SLURM threads, memory and runtime per stage are in `wwtp/config.yaml`, section `workflow.resources`; job logs go to `{data_dir}/workflow/logs/`. Stages whose outputs cannot be listed in advance (downloads, plots) leave a marker in `{data_dir}/workflow/stamps/`.
- On outputs made before the workflow existed (by the former shell wrappers), run `snakemake --touch` once: it marks them as up to date instead of recomputing them.
- A single stage still runs on its own, e.g. `python -m wwtp.create_voronoi --approach 1 --weight-func add` for a one-off additive run.

## Project Data Flow

```mermaid
graph TD
	A[(HydroWASTE and country additions)] --> B[combine_locations]
	B --> C[(Canonical merged WWTP layer)]

	D[(HydroBASINS zip archives)] --> E[combine_watersheds]
	E --> F[(Combined watershed layers)]

	C --> G[annotation_grids]
	G --> H[(annotation grids and OSM context)]
	H --> I[download_bing_annotate]
	I --> J[(annotated imagery)]
	J --> K[merge_annotations]
	K --> L[(annotation-enriched WWTP layer)]

	M[(WorldPOP rasters)] --> N[download_pop]
	L --> O[create_voronoi]
	F --> O
	O --> P[(Voronoi service areas)]
	N --> Q[(population raster store)]
	P --> R[add_pop]
	Q --> R
	R --> S[(population-enriched Voronoi layers)]

	S --> T[create_rasters]
	T --> T1[(raster country statistics)]
	T --> U1[find_unserved_pop]
	F --> U3
	V[(HydroRIVERS)] --> U3
	U1 --> U2[find_diff_pop]
	U1 --> U3[assign_rivers_to_basin]
	U3 --> U4[find_intersection_river]
	U4 --> U5[impact_polygons_pop]
	U5 --> W[find_pop_in_danger_pop]
	W --> X[(population-at-risk outputs)]

	S --> Y[verification_script, hw_comparison, eu_comparison]
	Y --> Z[(validation outputs)]

	AZ[(Zenodo industrial land-cover source)] --> AA[download_and_vectorize]
	AA --> AA1[(vectorized industrial areas)]
	L --> AA2[find_unconnected_industrial_areas]
	F --> AA2
	AA1 --> AA2
	AA2 --> AB[(industrial coverage outputs)]

	S --> AC[composite_area_population_plots]
	X --> AD[pop_at_risk_figures]
	T1 --> AG[piechart_figure, piechart_interactive]
	AG --> AH[(static and interactive piecharts)]
	S --> AI[sizes_interactive_map]
	AI --> AJ[(interactive size map)]
	AB --> AE[interactive_unconnected_industrial_map]
	AE --> AF[(unconnected-industrial HTML map)]
```

Notes on this diagram:
- `find_diff_pop` is a dead end: nothing downstream depends on its output.
- Only `find_unconnected_industrial_areas` reads the annotation-enriched WWTP layer; `download_and_vectorize` has no annotation dependency, so the two industrial-analysis stages are shown as gated separately.
- `composite_area_population_plots` reads the population-enriched Voronoi layers directly and does not consume validation or population-at-risk outputs.
- `piechart_figure, piechart_interactive` (static and interactive) reads the raster country statistics produced by `create_rasters`; `sizes_interactive_map` reads the population-enriched Voronoi layers directly, not the raster statistics.

## Environment Creation

The code is the `wwtp` package (folder `wwtp/`; it was called `src` until November 2026) and its metadata is `pyproject.toml` at the repository root. A minimal local environment can be created from the repository root. An environment installed before the rename needs `python -m pip install -e .` once more.

### PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

### Bash
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

To install the test dependencies as well:

```bash
python -m pip install -e ".[test]"
```

Practical prerequisites:
- Python 3.11 or newer.
- Snakemake for the workflow (`pip install -e ".[workflow]"`, which also brings the SLURM executor plugin).
- Access to the geospatial inputs under `data/`.
- SLURM access for `workflow/profiles/slurm`.

## Checks: pre-commit and CI

`pre-commit install` once per clone (pre-commit itself is best installed apart from the pipeline's environment, e.g. `pipx install pre-commit`) runs on every commit: ruff (lint and format), gitleaks (secrets), large files (> 5 MB), YAML/TOML syntax, line endings, nbstripout for notebooks and shellcheck for the remaining shell scripts. `pre-commit run --all-files` checks everything. The ruff reformatting commit is listed in `.git-blame-ignore-revs` (`git config blame.ignoreRevsFile .git-blame-ignore-revs`).

GitHub Actions (`.github/workflows/`): on every push and pull request the hooks and the whole test suite with coverage (the floor in `.coveragerc` only rises); weekly and on demand the slow end-to-end checks on the mock world against the stored golden outputs, through the stage command lines and through Snakemake.

## Starter Data Files You Need Before Running

The pipeline relies on input data artifacts. Without these files or their configured equivalents, the workflow cannot complete.

| Data file or directory | Consumed by | Status in this workspace |
| --- | --- | --- |
| `data/Enhanced_HW_WWTP__jun20_2025.geojson` | geometry correction and merge bootstrap | present |
| `data/wastewater_plant.geojson` | OSM-based location correction | present |
| `data/DL_results/csvv2-2.zip` | legacy segmentation merge (`--variant old`) | present |
| `data/DL_results/aftersort.geojson` | legacy segmentation index mapping | present |
| `data/extra_points/Canada_14_03_2025.csv` | final merge enrichment | present |
| `data/extra_points/Germany_Hydra_waste_geospatial_corrected.geojson` | final merge enrichment | present |
| `data/final_data_source/final_W_europe_WWT_dec3.geojson` | final merge enrichment | present |
| `data/final_data_source/Thailand_500m_merged.geojson` | final merge enrichment | present |
| `data/final_data_source/final_USA_WWT_dec3.geojson` (or another file set in `final_data_merge.paths.us_new_filepath`) | final merge enrichment | missing at default path |
| `data/hydroshed_river_levels/lvl{level}/` | watershed combination (`combine_watersheds`) | needed for the default `level=6` and for every level the sweep runs (5, 6, 7) |
| `data/cleaned_hydrowaste.csv` | weighted Voronoi input features | present |
| `data/bboxes.csv` | weighted Voronoi support table | present |
| `data/cities.csv` | optional city-based Voronoi approach | present |
| `data/hydrorivers.gpkg` | river assignment and downstream risk chain, discharge columns of the release (`discharge`, with its spatial index) | missing |
| `data/hydrosheds_v11/` | discharge columns of the release: HydroSHEDS v1.1 flow directions, accumulation, mask | downloaded by `snakemake hydrosheds` |
| `data/validation_data/outfalls/` | discharge validation: real outfalls (UWWTD Article 15 tables of reference years 2022 and 2024 from the EEA's GitHub repository eeadata/WISE.UWWTD.Public, Canada WSER, US ECHO ICIS-NPDES), HydroWASTE and HydroLAKES (option 3), `manifest.json` | downloaded by `discharge_truth` (login node); the UWWTD and HydroWASTE zips are also in git (`git add -f`) |
| `data/watergap3/wastewater_contribution.nc` | river flow, only with `discharge_dilution.flow_source` watergap3 (not used since 8 Dec 2026): the WaterGAP 3 team's monthly discharge at 5 arc-minutes (Europe, 2015-2024; section `river_flow`) | copied to the cluster by hand (not downloadable; not in git) |
| `data/north_90m/` | north of 60°N and where HydroSHEDS lacks its 3 arc-second accumulation (option 3, river flow): Hydrography90m tiles (3 arc-seconds, from the MERIT Hydro DEM; CC BY-NC 4.0) around the release's plants there, `manifest.json`; MERIT Hydro tiles put here by hand are read too | downloaded by `hydrography90m` (login node) |
| `data/osm_canals/canals.gpkg` | the outfall's canal flag: OpenStreetMap canals and drains (waterway=canal / drain, water=canal) of the planet (ODbL), `canals_info.json` (planet, OSM date) | downloaded and filtered by `osm_canals` (a cluster job, once; ~90 GB planet, deleted afterwards) |
| `data/extra_points/UWWTD_TreatmentPlants.gpkg` | EU validation comparison | present |
| `data/boundaries/ne_110m_admin_0_countries.shp` (+ sidecars) | figures and country overlays | present |

In addition, two canonical defaults point to external cluster paths and must usually be overridden locally:
- `merge_seg_results.paths.seg_results_filepath`
- `download_bing_annotate.paths.annotations_images_dir` (and related annotation-output paths)

If you only need to read or modify execution settings, start with `wwtp/config.yaml` and `wwtp/README.md`. The shell launchers orchestrate execution, but the pipeline dependencies are the data files above.

## Configuration Parameters You Usually Need To Change

The defaults are a mix of portable relative paths and environment-specific cluster paths. Before a local run, check at least the following keys.

| Config key | Why you may need to change it |
| --- | --- |
| `merge_seg_results.paths.seg_results_filepath` | Defaults to a cluster-only segmentation CSV path |
| `download_bing_annotate.paths.annotations_images_dir` | Defaults to a cluster-only imagery directory |
| `download_bing_annotate.paths.annotated_images_output_dir` | Defaults to a cluster-only annotated-image directory |
| `merge_annotations.paths.annotations_results_filepath` | Defaults to a cluster-only annotation results CSV |
| `annotations_inspection.paths.annotations_verf_image_outpath_dir` | Defaults to a cluster-only QA output directory |
| `correct_locations_w_OSM.paths.paul_corrected_filepath` | Must point to the corrected HydroWASTE source you actually have |
| `combine_watersheds.paths.watersheds_zip_dir` | Must match where the HydroBASINS zip files were placed |
| `create_voronoi.level` | Controls HydroBASINS granularity |
| `create_voronoi.buffer` | Controls static clip radius when dynamic buffering is off |
| `create_voronoi.weight_method` | Controls weight transformation |
| `create_voronoi.weight_func` | Controls multiplicative vs additive weighted distance |
| `create_voronoi.dynamic_buffering` | Switches between static and dynamic clipping |
| `create_voronoi.size_measure` | Plant size in people (`reported`, `footprint`, or `combined_10` to `combined_90`: both where a plant has both, the number is the footprint weight in percent) for the service radius and `size` weights |
| `create_rasters.zoom_level` | Controls raster/tile resolution used in the risk workflow |
| `find_unserved_pop.figures.pop_threshold` | Controls thresholding of non-served population polygons |
| `find_intersection_river.x_distance` | Controls maximum river-match distance for non-served polygons |
| `impact_polygons_pop.impact_polygons_pop_params.*` | Controls downstream organic-load propagation |
| `find_unconnected_industrial_areas.industrial_category_numbers` | Controls which annotation categories are treated as industrial WWTPs |

`wwtp/starter.py` resolves values in canonical YAML order. Earlier sections define shared values and later sections inherit them with `null`. Named CLI overrides (`--level`, `--buffer`, ...) take precedence over the resolved config.

### Config layers

`wwtp/config.yaml` is the portable base. On top of it, in this order:

1. overlay files listed in `WWTP_CONFIG_OVERLAYS` (separated by `:`), e.g. a `config.cluster.yaml` with cluster paths and worker counts (see `wwtp/config.cluster.example.yaml`);
2. `wwtp/config.local.yaml` if it exists (git-ignored, per machine);
3. `--set SECTION.KEY=VALUE` on any stage's command line (repeatable).

An overlay can only change keys the base already has, so a typo fails at load. `python -m wwtp.starter show <section> [--set ...]` prints what a stage will use, including `config_layers`; every run manifest records the same list.

### Typed settings

Each section has a pydantic model in `wwtp/settings.py`. After the layers and CLI overrides are applied, `load_config` checks the section against it: types, allowed values (`weight_method`, `weight_func`, `size_measure`, ...), positive counts and sizes, and cross-field rules (`weight_method: size` needs `weight_func: mult`; `dynamic_buffering` needs a `size_measure` with a `radius_calibration` entry; `start_year` ≤ `end_year`). A failure names every bad key, e.g. `create_voronoi.n_points: Input should be greater than 0`. A new config key goes into config.yaml and into its model; `wwtp/tests/unit/test_settings.py` fails while the two disagree. Stages still receive a dict; `settings.parse(section, cfg)` gives the model for attribute access.

Every stage takes the same named overrides of the run parameters: `--level`, `--version`, `--buffer`, `--weight-method`, `--weight-func`, `--dynamic-buffering`, `--size-measure` (the workflow passes all seven).

## What Is Missing Or External To The Repository

The repository is not fully self-contained. Several required inputs are expected to exist outside the code.

- Satellite imagery for annotation is not downloaded by the pipeline; the code expects an existing image directory.
- Annotation inference CSV outputs are treated as external inputs to the merge-back stage.
- Some default paths in `wwtp/config.yaml` point to cluster-local storage and must be replaced for local execution.
- HydroBASINS zip archives must be placed manually under `data/hydroshed_river_levels/lvl{level}` before watershed combination.
- The corrected HydroWASTE source referenced by `correct_locations_w_OSM.paths.paul_corrected_filepath` is used by the pipeline, but the publication metadata for that correction source is not embedded in the repository.
- River matching distance is configurable via `find_intersection_river.x_distance` (default 5000 m).

## Section Documentation

The section READMEs under `wwtp/` are the detailed reference documents for each stage.

| Section | Detailed documentation |
| --- | --- |
| `wwtp/` technical index | `wwtp/README.md` |
| Data merge | `wwtp/data_merge/README.md` |
| Annotation | `wwtp/annotation_scripts/README.md` |
| Population and river-risk calculations | `wwtp/pop_at_risk_river_calculations/README.md` |
| Validation | `wwtp/pop_validation_scripts/README.md` |
| Figures and exports | `wwtp/figures_scripts/README.md` |
| Industrial analysis | `wwtp/industrial_analysis/README.md` |
| Sensitivity analysis | `wwtp/sensitivity_analysis_scripts/README.md` |
