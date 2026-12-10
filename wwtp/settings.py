"""Typed settings: one pydantic model per config.yaml section.

``starter.load_config`` validates every section after the layers (base file,
overlays, ``config.local.yaml``, ``--set``) and the CLI overrides are applied, and
before paths are expanded. A wrong type, an unknown or missing key, a value
outside its allowed set (``weight_method``, ``size_measure``, ...) or a broken
cross-field rule stops the stage at load with the section and key named.

Values come back as plain dicts, as before, with two normalisations: ``level``
and ``version`` are always strings (``--set combine_watersheds.level=7`` gives
the int 7), and numbers typed as float here are floats.

Adding a key to config.yaml means adding it to its model here;
``wwtp/tests/unit/test_settings.py`` checks every section of config.yaml
validates and every model has a section.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
    model_serializer,
    model_validator,
)


def _digits(value):
    """Accept 6 or '6' for a level/version and keep it as the string the path templates use."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value


Level = Annotated[str, BeforeValidator(_digits), Field(pattern=r"^(0?[1-9]|1[0-2])$")]  # HydroBASINS levels 1-12
Version = Annotated[str, BeforeValidator(_digits), Field(pattern=r"^\w+$")]
WeightMethod = Literal["linear", "square_root", "logarithmic", "sigmoid", "size"]
WeightFunc = Literal["", "mult", "add"]
# weights: footprint_to_people.combined_footprint_weight (service_areas.size.COMBINED_MEASURES)
CombinedMeasure = Literal[
    "combined_10", "combined_20", "combined_25", "combined_30", "combined_40", "combined_50",
    "combined_60", "combined_70", "combined_75", "combined_80", "combined_90", "combined_25_spread",
    "combined_25_ur",
]  # fmt: skip
SizeMeasure = Literal["reported", "footprint", CombinedMeasure]
Paths = dict[str, str]  # resolved path templates; every key must have a value by now
Fraction = Annotated[float, Field(ge=0, le=1)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Section(Strict):
    """A config.yaml section."""


PopulationYear = Annotated[int, Field(ge=2000, le=2100)]


class RunParams(Section):
    """The seven run parameters that pick a service-area variant (and its output paths)."""

    level: Level
    version: Version
    buffer: NonNegativeInt
    weight_method: WeightMethod
    weight_func: WeightFunc
    dynamic_buffering: bool
    size_measure: SizeMeasure | None

    @model_validator(mode="after")
    def _consistent(self):
        if self.weight_method == "size" and self.weight_func != "mult":
            raise ValueError("weight_method 'size' needs weight_func 'mult' (multiplicative weighted distance)")
        if self.dynamic_buffering and self.size_measure is None:
            raise ValueError("size_measure must be configured when dynamic_buffering is true")
        return self


class Figures(Strict):
    approach: Literal[0, 1]


class Workers(Strict):
    max_workers: PositiveInt


class FootprintToPeople(Strict):
    """people = 10 ** (intercept + country offset + slope * log10(footprint m2)); unsized plants get
    unsized_people, or their country's value in unsized_people_by_country (ISO 3166 alpha-2 keys); plants
    never imaged their country's value in no_image_people_by_country. Under size_measure footprint unsized
    plants get a substitute tank area instead (unsized_footprint_m2[_by_country], never imaged
    no_image_footprint_m2_by_country). combined_*: reported ** (1 - w) * estimate ** w, w per measure."""

    intercept: float
    slope: PositiveFloat
    unsized_people: PositiveFloat
    country_offsets: dict[str, float]
    unsized_people_by_country: dict[str, PositiveFloat]
    no_image_people_by_country: dict[str, PositiveFloat]
    unsized_footprint_m2: PositiveFloat
    unsized_footprint_m2_by_country: dict[str, PositiveFloat]
    no_image_footprint_m2_by_country: dict[str, PositiveFloat]
    combined_footprint_weight: dict[CombinedMeasure, Fraction]

    @model_validator(mode="after")
    def _every_combined_measure_weighted(self):
        missing = sorted(set(CombinedMeasure.__args__) - set(self.combined_footprint_weight))
        if missing:
            raise ValueError(f"combined_footprint_weight has no weight for {missing}")
        return self


class RadiusByConnection(Strict):
    """r10k_km = min(max_km, exp(intercept + slope * logit(C) + spread_slope * log(S))).

    C: connected share of the plant's country (``connected_share``); S: its settled area, km2 of 1 km
    cells with people per 1,000 people (``settled_area``). ``spread_slope`` 0: no spread term (S not read).
    """

    intercept: float
    slope: float
    spread_slope: float
    max_km: PositiveFloat


class RadiusCalibration(Strict):
    """Circle radius = r10k * (people / 10,000) ** radius_exponent.

    r10k is the country's ``by_country`` value, else the ``by_connection`` value in countries with a
    connected share, else ``radius_at_10k_people_km``. In the countries of ``rural_fringe_km`` a service area
    keeps only the near-town land (paths.rural_keep, ``urban_rural masks``) and the plant's own disc of
    that width (km). With ``connection_width_m`` every service area's pieces are joined to its plant by a
    strip of that width along the terrain (paths.elevation_dir; ``service_areas.connect``), a climb of one
    metre costing ``connection_uphill_m_per_m`` metres of route, after the shape is tidied: pieces closer
    than 2 x ``connection_merge_m`` merged, corners rounded by ``connection_round_m``, holes filled.
    """

    radius_exponent: PositiveFloat
    radius_at_10k_people_km: PositiveFloat
    by_connection: RadiusByConnection | None = None  # absent: radius_at_10k_people_km in every country
    by_country: dict[str, PositiveFloat] | None = None  # r10k (km) by ISO 3166 alpha-2
    rural_fringe_km: dict[str, PositiveFloat] | None = None
    connection_width_m: PositiveFloat | None = None
    connection_uphill_m_per_m: NonNegativeFloat | None = None
    connection_merge_m: NonNegativeFloat | None = None
    connection_round_m: NonNegativeFloat | None = None

    @model_serializer(mode="wrap")
    def _without_unset_extras(self, handler):
        # the per-country values only where a calibration has them: the other entries stay as written
        data = handler(self)
        for key in (
            "by_country", "rural_fringe_km", "connection_width_m", "connection_uphill_m_per_m", "connection_merge_m",
            "connection_round_m",
        ):  # fmt: skip
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ServiceAreaParams(RunParams):
    """Keys create_voronoi and find_unconnected_industrial_areas share (both build service areas)."""

    max_workers: PositiveInt
    n_points: PositiveInt
    threshold: NonNegativeInt
    sigma: NonNegativeInt
    percent_threshold: NonNegativeInt
    basin_column_name: str
    country_output_column: str
    country_boundary_column: str
    site_id_column: str
    old_site_id_column: str
    calculate_area_fn: str
    calculate_buffer_fn: str
    area_fn_kwargs: dict[str, Any]
    prepare_data_fn: str
    overwrite_existing: bool
    temp_voronoi_overwrite: bool
    flush_size: PositiveInt
    max_buffer: PositiveInt
    reported_size_columns: list[str]
    reported_size_skip: dict[str, dict[str, list[int]]]
    footprint_to_people: FootprintToPeople
    radius_calibration: dict[SizeMeasure, RadiusCalibration]
    connected_share: dict[str, Fraction]
    settled_area: dict[str, PositiveFloat]  # km2 of 1 km cells with people per 1,000 people, by country
    size_scale: dict[SizeMeasure, dict[str, PositiveFloat]]
    scipy_true: bool
    cv2_true: bool
    industrial_category_numbers: list[int]
    mix_use_categories: list[int]
    csv_files: bool
    sindex_concurrency: bool
    remove_industrial: bool
    return_boolean: bool
    force_country_rejoin: bool
    paths: Paths

    @model_validator(mode="after")
    def _calibrated(self):
        if self.dynamic_buffering and self.size_measure not in self.radius_calibration:
            raise ValueError(
                f"size_measure {self.size_measure!r} has no radius_calibration entry; choose one of "
                f"{sorted(self.radius_calibration)} or add it with wwtp.calibration.service_radius"
            )
        spread = [
            m
            for m, c in self.radius_calibration.items()
            if c.by_connection is not None and c.by_connection.spread_slope != 0
        ]
        if spread and not self.settled_area:
            raise ValueError(f"radius_calibration {spread} use a spread term but settled_area is empty")
        row = self.radius_calibration.get(self.size_measure) if self.dynamic_buffering else None
        if row is not None and row.rural_fringe_km and not self.paths.get("rural_keep"):
            raise ValueError(
                f"radius_calibration.{self.size_measure}.rural_fringe_km needs paths.rural_keep "
                "(the near-town land of urban_rural masks)"
            )
        if row is not None and row.connection_width_m and not self.paths.get("elevation_dir"):
            raise ValueError(
                f"radius_calibration.{self.size_measure}.connection_width_m needs paths.elevation_dir "
                "(the HydroSHEDS DEM of the hydrosheds_dem stage)"
            )
        return self


class YearRange(Strict):
    start_year: int
    end_year: int
    include_2014: bool

    @model_validator(mode="after")
    def _ordered(self):
        if self.start_year > self.end_year:
            raise ValueError(f"start_year {self.start_year} is after end_year {self.end_year}")
        return self


# --------------------------------------------------------------------------- #
# Data merge and annotation                                                   #
# --------------------------------------------------------------------------- #
class CorrectLocationsWOSM(Section):
    version: Version
    rad: PositiveInt
    country_output_column: str
    country_boundary_column: str
    paths: Paths


class RunManifest(Section):
    hash_max_mb: NonNegativeInt
    paths: Paths


class MergeSegResults(Section):
    version: Version
    paths: Paths


class FinalDataMerge(Section):
    version: Version
    threshold: NonNegativeInt
    osm_threshold: NonNegativeInt
    paths: Paths


class CombineWatersheds(Section):
    level: Level
    paths: Paths


class GridAnnotations(Strict):
    cell_size: PositiveInt
    factor: PositiveFloat


class Generategrids(Section):
    version: Version
    annotations: GridAnnotations
    paths: Paths


class OverpassEndpoint(Strict):
    url: str
    workers: PositiveInt


class OverpassAnnotations(Strict):
    overpass_endpoints: list[OverpassEndpoint] = Field(min_length=1)
    user_agent: str = Field(min_length=1)
    output_mode: Literal["geom", "body"]
    query_timeout_seconds: PositiveInt
    request_timeout_seconds: PositiveFloat
    refused_pause_seconds: NonNegativeFloat
    max_attempts: PositiveInt
    progress_every: PositiveInt


class OverpassBenchmarkSettings(Strict):
    candidates: list[OverpassEndpoint] = Field(min_length=1)
    sample_tiles: PositiveInt
    cell_size: PositiveInt
    factor: PositiveFloat
    compare_tiles: NonNegativeInt
    min_answered_share: Annotated[float, Field(ge=0, le=1)]
    min_agreement: Annotated[float, Field(ge=0, le=1)]
    time_budget_minutes: PositiveFloat
    random_seed: int
    user_agent: str = Field(min_length=1)
    output_mode: Literal["geom", "body"]
    query_timeout_seconds: PositiveInt
    request_timeout_seconds: PositiveFloat
    refused_pause_seconds: NonNegativeFloat


class OverpassBenchmark(Section):
    version: Version
    annotations: OverpassBenchmarkSettings
    paths: Paths


class OsmPlanet(Section):
    version: Version
    planet_urls: list[str] = Field(min_length=1)
    keep_planet: bool
    osmium_version: str
    micromamba_url: str
    download_chunk_mb: PositiveInt
    request_timeout_seconds: PositiveFloat
    workers: PositiveInt
    tiles_per_task: PositiveInt
    paths: Paths


class ExtractOsm(Section):
    version: Version
    overwrite_existing: bool
    annotations: OverpassAnnotations
    paths: Paths


class BingAnnotations(Strict):
    cell_size: PositiveInt
    factor: PositiveFloat
    image_size_px: PositiveInt
    zoom_level: PositiveInt
    base_z17_resolution: PositiveFloat
    max_workers: PositiveInt
    georeferenced: bool
    label_font_px: PositiveFloat
    label_halo_px: NonNegativeFloat
    dpi: PositiveInt
    target_size_px: PositiveInt
    mercator_tile_size_px: PositiveInt
    imagery_reference_tile_size_px: PositiveInt
    image_names: Literal["ref_idx", "ref_row"]
    earth_radius_m: PositiveInt
    random_seed: int


class DownloadBingAnnotate(Section):
    version: Version
    max_image_offset_m: PositiveFloat
    annotations: BingAnnotations
    paths: Paths


class MergeAnnotations(Section):
    version: Version
    paths: Paths


class InspectionAnnotations(Strict):
    n_sample_size: PositiveInt
    random_seed: int


class AnnotationsInspection(Section):
    annotations: InspectionAnnotations
    paths: Paths


class CopyFalsyImages(Section):
    version: Version
    paths: Paths


class Seed(Strict):
    random_seed: int


class Sampling(Strict):
    n_per_class: PositiveInt


class SampleAnnotationsByClass(Section):
    annotations: Seed
    sampling: Sampling
    paths: Paths


class WastewaterJoin(Section):
    version: Version
    overwrite_existing: bool
    paths: Paths


class GeotiffExport(Strict):
    id_field: str
    output_width_px: PositiveInt
    output_height_px: PositiveInt
    dpi: PositiveInt
    image_format: Literal["tif", "png"]


class ExportGeotiff(Section):
    version: Version
    export: GeotiffExport
    paths: Paths


# --------------------------------------------------------------------------- #
# Service areas and population                                                #
# --------------------------------------------------------------------------- #
class DownloadPop(Section, YearRange):
    worldpop_2014_url_template: str
    worldpop_yearly_url_template: str
    country_limit: NonNegativeInt
    paths: Paths


class CreateVoronoi(ServiceAreaParams):
    city_voronoi: bool
    duckdb_cond: bool


class AddPop(RunParams, YearRange):
    add_pop_max_workers: PositiveInt
    country_output_column: str
    overwrite_existing: bool
    paths: Paths


class SourceRule(Strict):
    """One dataset of SOURCE_DS / SOURCE_ID (release_export.sources)."""

    label: str
    where: dict[str, str]
    present: list[str] = Field(min_length=1)
    id_columns: list[str]
    id_pattern: str | None
    id_width: PositiveInt | None


class ReleaseLayers(Strict):
    areas: str
    points: str


class ReleaseExport(RunParams):
    """A population layer in the release format (two layers, the columns in order)."""

    approach: Literal[0, 1, 2]
    layers: ReleaseLayers
    columns: list[str] = Field(min_length=1)
    renames: dict[str, str]
    empty_columns: list[str]
    missing_text: list[str]
    hw_id_columns: list[str] = Field(min_length=1)
    hw_id_pattern: str
    sources: list[SourceRule] = Field(min_length=1)
    weights_from_size: bool
    sort_by: list[str] = Field(min_length=1)
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        needed = {"WASTE_ID", "WKT_WWTP", "HW_WASTE_ID", "HYBAS_ID", "SOURCE_DS", "SOURCE_ID", "weights"}
        missing = sorted(needed - set(self.columns))
        if missing:
            raise ValueError(f"columns must include {missing}")
        unknown = sorted(set(self.empty_columns) - set(self.columns))
        if unknown:
            raise ValueError(f"empty_columns not in columns: {unknown}")
        if self.weights_from_size and self.weight_method != "size":
            raise ValueError("weights_from_size needs weight_method 'size' (sqrt(plant size) weights)")
        return self


class Discharge(Section):
    """Where each plant's wastewater reaches a river or the sea (wwtp/data_merge/discharge.py)."""

    continents_3s: list[Literal["af", "as", "au", "eu", "na", "sa"]] = Field(min_length=1)
    url_3s: str
    url_15s: str
    request_timeout_seconds: PositiveInt
    max_land_move_m: NonNegativeFloat
    max_path_km: PositiveFloat
    area_low: Annotated[float, Field(gt=0, le=1)]
    area_high: Annotated[float, Field(ge=1)]
    headwater_start_km2: PositiveFloat
    larger_river_radius_km: NonNegativeFloat
    main_option: Literal["first_river", "larger_river"]
    block_deg: PositiveFloat
    gdal_cache_mb: PositiveInt
    min_share_ok: Fraction
    report_max_hops: PositiveInt
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        for name, url in (("url_3s", self.url_3s), ("url_15s", self.url_15s)):
            if "{layer}" not in url or "{region}" not in url:
                raise ValueError(f"{name} must hold {{layer}} and {{region}}")
        if self.larger_river_radius_km > self.max_path_km:
            raise ValueError("larger_river_radius_km must not exceed max_path_km (the window holds max_path_km)")
        return self


class TypeFactor(Strict):
    municipal: PositiveFloat
    industrial: PositiveFloat
    heavy_industrial: PositiveFloat


class DischargeDilution(Section):
    """Option 3 of the discharge location: dilution-based outfalls (wwtp/data_merge/discharge_dilution.py)."""

    size_column: str
    category_column: str
    heavy_categories: list[int]
    industrial_categories: list[int]
    type_factor: TypeFactor
    hydrowaste_estimated_quality: PositiveInt
    hydrowaste_encoding: str
    per_capita_l_day_range: Annotated[list[PositiveFloat], Field(min_length=2, max_length=2)]
    df_min: Annotated[float, Field(gt=1)]
    min_upstream_km2: NonNegativeFloat
    bank_km: NonNegativeFloat
    footprint_area_column: str
    heavy_km: NonNegativeFloat
    heavy_q_m3s: NonNegativeFloat
    size_breaks: list[PositiveFloat] = Field(min_length=1)
    cap_km: list[PositiveFloat] = Field(min_length=2)
    flow_source: Literal["hydrorivers", "watergap3"]
    min_lake_km2: NonNegativeFloat
    large_plant_people: PositiveFloat
    large_plant_km: PositiveFloat
    reach_snap_m: PositiveFloat
    block_deg: PositiveFloat
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        if len(self.cap_km) != len(self.size_breaks) + 1:
            raise ValueError("cap_km needs one cap more than size_breaks has breaks")
        if self.size_breaks != sorted(self.size_breaks):
            raise ValueError("size_breaks must be ascending")
        if self.per_capita_l_day_range[0] > self.per_capita_l_day_range[1]:
            raise ValueError("per_capita_l_day_range: low above high")
        return self


class Hydrography90m(Strict):
    """Where the Hydrography90m tiles north of 60°N are downloaded from (river_flow.download)."""

    url: str
    tile_list_url: str
    user_agent: str
    connect_timeout_seconds: PositiveInt
    request_timeout_seconds: PositiveInt


class RiverFlow(Section):
    """River flow from WaterGAP 3 pinned on the HydroSHEDS network (wwtp/data_merge/river_flow.py)."""

    years: list[int]
    to_m3s: PositiveFloat
    halo_deg: NonNegativeFloat
    min_anchor_km2: NonNegativeFloat
    keep_loss_share: Fraction
    max_runoff_mm_year: PositiveFloat
    max_rounds: PositiveInt
    snap_reach_m: PositiveFloat
    snap_cells: NonNegativeInt
    north_from_lat: Annotated[float, Field(ge=-90, le=90)]
    tiles_from_missing_share: Fraction
    north_window_deg: PositiveFloat
    hydrography90m: Hydrography90m
    check_window_deg: PositiveFloat
    check_points: dict[str, Annotated[list[float], Field(min_length=2, max_length=2)]]
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        if "{folder}" not in self.hydrography90m.url or "{file}" not in self.hydrography90m.url:
            raise ValueError("hydrography90m.url must hold {folder} and {file}")
        missing = {"watergap3", "north_dir", "check_csv"} - set(self.paths)
        if missing:
            raise ValueError(f"paths needs {sorted(missing)}")
        return self


class OutfallSize(Strict):
    """One plant size of outfall_area_check: release column, axis label, label of plants without it, class breaks."""

    column: str
    label: str
    none: str
    breaks: list[PositiveFloat] = Field(min_length=1)

    @model_validator(mode="after")
    def _ascending(self):
        if self.breaks != sorted(set(self.breaks)):
            raise ValueError("breaks must be ascending, without repeats")
        return self


class OutfallAreaCheck(Section):
    """The dilution outfall against the real ones by plant size (wwtp/data_merge/outfall_area_check.py)."""

    candidate: str
    sizes: list[OutfallSize] = Field(min_length=1)
    scales: list[Literal["linear", "log"]] = Field(min_length=1)
    size_bins: PositiveInt
    axis_quantile: Annotated[float, Field(gt=0, le=1)]
    figure_dpi: PositiveInt
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        columns = [size.column for size in self.sizes]
        if len(set(columns)) != len(columns):
            raise ValueError("sizes repeat a column")
        missing = {"validation_plants", "output_dir"} - set(self.paths)
        if missing:
            raise ValueError(f"paths needs {sorted(missing)}")
        return self


class UwwtdCall(Strict):
    """One UWWTD data call: its zip (a file of the sources) and the discharge-point and plant tables in it."""

    file: str
    points: str
    plants: str


class DischargeValidation(Section):
    """The discharge locations against real outfalls (wwtp/data_merge/discharge_validation.py)."""

    request_timeout_seconds: PositiveInt
    connect_timeout_seconds: PositiveInt
    request_headers: dict[str, str]
    page_size: PositiveInt
    sources: dict[str, NationalSource] = Field(min_length=1)
    uwwtd_calls: list[UwwtdCall] = Field(min_length=1)
    uwwtd_inactive: list[str]
    uwwtd_encoding: str
    wser_id_column: str
    wser_lat_pattern: str
    wser_lon_pattern: str
    wser_type_pattern: str
    wser_point_types: list[str] = Field(min_length=1)
    wser_encoding: str
    echo_encoding: str
    echo_sic: str
    echo_naics: str
    echo_permit_types: list[str] = Field(min_length=1)
    echo_inactive_status: list[str]
    echo_outfall_type: str
    echo_feature_pattern: str
    us_countries: list[Iso2] = Field(min_length=1)
    us_match_m: PositiveFloat
    hydrowaste_encoding: str
    at_plant_m: NonNegativeFloat
    max_outfall_km: PositiveFloat
    snap_m: PositiveFloat
    nearest_reach_max_m: PositiveFloat
    radii_km: list[NonNegativeFloat] = Field(min_length=1)
    flow_factor: Annotated[float, Field(gt=1)]
    paths: Paths

    @model_validator(mode="after")
    def calls_name_downloaded_files(self):
        files = {name for source in self.sources.values() for name in source.files}
        missing = sorted({call.file for call in self.uwwtd_calls} - files)
        if missing:
            raise ValueError(f"uwwtd_calls: {missing} are not among the sources' files")
        return self


class OsmCanals(Section):
    """OpenStreetMap canals and drains of the planet (wwtp/data_merge/osm_canals.py)."""

    waterway_values: list[str] = Field(min_length=1)
    water_values: list[str]
    keep_planet: bool
    chunk_features: PositiveInt
    block_deg: PositiveFloat
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        missing = {"canals_dir", "canals", "canals_info"} - set(self.paths)
        if missing:
            raise ValueError(f"paths needs {sorted(missing)}")
        return self


class Outfall(Section):
    """The plant's outfall in the release: reported first, destination, canal flag, reported effluent
    (wwtp/data_merge/outfall.py)."""

    land_kinds: list[str]
    reported_destinations: dict[str, str] = Field(min_length=1)
    land_uses: dict[str, str]
    uwwtd_closed_states: list[str]
    hydrowaste_closed_status: list[str]
    hydrowaste_link_km: PositiveFloat
    hydrowaste_reported_quality: PositiveInt
    uwwtd_daily_volume: list[str]
    canal_search_m: PositiveFloat
    canal_on_m: PositiveFloat
    canal_near_m: PositiveFloat
    canal_check_m: list[PositiveFloat] = Field(min_length=1)
    effluent_factor: Annotated[float, Field(gt=1)]
    effluent_min_plants: PositiveInt
    effluent_size_breaks: list[PositiveFloat] = Field(min_length=1)
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        distances = [self.canal_on_m, self.canal_near_m, *self.canal_check_m]
        if max(distances) > self.canal_search_m:
            raise ValueError("canal_on_m, canal_near_m and canal_check_m must not exceed canal_search_m")
        if self.effluent_size_breaks != sorted(self.effluent_size_breaks):
            raise ValueError("effluent_size_breaks must be ascending")
        unknown = sorted(set(self.land_kinds) - set(self.reported_destinations))
        if unknown:
            raise ValueError(f"land_kinds {unknown} are not among reported_destinations")
        missing = {"report", "effluent_check"} - set(self.paths)
        if missing:
            raise ValueError(f"paths needs {sorted(missing)}")
        return self


class RasterAnnotations(Strict):
    max_workers: PositiveInt
    random_seed: int


class CreateRasters(RunParams):
    zoom_level: PositiveInt
    min_pixels: PositiveInt
    population_year: PopulationYear
    threshold_value: NonNegativeInt
    served_all_touched: bool
    check_countries: list[str]
    shards: PositiveInt
    basin_column_name: str
    country_boundary_column: str
    country_output_column: str
    annotations: RasterAnnotations
    figures: Figures
    paths: Paths


class FindUnservedPop(RunParams):
    population_year: PopulationYear
    country_output_column: str
    max_workers: PositiveInt
    is_parallel: bool
    zoom_level: PositiveInt
    threshold_value: NonNegativeInt
    urban_buffer: NonNegativeInt
    wwtp_buffer: NonNegativeInt
    tolerance: NonNegativeInt
    paths: Paths


class FindDiffPop(RunParams):
    population_year: PopulationYear
    max_workers: PositiveInt
    basin_column_name: str
    country_output_column: str
    country_boundary_column: str
    figures: Figures
    paths: Paths


# --------------------------------------------------------------------------- #
# Downstream risk                                                             #
# --------------------------------------------------------------------------- #
class AssignRiversToBasin(RunParams):
    paths: Paths


class FindIntersectionRiver(RunParams):
    x_distance: PositiveInt
    basin_column_name: str
    paths: Paths


class ImpactParams(Strict):
    """Plume model: organic load per person, decay, reach and the radii reported."""

    org_per_pop: PositiveFloat
    c_limit: PositiveFloat
    base_k: PositiveFloat
    theta: PositiveFloat
    step_m: PositiveFloat
    least_discharge_cms: PositiveFloat
    velocity_m_s: PositiveFloat
    water_temp_equator_c: float
    impact_radii: list[PositiveInt] = Field(min_length=1)


class ImpactPolygonsPop(RunParams):
    impact_polygons_pop_params: ImpactParams
    paths: Paths


class FindPopInDangerPop(RunParams):
    population_year: PopulationYear
    zoom_level: PositiveInt
    country_boundary_column: str
    country_output_column: str
    annotations: Workers
    paths: Paths


# --------------------------------------------------------------------------- #
# Industrial areas                                                            #
# --------------------------------------------------------------------------- #
class DownloadAndVectorize(Section):
    level: Level
    version: Version
    max_workers: PositiveInt
    industrial_batch_size: PositiveInt
    basin_column_name: str
    country_boundary_column: str
    country_output_column: str
    industrial_zenodo_url: str
    industrial_download_chunk_size: PositiveInt
    industrial_min_cells: PositiveInt
    industrial_persist_rasters: bool
    industrial_simplify_tolerance: NonNegativeFloat
    overwrite_existing: bool
    sindex_concurrency: bool
    paths: Paths


class FindUnconnectedIndustrialAreas(ServiceAreaParams):
    industrial_min_cells: PositiveInt
    unconnected_sjoin_workers: PositiveInt


# --------------------------------------------------------------------------- #
# Validation against reference data                                           #
# --------------------------------------------------------------------------- #
class VerificationScript(RunParams):
    percent_verification: Fraction
    paths: Paths


class HwComparison(RunParams):
    paths: Paths


class EuComparison(RunParams):
    threshold: NonNegativeInt
    eu_reference_factor: PositiveFloat
    paths: Paths


# --------------------------------------------------------------------------- #
# Figures                                                                     #
# --------------------------------------------------------------------------- #
class VectorTiles(Strict):
    enabled: bool
    min_zoom: NonNegativeInt
    max_zoom: NonNegativeInt
    min_render_zoom: NonNegativeInt
    extent: PositiveInt
    layer_name: str
    simplify_tolerance_deg: NonNegativeFloat
    zip_tiles: bool

    @model_validator(mode="after")
    def _zooms(self):
        if self.min_zoom > self.max_zoom:
            raise ValueError(f"min_zoom {self.min_zoom} is above max_zoom {self.max_zoom}")
        return self


class InteractiveUnconnectedIndustrialMap(RunParams):
    industrial_min_cells: PositiveInt
    initial_zoom: NonNegativeInt
    vector_tiles: VectorTiles
    paths: Paths


class CompositeAreaPopulationPlots(RunParams):
    zonal_sum_default_column: str
    min_country_facility_count: NonNegativeInt
    plot_outlier_quantiles: list[Fraction]
    plot_outlier_iqr_factor: PositiveFloat
    figures: Figures
    paths: Paths


class PiechartInteractive(RunParams):
    min_total_size: NonNegativeInt
    zonal_sum_default_column: str
    industrial_category_numbers: list[int]
    mix_use_categories: list[int]
    figures: Figures
    paths: Paths


class PiechartFigure(PiechartInteractive):
    nodata_country_color: str
    nodata_country_label: str


class SizesInteractiveMap(RunParams):
    figures: Figures
    paths: Paths


class PopAtRiskFigures(RunParams):
    min_display_population: NonNegativeInt
    save_dpi: PositiveInt
    country_id_column: str
    nodata_country_color: str
    nodata_country_label: str
    plot_outlier_quantiles: list[Fraction]
    plot_outlier_iqr_factor: PositiveFloat
    zoom_level: PositiveInt
    max_workers: PositiveInt
    paths: Paths


class Figure1(Section):
    min_plants: PositiveInt
    match_radius_m: PositiveInt
    population_year: PopulationYear
    paths: Paths


class CalibrationFigureColors(Strict):
    """Text inks, reference lines and shading, and the categorical series in their fixed order."""

    ink: str
    secondary: str
    muted: str
    grid_ink: str
    band: str
    surface: str
    series: list[str] = Field(min_length=5)


class CalibrationFigures(Section):
    """Extended Data figures and the numbers of the Methods text from the calibration tables
    (wwtp/figures_scripts/calibration_figures.py; tables from connection_radius.paths.output_dir)."""

    size_measure: SizeMeasure
    example_countries: list[str] = Field(min_length=1, max_length=5)
    label_countries: list[str]
    # plant reference -> panel title (country, dataset)
    catchment_panels: dict[str, Annotated[list[str], Field(min_length=2, max_length=2)]] = Field(
        min_length=1, max_length=4
    )
    label_caps_km: list[PositiveFloat]
    width_mm: PositiveFloat
    heights_mm: dict[Literal["plant_size", "service_radius", "catchments"], PositiveFloat]
    font_family: list[str] = Field(min_length=1)
    font_size_pt: PositiveFloat
    dpi: PositiveInt
    sequential_cmap: str
    colors: CalibrationFigureColors
    paths: Paths


# --------------------------------------------------------------------------- #
# Sensitivity sweeps                                                          #
# --------------------------------------------------------------------------- #
class Sweep(Section):
    sweep_levels: list[Annotated[int, Field(ge=1, le=12)]] = Field(min_length=1)
    sweep_weight_funcs: list[WeightFunc] = Field(min_length=1)
    sweep_weight_methods: list[WeightMethod] = Field(min_length=1)
    sweep_rigid_buffers: list[NonNegativeInt] = Field(min_length=1)
    sweep_size_measures: list[SizeMeasure] = Field(min_length=1)


SweepPlantReference = Literal["gb", "nl", "us", "hw", "uwwtd"]
SweepNationalReference = Literal["jmp", "jmp_sewer", "eurostat", "oecd"]
Year = Annotated[int, Field(ge=2000, le=2100)]


class SweepValidation(Section):
    country_output_column: str
    basin_column_name: str
    max_workers: PositiveInt
    threshold: NonNegativeInt
    eu_reference_factor: PositiveFloat
    percent_verification: Fraction
    reference_years: dict[SweepPlantReference, Year]
    gb_match_distance_m: PositiveFloat
    us_match_distance_m: PositiveFloat
    national_year: Year
    national_max_year_gap: NonNegativeInt
    national_min_plants: PositiveInt
    national_series: dict[SweepNationalReference, str]
    eurostat_geo_aliases: dict[str, str]
    decision_weights: dict[SweepPlantReference | SweepNationalReference, PositiveFloat] = Field(min_length=1)
    bootstrap_samples: PositiveInt
    bootstrap_seed: NonNegativeInt
    confidence: Annotated[float, Field(gt=0.5, lt=1)]
    paths: Paths

    @model_validator(mode="after")
    def every_reference_is_configured(self):
        missing = set(SweepPlantReference.__args__) - set(self.reference_years)
        missing |= set(SweepNationalReference.__args__) - set(self.national_series)
        if missing:
            raise ValueError(f"reference_years / national_series lack {sorted(missing)}")
        return self


class NationalFile(Strict):
    """A file to download; ``manual``: the page the files are saved from by hand (any name, into the folder)."""

    kind: Literal["http", "ogcapi", "arcgis", "manual"]
    url: str = Field(pattern=r"^https?://")


class NationalSource(Strict):
    required: bool
    peek: bool
    files: dict[str, NationalFile] = Field(min_length=1)


class NationalRegister(Strict):
    source: str
    file: str
    iso2: str = Field(pattern=r"^[A-Z]{2}$")
    year: Year
    encoding: str  # text encoding of a CSV register (Canada's is cp1252); not used for other files


class CoordinateNames(Strict):
    lon: list[str] = Field(min_length=1)
    lat: list[str] = Field(min_length=1)


Iso2 = Annotated[str, Field(pattern=r"^[A-Z]{2}$")]


class NationalPlants(Section):
    """National plant lists for the countries our list lacks (wwtp/data_merge/national_plants.py)."""

    countries: list[Iso2] = Field(min_length=1)
    registers: dict[Literal["AU", "CA"], str]
    hydrowaste_countries: list[Iso2]
    osm_bbox: dict[Iso2, Annotated[list[float], Field(min_length=4, max_length=4)]]
    osm_group_distance_m: PositiveFloat
    osm_skip_names: str
    metric_crs: dict[Iso2, PositiveInt]
    not_operational: list[str]
    left_out_subtypes: list[str]
    match_distance_m: PositiveFloat
    name_match_distance_m: PositiveFloat
    approximate_match_distance_m: PositiveFloat
    approximate_match_countries: list[Iso2]
    complete_register_countries: list[Iso2]
    complete_register_distance_m: PositiveFloat
    name_stopwords: list[str]
    register_years: dict[str, Year]
    paths: Paths

    @model_validator(mode="after")
    def _every_country_has_a_crs(self):
        if missing := sorted(set(self.countries) - set(self.metric_crs)):
            raise ValueError(f"metric_crs lacks {missing}")
        return self


class WorkList(Section):
    """Plants that need a new image, and the new plants (wwtp/data_merge/work_list.py)."""

    same_site_distance_m: PositiveFloat
    reference_offset_m: PositiveFloat
    code_countries: dict[str, Iso2]
    territories: dict[Iso2, Annotated[list[float], Field(min_length=4, max_length=4)]]
    size_groups: dict[Literal["lagoon", "nothing", "new"], str]
    paths: Paths

    @model_validator(mode="after")
    def _every_size_group(self):
        if missing := sorted({"lagoon", "nothing", "new"} - set(self.size_groups)):
            raise ValueError(f"size_groups lacks {missing}")
        return self


class PlantsV3(Section):
    """Plant list v3: v2 with the work list and the new images' results (wwtp/data_merge/plants_v3.py)."""

    same_site_distance_m: PositiveFloat
    code_countries: dict[str, Iso2]
    territories: dict[Iso2, Annotated[list[float], Field(min_length=4, max_length=4)]]
    wrong_code_shift_m: PositiveFloat
    max_image_offset_m: PositiveFloat
    detection_columns: list[str] = Field(min_length=1)
    category_columns: list[str] = Field(min_length=3, max_length=3)
    with_image_text: bool
    image_names: Literal["ref_idx", "ref_row"]
    location_priority: list[Literal["corrected_eu_file", "national_plants", "v2"]] = Field(min_length=3, max_length=3)
    location_fix_match_m: PositiveFloat
    paths: Paths


class NationalData(Section):
    version: Version
    request_timeout_seconds: PositiveInt
    request_headers: dict[str, str]
    page_size: PositiveInt
    peek_rows: PositiveInt
    match_distance_m: PositiveFloat
    coordinate_names: CoordinateNames
    sources: dict[str, NationalSource] = Field(min_length=1)
    registers: dict[str, NationalRegister]
    paths: Paths

    @model_validator(mode="after")
    def registers_name_downloaded_files(self):
        for name, register in self.registers.items():
            if register.source not in self.sources or register.file not in self.sources[register.source].files:
                raise ValueError(f"register {name}: {register.source}/{register.file} is not among the sources")
        return self


class RadiusGrid(Strict):
    """Geometric grid of radius_at_10k_people_km values (km)."""

    start: PositiveFloat
    stop: PositiveFloat
    count: Annotated[int, Field(ge=2)]

    @model_validator(mode="after")
    def _ordered(self):
        if self.stop <= self.start:
            raise ValueError(f"radius_grid stop {self.stop} must be larger than start {self.start}")
        return self


ReferenceSource = Literal["jmp", "eurostat", "oecd"]


CheckReference = Literal["sdg631", "eurostat", "oecd"]


class Sdg631Columns(Strict):
    """Columns of the SDG 6.3.1 summary workbook (sheet per country) and the year its values stand for."""

    sheet: str
    iso3: str
    total_volume: str
    sewer_volume: str
    sewer_delivered_percent: str
    year: Year


class PolygonReference(Strict):
    """Real catchments as polygons: every polygon layer of the files in a national_data source folder."""

    iso2: str = Field(pattern=r"^[A-Z]{2}$")
    source: str


class LocalityColumns(Strict):
    state: str
    municipality: str
    locality: str
    lon: str
    lat: str
    people: str
    dwellings: str
    drainage: str


class DistrictReference(Strict):
    """Census localities with coordinates in a zipped CSV (Mexico's ITER): drainage share by municipality."""

    iso2: str = Field(pattern=r"^[A-Z]{2}$")
    source: str
    file: str
    member: str
    columns: LocalityColumns
    aggregate_localities: list[str]
    total_municipality: str


class SizeScaleLimits(Strict):
    """Limits of the national size scale (connected people / sum of plant sizes); 1 and 1 = no scale."""

    min: Annotated[float, Field(gt=0, le=1)]
    max: Annotated[float, Field(ge=1)]


class ConnectionRadius(Section):
    version: Version
    year: Annotated[int, Field(ge=2000, le=2100)]
    aggregate_cells: PositiveInt
    candidate_plants: PositiveInt
    size_measures: list[SizeMeasure] = Field(min_length=1)
    radius_exponents: list[PositiveFloat] = Field(min_length=1)
    radius_grid: RadiusGrid
    max_workers: PositiveInt
    max_buffer: PositiveInt
    footprint_to_people: FootprintToPeople
    reported_size_columns: list[str]
    reported_size_skip: dict[str, dict[str, list[int]]]
    country_output_column: str
    country_boundary_column: str
    reference_urls: dict[str, str] = Field(min_length=1)
    request_timeout_seconds: PositiveInt
    reference_files: dict[ReferenceSource, str]
    reference_series: dict[ReferenceSource, str]
    eurostat_geo_aliases: dict[str, str]
    reference_max_year_gap: int = Field(ge=0)
    fit_reference: ReferenceSource
    fit_predictors: list[Literal["reference", "reported_coverage"]] = Field(min_length=1)
    # calibrate: radius rules to fit; 'connection_spread' adds spread_slope * log(settled area)
    radius_models: list[Literal["connection", "connection_spread"]] = Field(min_length=1)
    fit_folds: Annotated[int, Field(ge=2)]
    fit_seed: int
    calibration_caps_km: list[PositiveFloat] = Field(min_length=1)
    calibration_size_scale_limits: list[SizeScaleLimits] = Field(min_length=1)
    size_country_min_plants: PositiveInt
    check_references: list[CheckReference]
    sdg631: Sdg631Columns
    plant_reference_kinds: list[Literal["us_sewersheds", "gb_catchments", "nl_cbs"]]
    plant_reference_polygons: dict[str, PolygonReference]
    polygon_match_distance_m: PositiveFloat
    district_references: dict[str, DistrictReference]
    choice_national: list[Literal["jmp", "sdg631", "eurostat", "oecd"]] = Field(min_length=1)
    plant_bootstrap_samples: PositiveInt
    plant_bootstrap_seed: int
    plant_confidence: Annotated[float, Field(gt=0.5, lt=1)]
    paths: Paths


class JmpSeries(Strict):
    """Columns of JMP's sheet 'san' (percent): safely managed via sewer, total, urban, rural; urban share of people."""

    total: str
    urban: str
    rural: str
    urban_share: str


UrbanRuralMethod = Literal[
    "total", "urban", "joint", "two_reach", "fringe", "total_trim", "joint_trim", "country", "country_trim"
]


class UrbanRural(Section):
    version: Version
    year: Annotated[int, Field(ge=2000, le=2100)]
    aggregate_cells: PositiveInt
    candidate_plants: PositiveInt
    size_measures: list[SizeMeasure] = Field(min_length=1)
    radius_exponent: PositiveFloat
    max_buffer: PositiveInt
    max_workers: PositiveInt
    footprint_to_people: FootprintToPeople
    reported_size_columns: list[str]
    reported_size_skip: dict[str, dict[str, list[int]]]
    country_output_column: str
    country_boundary_column: str
    request_timeout_seconds: PositiveInt
    smod_url: str
    smod_classes: list[int] = Field(min_length=1)
    smod_strip_rows: PositiveInt
    rank_bins: Annotated[int, Field(ge=2)]
    threshold_edges_km: RadiusGrid
    fringe_edges_km: list[PositiveFloat] = Field(min_length=2)
    plant_reference_kinds: list[Literal["us_sewersheds", "gb_catchments", "nl_cbs"]]
    plant_reference_polygons: dict[str, PolygonReference]
    polygon_match_distance_m: PositiveFloat
    district_references: dict[str, DistrictReference]
    fit_size_measure: SizeMeasure
    released_size_measure: SizeMeasure
    fit_rankings: list[Literal["density", "smod"]] = Field(min_length=1)
    fit_methods: list[UrbanRuralMethod] = Field(min_length=1)
    country_method: UrbanRuralMethod
    country_ranking: Literal["density", "smod"]
    pipeline_ratio: dict[str, PositiveFloat] = Field(default_factory=dict)  # by iso2; empty: JMP's own targets
    mask_size_measure: SizeMeasure
    layer_share_measures: list[SizeMeasure] = Field(default_factory=list)
    fit_grid_km: RadiusGrid
    fringe_grid_km: RadiusGrid
    fringe_cap_km: PositiveFloat
    size_scale_limits: SizeScaleLimits
    cap_km: PositiveFloat
    jmp_series: JmpSeries
    reference_max_year_gap: int = Field(ge=0)
    check_references: list[CheckReference]
    urban_locality_min_people: PositiveFloat
    plant_bootstrap_samples: PositiveInt
    plant_bootstrap_seed: int
    paths: Paths

    @model_validator(mode="after")
    def _consistent(self):
        if self.fit_size_measure not in self.size_measures:
            raise ValueError(f"fit_size_measure {self.fit_size_measure!r} is not one of size_measures")
        if "total" not in self.fit_methods:
            raise ValueError("fit_methods must include 'total' (the released calibration, the baseline)")
        if self.country_method not in self.fit_methods:
            raise ValueError(f"country_method {self.country_method!r} is not one of fit_methods")
        if self.country_ranking not in self.fit_rankings:
            raise ValueError(f"country_ranking {self.country_ranking!r} is not one of fit_rankings")
        if any(b <= a for a, b in zip(self.fringe_edges_km, self.fringe_edges_km[1:])):
            raise ValueError("fringe_edges_km must increase")
        if self.fringe_grid_km.stop > self.fringe_edges_km[-1]:
            raise ValueError("fringe_grid_km.stop must not lie beyond the last of fringe_edges_km")
        return self


# --------------------------------------------------------------------------- #
# Snakemake                                                                   #
# --------------------------------------------------------------------------- #
class JobResources(Strict):
    threads: PositiveInt
    mem_mb: PositiveInt
    runtime: PositiveInt  # minutes


# Stages that prepare inputs once (workflow.ONE_TIME_STAGES): rule names, or 'annotations' for the four
# annotation rules.
OneTimeStage = Literal[
    "combine_locations",
    "osm_planet",
    "annotations",
    "annotation_context",
    "annotation_overlay",
    "annotation_grids",
    "wastewater_join",
    "download_bing_annotate",
    "merge_annotations",
    "download_pop",
    "national_plants",
    "work_list",
    "plants_v3",
    "discharge_release",
    "outfall_release",
]


class RegisterReference(Strict):
    """A plant number from national statistics in the population layer: column, required values, year,
    unit (people, or population equivalents converted with ``PeConversion``)."""

    column: str
    only: dict[str, list[int | float | str]]
    year: Annotated[int, Field(ge=2000, le=2100)]
    unit: Literal["people", "pe"]


class PeConversion(Strict):
    """Population equivalents to residents: national references giving residents connected to
    treatment (first with a number), and the fewest p.e. a resident alone makes."""

    national_references: list[Literal["jmp", "jmp_sewer", "eurostat", "oecd"]] = Field(min_length=1)
    min_pe_per_resident: PositiveFloat


class ValidationFigureHeights(Strict):
    plants_map: PositiveFloat
    plants_countries_row: PositiveFloat  # per country row
    plants_countries_panel: PositiveFloat  # per panel (axis, legend)
    national_map_world: PositiveFloat
    national_map_europe: PositiveFloat
    regions_countries: PositiveFloat


class ValidationFigures(Section):
    """Maps, plots and tables of the recommended sweep candidate's validation
    (wwtp/figures_scripts/validation_figures.py; inputs from sweep_validation.paths.output_dir)."""

    plant_maps: dict[str, list[str]] = Field(min_length=1, max_length=2)
    plant_map_titles: dict[str, str]
    plant_map_short: dict[str, str]
    register_references: dict[str, RegisterReference]
    pe_conversion: PeConversion
    reference_labels: dict[str, str]
    error_axis_max: Annotated[float, Field(gt=1)]
    max_map_labels: NonNegativeInt
    national_references: dict[Literal["jmp", "jmp_sewer", "eurostat", "oecd"], Literal["world", "europe"]] = Field(
        min_length=1
    )
    min_units: PositiveInt
    error_bins: list[Annotated[float, Field(gt=1)]] = Field(min_length=1)
    error_colors: list[str]
    difference_bins_pp: list[float] = Field(min_length=2)
    diverging_colors: list[str]
    share_colors: list[str] = Field(min_length=2)
    nodata_color: str
    map_crs: str
    south_limit_deg: Annotated[float, Field(ge=-90, le=0)]
    europe_extent: Annotated[list[float], Field(min_length=4, max_length=4)]
    europe_panel_ratio: Annotated[list[PositiveFloat], Field(min_length=2, max_length=2)]
    width_mm: PositiveFloat
    font_family: list[str] = Field(min_length=1)
    font_size_pt: PositiveFloat
    dpi: PositiveInt
    colors: CalibrationFigureColors
    heights_mm: ValidationFigureHeights
    paths: Paths

    @model_validator(mode="after")
    def _colour_counts(self):
        if len(self.error_colors) != len(self.error_bins) + 1:
            raise ValueError("error_colors needs one colour more than error_bins")
        if len(self.diverging_colors) != len(self.difference_bins_pp) + 1:
            raise ValueError("diverging_colors needs one colour more than difference_bins_pp")
        known = {"gb", "nl", "us", "hw", "uwwtd", *self.register_references}
        for family, refs in self.plant_maps.items():
            if family not in self.plant_map_titles or family not in self.plant_map_short:
                raise ValueError(f"plant_map_titles and plant_map_short need {family!r}")
            if unknown := sorted(set(refs) - known):
                raise ValueError(f"plant_maps.{family}: unknown references {unknown}")
        if missing := sorted((known | set(self.national_references)) - set(self.reference_labels)):
            raise ValueError(f"reference_labels lacks {missing}")
        return self


class SizeMeasureLayers(Strict):
    """The configured variant with other size measures: their population layers of these approaches."""

    size_measures: list[SizeMeasure]
    approaches: list[Literal["0", "1", "2"]] = Field(min_length=1)


class Workflow(Section):
    bing_annotate_shards: PositiveInt
    run_once: list[OneTimeStage]
    size_measure_layers: SizeMeasureLayers
    resources: dict[str, JobResources]
    paths: Paths


SECTIONS: dict[str, type[Section]] = {
    "correct_locations_w_OSM": CorrectLocationsWOSM,
    "run_manifest": RunManifest,
    "merge_seg_results": MergeSegResults,
    "final_data_merge": FinalDataMerge,
    "combine_watersheds": CombineWatersheds,
    "NEW_01_GENERATEGRIDS": Generategrids,
    "NEW_02_EXTRACTOSMDATAFULL_GEOJSON": ExtractOsm,
    "overpass_benchmark": OverpassBenchmark,
    "osm_planet": OsmPlanet,
    "download_bing_annotate": DownloadBingAnnotate,
    "merge_annotations": MergeAnnotations,
    "annotations_inspection": AnnotationsInspection,
    "copy_falsy_images": CopyFalsyImages,
    "sample_annotations_by_class": SampleAnnotationsByClass,
    "NEW_03_WASTEWATERJOIN_GEOJSON": WastewaterJoin,
    "NEW_04_EXPORTGEOTIFF": ExportGeotiff,
    "download_pop": DownloadPop,
    "create_voronoi": CreateVoronoi,
    "add_pop": AddPop,
    "release_export": ReleaseExport,
    "discharge": Discharge,
    "discharge_dilution": DischargeDilution,
    "river_flow": RiverFlow,
    "outfall_area_check": OutfallAreaCheck,
    "discharge_validation": DischargeValidation,
    "osm_canals": OsmCanals,
    "outfall": Outfall,
    "create_rasters": CreateRasters,
    "find_unserved_pop": FindUnservedPop,
    "find_diff_pop": FindDiffPop,
    "assign_rivers_to_basin": AssignRiversToBasin,
    "find_intersection_river": FindIntersectionRiver,
    "impact_polygons_pop": ImpactPolygonsPop,
    "find_pop_in_danger_pop": FindPopInDangerPop,
    "download_and_vectorize": DownloadAndVectorize,
    "find_unconnected_industrial_areas": FindUnconnectedIndustrialAreas,
    "verification_script": VerificationScript,
    "hw_comparison": HwComparison,
    "eu_comparison": EuComparison,
    "interactive_unconnected_industrial_map": InteractiveUnconnectedIndustrialMap,
    "composite_area_population_plots": CompositeAreaPopulationPlots,
    "piechart_figure": PiechartFigure,
    "piechart_interactive": PiechartInteractive,
    "sizes_interactive_map": SizesInteractiveMap,
    "pop_at_risk_figures": PopAtRiskFigures,
    "sweep": Sweep,
    "sweep_validation": SweepValidation,
    "national_data": NationalData,
    "national_plants": NationalPlants,
    "work_list": WorkList,
    "plants_v3": PlantsV3,
    "connection_radius": ConnectionRadius,
    "urban_rural": UrbanRural,
    "figure1": Figure1,
    "calibration_figures": CalibrationFigures,
    "validation_figures": ValidationFigures,
    "workflow": Workflow,
}


class SettingsError(ValueError):
    """A config section that does not fit its model; the message lists every problem as section.key: reason."""


def parse(section, values):
    """The validated model of ``values`` (a resolved section of config.yaml)."""
    if section not in SECTIONS:
        raise SettingsError(f"config section {section!r} has no settings model in wwtp/settings.py")
    try:
        return SECTIONS[section].model_validate(values)
    except ValidationError as err:
        problems = "\n".join(
            f"  {'.'.join(str(p) for p in (section, *e['loc']))}: {e['msg']}"
            + ("" if e["type"] == "missing" or isinstance(e["input"], dict) else f" (got {e['input']!r})")
            for e in err.errors()
        )
        raise SettingsError(f"config section {section!r} is not valid:\n{problems}") from None


def validate(section, values):
    """``values`` checked against the section's model, returned as a dict in the same key order."""
    dumped = parse(section, values).model_dump()
    return {key: dumped[key] for key in values}
