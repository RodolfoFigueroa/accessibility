"""Public polygon and AGEB accessibility metrics for Mexico."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import product
from numbers import Real
from typing import TYPE_CHECKING, Literal, cast

import geopandas as gpd
import numpy as np
import pandas as pd

from accessibility import mexico_accessibility as engine
from accessibility import transit, transit_index
from accessibility.execution import BatchExecutionConfig, execute_ageb_batches
from accessibility.sources import (
    DENUE_TABLES,
    MexicoDataSources,
    empty_parks,
    validate_cvegeos,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

DenueYear = Literal[2020, 2021, 2022, 2023, 2024, 2025]
DenueMonth = Literal[5, 11]
JobSector = Literal[
    "all",
    "manufacture",
    "construction",
    "logistics",
    "commerce",
    "business_services",
    "care_education_health",
    "local_services",
]
ServiceType = Literal[
    "groceries",
    "pharmacies",
    "childcare",
    "primary_schools",
    "secondary_schools",
    "primary_healthcare",
    "hospitals",
    "public_parks",
]
PolygonWeighting = Literal["area", "population"]

JOB_HALF_LIFE_MINUTES = 15.0
JOB_MAX_TRAVEL_TIME_MINUTES = 45.0
DEFAULT_POLYGON_WEIGHTING: PolygonWeighting = "area"
FETCH_METERS_PER_MINUTE = 1_000.0
SNAPPING_MARGIN_METERS = engine.DEFAULT_MAPPING_DISTANCE_METERS

_JOB_DEFINITIONS = {item.name: item for item in engine.JOB_SECTORS}
_SERVICE_DEFINITIONS = {item.name: item for item in engine.SERVICE_DEFINITIONS}


@dataclass(frozen=True, slots=True)
class _Scenario:
    category: str
    half_life_minutes: float
    max_travel_time_minutes: float
    weighting: PolygonWeighting
    column: str


@dataclass(frozen=True, slots=True)
class _JobRequest:
    year: DenueYear
    month: DenueMonth
    job_sector: list[JobSector]
    half_life_minutes: list[float] | None
    max_travel_time_minutes: list[float] | None
    polygon_weighting: list[PolygonWeighting] | None


@dataclass(frozen=True, slots=True)
class _ServiceRequest:
    year: DenueYear
    month: DenueMonth
    service_type: list[ServiceType]
    half_life_minutes: list[float] | None
    max_travel_time_minutes: list[float] | None
    polygon_weighting: list[PolygonWeighting] | None


@dataclass(frozen=True, slots=True)
class AccessibilityRequest:
    """Accessibility scenarios for one AGEB batch run."""

    year: DenueYear | None = None
    month: DenueMonth | None = None
    job_sector: list[JobSector] = field(default_factory=list)
    service_type: list[ServiceType] = field(default_factory=list)
    job_half_life_minutes: list[float] | None = None
    job_max_travel_time_minutes: list[float] | None = None
    service_half_life_minutes: list[float] | None = None
    service_max_travel_time_minutes: list[float] | None = None
    polygon_weighting: list[PolygonWeighting] | None = None
    include_public_transport: bool = False


def calculate_accessibility_for_agebs(
    cvegeos: list[str],
    request: AccessibilityRequest,
    *,
    execution: BatchExecutionConfig | None = None,
) -> pd.DataFrame:
    """Calculate jobs and services with bounded, resumable AGEB batches."""
    requested = validate_cvegeos(cvegeos)
    return execute_ageb_batches(
        requested,
        request,
        execution=execution,
    )


def calculate_public_transport_accessibility(
    polygons: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Percentage of residents within a ten-minute walk of mapped transit."""
    projected, context = _validate_polygons(polygons)
    if projected.empty:
        return pd.DataFrame(
            index=polygons.index, columns=[transit_index.COLUMN], dtype=float
        )
    source = MexicoDataSources.from_environment()
    try:
        return transit.calculate(
            projected, context, source, transit_index.prepare_index()
        )
    finally:
        source.close()


def calculate_public_transport_accessibility_for_agebs(
    cvegeos: list[str],
    *,
    execution: BatchExecutionConfig | None = None,
) -> pd.DataFrame:
    return calculate_accessibility_for_agebs(
        cvegeos,
        AccessibilityRequest(include_public_transport=True),
        execution=execution,
    )


def calculate_accessibility_for_ageb_batch(
    cvegeos: list[str],
    request: AccessibilityRequest,
    *,
    osm_index: Path | None = None,
    transit_path: Path | None = None,
    network_cache_dir: Path | None,
    refresh_network_cache: bool,
    routing_batch_size: int,
) -> pd.DataFrame:
    """Calculate requested metrics for one spatially compact AGEB core."""
    requested = validate_cvegeos(cvegeos)
    if (
        not request.job_sector
        and not request.service_type
        and not request.include_public_transport
    ):
        message = "At least one accessibility metric is required"
        raise ValueError(message)
    source = MexicoDataSources.from_environment(
        osm_index=osm_index,
        network_cache_dir=network_cache_dir,
        refresh_network_cache=refresh_network_cache,
    )
    try:
        polygons = source.load_agebs(requested)
        frames = []
        if request.job_sector or request.service_type:
            frames.append(_drive_batch(polygons, request, source, routing_batch_size))
        if request.include_public_transport:
            projected, context = _validate_polygons(polygons)
            index = transit_path or transit_index.prepare_index()
            frames.append(transit.calculate(projected, context, source, index))
        return pd.concat(frames, axis="columns")
    finally:
        source.close()


def _drive_batch(
    polygons: gpd.GeoDataFrame,
    request: AccessibilityRequest,
    source: MexicoDataSources,
    routing_batch_size: int,
) -> pd.DataFrame:
    year, month = request.year, request.month
    if year is None or month is None:
        message = "Job and service metrics require a DENUE snapshot"
        raise ValueError(message)
    _validate_snapshot(year, month)
    sectors = (
        _validate_categories(request.job_sector, _JOB_DEFINITIONS, "job_sector")
        if request.job_sector
        else []
    )
    services = (
        _validate_categories(request.service_type, _SERVICE_DEFINITIONS, "service_type")
        if request.service_type
        else []
    )
    job_cutoffs = (
        _validate_numbers(
            request.job_max_travel_time_minutes,
            [JOB_MAX_TRAVEL_TIME_MINUTES],
            "job_max_travel_time_minutes",
        )
        if sectors
        else []
    )
    explicit_service_cutoffs = (
        _validate_optional_numbers(
            request.service_max_travel_time_minutes,
            "service_max_travel_time_minutes",
        )
        if services
        else None
    )
    service_cutoffs = explicit_service_cutoffs or [
        _SERVICE_DEFINITIONS[item].decay.cutoff_seconds / engine.SECONDS_PER_MINUTE
        for item in services
    ]
    _, query_geometry = _validate_polygons(polygons)
    context_minutes = [*job_cutoffs, *(2 * item for item in service_cutoffs)]
    network_minutes = max(context_minutes)
    network_context = query_geometry.buffer(
        network_minutes * FETCH_METERS_PER_MINUTE + SNAPPING_MARGIN_METERS
    )
    network = source.load_drive_network(network_context)
    jobs = (
        _calculate_job_accessibility(
            polygons,
            _JobRequest(
                year,
                month,
                cast("list[JobSector]", sectors),
                request.job_half_life_minutes,
                request.job_max_travel_time_minutes,
                request.polygon_weighting,
            ),
            source,
            network,
            routing_batch_size=routing_batch_size,
        )
        if sectors
        else pd.DataFrame(index=polygons.index)
    )
    services_result = (
        _calculate_service_accessibility(
            polygons,
            _ServiceRequest(
                year,
                month,
                cast("list[ServiceType]", services),
                request.service_half_life_minutes,
                request.service_max_travel_time_minutes,
                request.polygon_weighting,
            ),
            source,
            network,
            routing_batch_size=routing_batch_size,
        )
        if services
        else pd.DataFrame(index=polygons.index)
    )
    return pd.concat([jobs, services_result], axis="columns")


def calculate_job_accessibility(
    polygons: gpd.GeoDataFrame,
    *,
    year: DenueYear,
    month: DenueMonth,
    job_sector: list[JobSector],
    half_life_minutes: list[float] | None = None,
    max_travel_time_minutes: list[float] | None = None,
    polygon_weighting: list[PolygonWeighting] | None = None,
) -> pd.DataFrame:
    """Calculate batched worker-weighted job accessibility for polygons."""
    return _calculate_job_accessibility(
        polygons,
        _JobRequest(
            year,
            month,
            job_sector,
            half_life_minutes,
            max_travel_time_minutes,
            polygon_weighting,
        ),
    )


def calculate_job_accessibility_for_agebs(
    cvegeos: list[str],
    *,
    year: DenueYear,
    month: DenueMonth,
    job_sector: list[JobSector],
    half_life_minutes: list[float] | None = None,
    max_travel_time_minutes: list[float] | None = None,
    polygon_weighting: list[PolygonWeighting] | None = None,
) -> pd.DataFrame:
    """Calculate job accessibility for AGEBs identified by CVEGEO."""
    return calculate_accessibility_for_agebs(
        cvegeos,
        AccessibilityRequest(
            year=year,
            month=month,
            job_sector=job_sector,
            service_type=[],
            job_half_life_minutes=half_life_minutes,
            job_max_travel_time_minutes=max_travel_time_minutes,
            polygon_weighting=polygon_weighting,
        ),
    )


def _calculate_job_accessibility(
    polygons: gpd.GeoDataFrame,
    request: _JobRequest,
    source: MexicoDataSources | None = None,
    network: engine.RoutingNetwork | None = None,
    *,
    routing_batch_size: int = engine.DEFAULT_ROUTING_BATCH_SIZE,
) -> pd.DataFrame:
    year = request.year
    month = request.month
    _validate_snapshot(year, month)
    sectors = _validate_categories(
        request.job_sector,
        _JOB_DEFINITIONS,
        "job_sector",
    )
    half_lives = _validate_numbers(
        request.half_life_minutes,
        [JOB_HALF_LIFE_MINUTES],
        "half_life_minutes",
    )
    cutoffs = _validate_numbers(
        request.max_travel_time_minutes,
        [JOB_MAX_TRAVEL_TIME_MINUTES],
        "max_travel_time_minutes",
    )
    weightings = _validate_weightings(request.polygon_weighting)
    scenarios = [
        _job_scenario((year, month), sector, (half_life, cutoff), weighting)
        for sector, half_life, cutoff, weighting in product(
            sectors,
            half_lives,
            cutoffs,
            weightings,
        )
    ]
    _validate_decay_pairs(scenarios)
    projected, query_geometry = _validate_polygons(polygons)
    output = pd.DataFrame(index=polygons.index.copy())
    if projected.empty:
        return output.reindex(columns=[item.column for item in scenarios]).astype(float)

    maximum_cutoff = max(item.max_travel_time_minutes for item in scenarios)
    destination_context = query_geometry.buffer(
        maximum_cutoff * FETCH_METERS_PER_MINUTE + SNAPPING_MARGIN_METERS
    )
    owns_source = source is None
    if source is None:
        source = MexicoDataSources.from_environment()
    try:
        if network is None:
            network = source.load_drive_network(destination_context)
        definitions = tuple(_JOB_DEFINITIONS[name] for name in sectors)
        patterns = tuple(item.scian_pattern for item in definitions)
        raw_denue = source.load_denue(
            destination_context,
            year,
            month,
            patterns,
        )
        raw_mesh = source.load_mesh(query_geometry)
        census = (
            source.load_census(query_geometry, ("pobtot",))
            if "population" in weightings
            else None
        )
        denue = _prepare_denue(raw_denue, network)
        mesh = engine.prepare_mesh(raw_mesh, network)
        if census is not None:
            mesh = engine.disaggregate_census_to_mesh(
                mesh,
                census,
                population_columns=("pobtot",),
            )
        surfaces = _job_surfaces(
            denue,
            mesh,
            network,
            scenarios,
            routing_batch_size=routing_batch_size,
        )
    finally:
        if owns_source:
            source.close()
    return _assemble_output(polygons, projected, surfaces, scenarios)


def calculate_service_accessibility(
    polygons: gpd.GeoDataFrame,
    *,
    year: DenueYear,
    month: DenueMonth,
    service_type: list[ServiceType],
    half_life_minutes: list[float] | None = None,
    max_travel_time_minutes: list[float] | None = None,
    polygon_weighting: list[PolygonWeighting] | None = None,
) -> pd.DataFrame:
    """Calculate batched demand-adjusted service accessibility for polygons."""
    return _calculate_service_accessibility(
        polygons,
        _ServiceRequest(
            year,
            month,
            service_type,
            half_life_minutes,
            max_travel_time_minutes,
            polygon_weighting,
        ),
    )


def calculate_service_accessibility_for_agebs(
    cvegeos: list[str],
    *,
    year: DenueYear,
    month: DenueMonth,
    service_type: list[ServiceType],
    half_life_minutes: list[float] | None = None,
    max_travel_time_minutes: list[float] | None = None,
    polygon_weighting: list[PolygonWeighting] | None = None,
) -> pd.DataFrame:
    """Calculate service accessibility for AGEBs identified by CVEGEO."""
    return calculate_accessibility_for_agebs(
        cvegeos,
        AccessibilityRequest(
            year=year,
            month=month,
            job_sector=[],
            service_type=service_type,
            service_half_life_minutes=half_life_minutes,
            service_max_travel_time_minutes=max_travel_time_minutes,
            polygon_weighting=polygon_weighting,
        ),
    )


def _calculate_service_accessibility(
    polygons: gpd.GeoDataFrame,
    request: _ServiceRequest,
    source: MexicoDataSources | None = None,
    network: engine.RoutingNetwork | None = None,
    *,
    routing_batch_size: int = engine.DEFAULT_ROUTING_BATCH_SIZE,
) -> pd.DataFrame:
    year = request.year
    month = request.month
    _validate_snapshot(year, month)
    services = _validate_categories(
        request.service_type,
        _SERVICE_DEFINITIONS,
        "service_type",
    )
    explicit_half_lives = _validate_optional_numbers(
        request.half_life_minutes,
        "half_life_minutes",
    )
    explicit_cutoffs = _validate_optional_numbers(
        request.max_travel_time_minutes,
        "max_travel_time_minutes",
    )
    weightings = _validate_weightings(request.polygon_weighting)
    scenarios: list[_Scenario] = []
    for service in services:
        definition = _SERVICE_DEFINITIONS[service]
        half_lives = explicit_half_lives or [
            definition.decay.half_life_seconds / engine.SECONDS_PER_MINUTE
        ]
        cutoffs = explicit_cutoffs or [
            definition.decay.cutoff_seconds / engine.SECONDS_PER_MINUTE
        ]
        scenarios.extend(
            _service_scenario(
                (year, month),
                service,
                (half_life, cutoff),
                weighting,
            )
            for half_life, cutoff, weighting in product(
                half_lives,
                cutoffs,
                weightings,
            )
        )
    _validate_decay_pairs(scenarios)
    projected, query_geometry = _validate_polygons(polygons)
    output = pd.DataFrame(index=polygons.index.copy())
    if projected.empty:
        return output.reindex(columns=[item.column for item in scenarios]).astype(float)

    maximum_cutoff = max(item.max_travel_time_minutes for item in scenarios)
    destination_context = query_geometry.buffer(
        maximum_cutoff * FETCH_METERS_PER_MINUTE + SNAPPING_MARGIN_METERS
    )
    competition_context = query_geometry.buffer(
        2 * maximum_cutoff * FETCH_METERS_PER_MINUTE + SNAPPING_MARGIN_METERS
    )
    owns_source = source is None
    if source is None:
        source = MexicoDataSources.from_environment()
    try:
        if network is None:
            network = source.load_drive_network(competition_context)
        definitions = tuple(_SERVICE_DEFINITIONS[name] for name in services)
        patterns = tuple(
            item.scian_pattern for item in definitions if item.scian_pattern is not None
        )
        raw_denue = source.load_denue(
            destination_context,
            year,
            month,
            patterns,
        )
        raw_mesh = source.load_mesh(competition_context)
        population_columns = tuple(
            dict.fromkeys(
                column
                for definition in definitions
                for column in definition.demand_columns
            )
        )
        if "population" in weightings and "pobtot" not in population_columns:
            population_columns = (*population_columns, "pobtot")
        census = source.load_census(competition_context, population_columns)
        raw_parks = (
            source.load_parks(destination_context)
            if "public_parks" in services
            else empty_parks()
        )
        denue = _prepare_denue(raw_denue, network)
        parks = _prepare_parks(raw_parks, network)
        mesh = engine.prepare_mesh(raw_mesh, network)
        census_mesh = engine.disaggregate_census_to_mesh(
            mesh,
            census,
            population_columns=population_columns,
        )
        result_mesh = census_mesh.loc[
            census_mesh.geometry.intersects(query_geometry)
        ].copy()
        surfaces = _service_surfaces(
            denue,
            parks,
            census_mesh,
            network,
            scenarios,
            result_mesh=result_mesh,
            routing_batch_size=routing_batch_size,
        )
    finally:
        if owns_source:
            source.close()
    return _assemble_output(polygons, projected, surfaces, scenarios)


def _job_surfaces(
    denue: gpd.GeoDataFrame,
    mesh: gpd.GeoDataFrame,
    network: engine.RoutingNetwork,
    scenarios: Sequence[_Scenario],
    *,
    routing_batch_size: int,
) -> dict[tuple[str, float, float], tuple[gpd.GeoDataFrame, str]]:
    route_scenarios = list(
        dict.fromkeys(
            (
                item.category,
                item.half_life_minutes,
                item.max_travel_time_minutes,
            )
            for item in scenarios
        )
    )
    names = {
        scenario: f"_job_scenario_{position}"
        for position, scenario in enumerate(route_scenarios)
    }
    configurations = {
        names[(category, half_life, cutoff)]: (
            _JOB_DEFINITIONS[category],
            engine.DecayConfig(
                half_life * engine.SECONDS_PER_MINUTE,
                cutoff * engine.SECONDS_PER_MINUTE,
            ),
        )
        for category, half_life, cutoff in route_scenarios
    }
    surface = engine.calculate_job_accessibility_configurations(
        denue,
        mesh,
        network,
        configurations,
        batch_size=routing_batch_size,
    )
    return {scenario: (surface, name) for scenario, name in names.items()}


def _service_surfaces(
    denue: gpd.GeoDataFrame,
    parks: gpd.GeoDataFrame,
    census_mesh: gpd.GeoDataFrame,
    network: engine.RoutingNetwork,
    scenarios: Sequence[_Scenario],
    *,
    result_mesh: gpd.GeoDataFrame,
    routing_batch_size: int,
) -> dict[tuple[str, float, float], tuple[gpd.GeoDataFrame, str]]:
    configurations: dict[str, set[tuple[float, float]]] = defaultdict(set)
    for scenario in scenarios:
        configurations[scenario.category].add(
            (scenario.half_life_minutes, scenario.max_travel_time_minutes)
        )
    if all(len(items) == 1 for items in configurations.values()):
        return _service_surfaces_single_pass(
            denue,
            parks,
            census_mesh,
            network,
            scenarios,
            result_mesh=result_mesh,
            routing_batch_size=routing_batch_size,
        )

    grouped: dict[tuple[float, float], set[str]] = defaultdict(set)
    for scenario in scenarios:
        grouped[(scenario.half_life_minutes, scenario.max_travel_time_minutes)].add(
            scenario.category
        )
    result: dict[tuple[str, float, float], tuple[gpd.GeoDataFrame, str]] = {}
    categories_in_order = tuple(dict.fromkeys(item.category for item in scenarios))
    definitions = tuple(_SERVICE_DEFINITIONS[item] for item in categories_in_order)
    definitions_by_name = {item.name: item for item in definitions}
    for (half_life, cutoff), categories in grouped.items():
        decay = engine.DecayConfig(
            half_life * engine.SECONDS_PER_MINUTE,
            cutoff * engine.SECONDS_PER_MINUTE,
        )
        selected = tuple(
            replace(definitions_by_name[item.name], decay=decay)
            for item in definitions
            if item.name in categories
        )
        columns = tuple(f"service_accessibility_{item.name}" for item in selected)
        model = engine.ServiceModelDefinition(
            selected,
            "service_accessibility_",
            columns,
        )
        surface = engine._calculate_service_accessibility(  # noqa: SLF001
            denue,
            parks,
            census_mesh,
            network,
            model,
            result_mesh=result_mesh,
            batch_size=routing_batch_size,
        )
        for category in categories:
            result[(category, half_life, cutoff)] = (
                surface,
                f"service_accessibility_{category}",
            )
    return result


def _service_surfaces_single_pass(
    denue: gpd.GeoDataFrame,
    parks: gpd.GeoDataFrame,
    census_mesh: gpd.GeoDataFrame,
    network: engine.RoutingNetwork,
    scenarios: Sequence[_Scenario],
    *,
    result_mesh: gpd.GeoDataFrame,
    routing_batch_size: int,
) -> dict[tuple[str, float, float], tuple[gpd.GeoDataFrame, str]]:
    unique = {
        (item.category, item.half_life_minutes, item.max_travel_time_minutes)
        for item in scenarios
    }
    ordered = list(dict.fromkeys(item.category for item in scenarios))
    scenarios_by_category = {
        item.category: item
        for item in scenarios
        if (
            item.category,
            item.half_life_minutes,
            item.max_travel_time_minutes,
        )
        in unique
    }
    definitions = tuple(
        replace(
            _SERVICE_DEFINITIONS[category],
            decay=engine.DecayConfig(
                scenarios_by_category[category].half_life_minutes
                * engine.SECONDS_PER_MINUTE,
                scenarios_by_category[category].max_travel_time_minutes
                * engine.SECONDS_PER_MINUTE,
            ),
        )
        for category in ordered
    )
    model = engine.ServiceModelDefinition(
        definitions,
        "service_accessibility_",
        tuple(f"service_accessibility_{item.name}" for item in definitions),
    )
    surface = engine._calculate_service_accessibility(  # noqa: SLF001
        denue,
        parks,
        census_mesh,
        network,
        model,
        result_mesh=result_mesh,
        batch_size=routing_batch_size,
    )
    return {
        (category, scenario.half_life_minutes, scenario.max_travel_time_minutes): (
            surface,
            f"service_accessibility_{category}",
        )
        for category in ordered
        for scenario in (scenarios_by_category[category],)
    }


def _assemble_output(
    original: gpd.GeoDataFrame,
    projected: gpd.GeoDataFrame,
    surfaces: Mapping[
        tuple[str, float, float],
        tuple[gpd.GeoDataFrame, str],
    ],
    scenarios: Sequence[_Scenario],
) -> pd.DataFrame:
    result = pd.DataFrame(index=original.index.copy())
    for scenario in scenarios:
        surface, value_column = surfaces[
            (
                scenario.category,
                scenario.half_life_minutes,
                scenario.max_travel_time_minutes,
            )
        ]
        result[scenario.column] = _aggregate_surface(
            projected,
            surface,
            value_column,
            scenario.weighting,
        )
    values = result.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        message = "Accessibility output must be finite and nonnegative"
        raise ValueError(message)
    return result.astype("float64")


def _aggregate_surface(
    polygons: gpd.GeoDataFrame,
    surface: gpd.GeoDataFrame,
    value_column: str,
    weighting: PolygonWeighting,
) -> np.ndarray:
    required = [value_column, "geometry"]
    if weighting == "population":
        required.append("pobtot")
    missing = set(required).difference(surface.columns)
    if missing:
        message = f"Accessibility surface is missing columns: {sorted(missing)}"
        raise ValueError(message)
    mesh = surface.to_crs(engine.WANTED_CRS)[required].copy()
    mesh["_mesh_row"] = np.arange(len(mesh), dtype=np.int64)
    mesh["_mesh_area"] = mesh.geometry.area
    targets = polygons[["_polygon_row", "geometry"]]
    intersections = gpd.overlay(
        targets,
        mesh,
        how="intersection",
        keep_geom_type=False,
    )
    intersections["_overlap_area"] = intersections.geometry.area
    intersections = intersections.loc[intersections["_overlap_area"] > 0].copy()
    if intersections.empty or intersections[value_column].isna().any():
        message = "Accessibility surface must completely cover every polygon"
        raise ValueError(message)
    covered = intersections.dissolve(by="_polygon_row").geometry.area
    polygon_area = polygons.set_index("_polygon_row").geometry.area
    if not np.isclose(
        covered.reindex(polygon_area.index),
        polygon_area,
        rtol=1e-7,
        atol=1e-3,
    ).all():
        message = "Accessibility surface must completely cover every polygon"
        raise ValueError(message)
    if weighting == "area":
        weights = intersections["_overlap_area"]
    else:
        population = pd.to_numeric(intersections["pobtot"], errors="coerce")
        if population.isna().any() or (population < 0).any():
            message = "Mesh population must be complete and nonnegative"
            raise ValueError(message)
        weights = population * (
            intersections["_overlap_area"] / intersections["_mesh_area"]
        )
    weighted = intersections[value_column].astype(float) * weights
    numerator = weighted.groupby(intersections["_polygon_row"], sort=False).sum()
    denominator = weights.groupby(intersections["_polygon_row"], sort=False).sum()
    if (denominator.reindex(polygon_area.index).fillna(0) <= 0).any():
        message = f"Cannot use {weighting} weighting with a zero-weight polygon"
        raise ValueError(message)
    return (
        numerator.div(denominator)
        .reindex(polygon_area.index)
        .to_numpy(dtype=np.float64)
    )


def _validate_polygons(
    polygons: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, BaseGeometry]:
    if not isinstance(polygons, gpd.GeoDataFrame):
        message = "polygons must be a GeoDataFrame"
        raise TypeError(message)
    if polygons.crs is None:
        message = "polygons must have a defined CRS"
        raise ValueError(message)
    geometries = polygons.geometry
    if geometries.isna().any() or geometries.is_empty.any():
        message = "polygons must contain complete, nonempty geometries"
        raise ValueError(message)
    if not geometries.geom_type.isin(("Polygon", "MultiPolygon")).all():
        message = "polygons must contain only Polygon or MultiPolygon geometries"
        raise ValueError(message)
    if not geometries.is_valid.all():
        message = "polygons must contain only valid geometries"
        raise ValueError(message)
    projected = polygons[[polygons.geometry.name]].to_crs(engine.WANTED_CRS).copy()
    if projected.geometry.name != "geometry":
        projected = projected.rename_geometry("geometry")
    projected["_polygon_row"] = np.arange(len(projected), dtype=np.int64)
    geometry = projected.geometry.union_all() if not projected.empty else None
    return projected, cast("BaseGeometry", geometry)


def _validate_snapshot(year: object, month: object) -> None:
    if isinstance(year, bool) or not isinstance(year, int):
        message = "year must be a supported integer DENUE year"
        raise TypeError(message)
    if isinstance(month, bool) or not isinstance(month, int):
        message = "month must be a supported integer DENUE month"
        raise TypeError(message)
    if (year, month) not in DENUE_TABLES:
        message = f"DENUE snapshot is not available for {year}-{month:02d}"
        raise ValueError(message)


def _validate_categories(
    values: object,
    allowed: Mapping[str, object],
    label: str,
) -> list[str]:
    if not isinstance(values, list) or not values:
        message = f"{label} must be a nonempty list"
        raise TypeError(message)
    if len(values) != len(set(values)):
        message = f"{label} cannot contain duplicate values"
        raise ValueError(message)
    unknown = [value for value in values if value not in allowed]
    if unknown:
        message = f"Unsupported {label} values: {unknown}"
        raise ValueError(message)
    return cast("list[str]", values)


def _validate_optional_numbers(
    values: object,
    label: str,
) -> list[float] | None:
    if values is None:
        return None
    return _validate_numbers(values, [], label)


def _validate_numbers(
    values: object,
    default: list[float],
    label: str,
) -> list[float]:
    if values is None:
        return default
    if not isinstance(values, list) or not values:
        message = f"{label} must be a nonempty list"
        raise TypeError(message)
    numbers: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            message = f"{label} values must be finite positive numbers"
            raise TypeError(message)
        numeric = float(value)
        if not math.isfinite(numeric) or numeric <= 0:
            message = f"{label} values must be finite positive numbers"
            raise ValueError(message)
        numbers.append(numeric)
    if len(numbers) != len(set(numbers)):
        message = f"{label} cannot contain duplicate values"
        raise ValueError(message)
    return numbers


def _validate_weightings(values: object) -> list[PolygonWeighting]:
    if values is None:
        return [DEFAULT_POLYGON_WEIGHTING]
    if not isinstance(values, list) or not values:
        message = "polygon_weighting must be a nonempty list"
        raise TypeError(message)
    if len(values) != len(set(values)):
        message = "polygon_weighting cannot contain duplicate values"
        raise ValueError(message)
    if any(item not in ("area", "population") for item in values):
        message = f"Unsupported polygon_weighting values: {values}"
        raise ValueError(message)
    return cast("list[PolygonWeighting]", values)


def _validate_decay_pairs(scenarios: Sequence[_Scenario]) -> None:
    invalid = [
        item
        for item in scenarios
        if item.max_travel_time_minutes <= item.half_life_minutes
    ]
    if invalid:
        message = "Every max travel time must be greater than its half-life"
        raise ValueError(message)


def _job_scenario(
    snapshot: tuple[int, int],
    sector: str,
    decay: tuple[float, float],
    weighting: PolygonWeighting,
) -> _Scenario:
    year, month = snapshot
    half_life, cutoff = decay
    column = (
        f"job_accessibility__year={year}__month={month:02d}"
        f"__job_sector={sector}__half_life_minutes={_format_number(half_life)}"
        f"__max_travel_time_minutes={_format_number(cutoff)}"
        f"__polygon_weighting={weighting}"
    )
    return _Scenario(sector, half_life, cutoff, weighting, column)


def _service_scenario(
    snapshot: tuple[int, int],
    service: str,
    decay: tuple[float, float],
    weighting: PolygonWeighting,
) -> _Scenario:
    year, month = snapshot
    half_life, cutoff = decay
    column = (
        f"service_accessibility__year={year}__month={month:02d}"
        f"__service_type={service}__half_life_minutes={_format_number(half_life)}"
        f"__max_travel_time_minutes={_format_number(cutoff)}"
        f"__polygon_weighting={weighting}"
    )
    return _Scenario(service, half_life, cutoff, weighting, column)


def _format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else format(value, "g")


def _prepare_denue(
    raw: gpd.GeoDataFrame,
    network: engine.RoutingNetwork,
) -> gpd.GeoDataFrame:
    if raw.empty:
        result = raw.to_crs(engine.WANTED_CRS).copy()
        result["num_workers"] = pd.Series(dtype=float, index=result.index)
        result[engine.NETWORK_NODE_COLUMN] = pd.Series(
            dtype="Int64",
            index=result.index,
        )
        return result
    return engine.prepare_denue(raw, network)


def _prepare_parks(
    raw: gpd.GeoDataFrame,
    network: engine.RoutingNetwork,
) -> gpd.GeoDataFrame:
    if raw.empty:
        result = raw.to_crs(engine.WANTED_CRS).copy()
        result[engine.NETWORK_NODE_COLUMN] = pd.Series(
            dtype="Int64",
            index=result.index,
        )
        return result
    return engine.prepare_parks(raw, network)
