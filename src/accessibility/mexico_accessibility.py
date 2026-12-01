"""Internal numerical engine for Mexican polygon accessibility metrics.

The public API lives in :mod:`accessibility.metrics`. This module contains the
in-memory preparation, routing, gravity, and service-competition calculations
shared by the job and service metrics.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Literal, Protocol

import geopandas as gpd
import numpy as np
import numpy.typing as npt
import pandarm as pdna
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

SECONDS_PER_MINUTE = 60
WANTED_CRS = "EPSG:6372"
EDGE_WEIGHT = "travel_time"
NETWORK_NODE_COLUMN = "osmid_drive"
DEFAULT_MAPPING_DISTANCE_METERS = 1_000.0
DEFAULT_ROUTING_BATCH_SIZE = 16
LOGGER = logging.getLogger(__name__)

EMPLOYEE_BAND_TO_WORKERS: dict[str, float] = {
    "0 a 5 personas": 3.0,
    "6 a 10 personas": 8.0,
    "11 a 30 personas": 20.0,
    "31 a 50 personas": 40.0,
    "51 a 100 personas": 75.0,
    "101 a 250 personas": 175.0,
    "251 y más personas": 500.0,
}


def _finite_positive_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{label} must be a finite positive number"
        raise TypeError(msg)
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        msg = f"{label} must be a finite positive number"
        raise ValueError(msg)
    return numeric


@dataclass(frozen=True, slots=True)
class DecayConfig:
    """Exponential half-life decay and its independent routing cutoff."""

    half_life_seconds: float
    cutoff_seconds: float

    def __post_init__(self) -> None:
        half_life = _finite_positive_number(self.half_life_seconds, "Half-life")
        cutoff = _finite_positive_number(self.cutoff_seconds, "Cutoff")
        if cutoff <= half_life:
            msg = "Cutoff must be greater than the half-life"
            raise ValueError(msg)
        object.__setattr__(self, "half_life_seconds", half_life)
        object.__setattr__(self, "cutoff_seconds", cutoff)


@dataclass(frozen=True, slots=True)
class JobSectorDefinition:
    """One SCIAN-defined job opportunity measure."""

    name: str
    scian_pattern: str


@dataclass(frozen=True, slots=True)
class ServiceCategoryDefinition:
    """One service destination type and its accessibility assumptions."""

    name: str
    output_category: str
    scian_pattern: str | None
    capacity_source: Literal["workers", "area"]
    capacity_multiplier: float
    demand_columns: tuple[str, ...]
    decay: DecayConfig

    def __post_init__(self) -> None:
        multiplier = _finite_positive_number(
            self.capacity_multiplier,
            "Capacity multiplier",
        )
        if not self.name or not self.output_category:
            msg = "Service names and output categories must be nonempty"
            raise ValueError(msg)
        if not self.demand_columns:
            msg = "A service must declare at least one demand column"
            raise ValueError(msg)
        if self.capacity_source == "area" and self.scian_pattern is not None:
            msg = "Area-based services cannot declare a DENUE SCIAN pattern"
            raise ValueError(msg)
        if self.capacity_source == "workers" and self.scian_pattern is None:
            msg = "Worker-based services require a DENUE SCIAN pattern"
            raise ValueError(msg)
        object.__setattr__(self, "capacity_multiplier", multiplier)


@dataclass(frozen=True, slots=True)
class ServiceModelDefinition:
    """A named set of service definitions and its output contract."""

    definitions: tuple[ServiceCategoryDefinition, ...]
    output_prefix: str
    output_columns: tuple[str, ...]


class RoutingNetwork(Protocol):
    """The small portion of the pandarm API used by this module."""

    def nodes_in_range(
        self,
        nodes: np.ndarray,
        radius: float,
        imp_name: str | None = None,
    ) -> pd.DataFrame: ...

    def get_node_ids(
        self,
        x_col: pd.Series,
        y_col: pd.Series,
        mapping_distance: float | None = None,
    ) -> pd.Series: ...


JOB_DECAY = DecayConfig(15 * SECONDS_PER_MINUTE, 45 * SECONDS_PER_MINUTE)
LOCAL_SERVICE_DECAY = DecayConfig(
    5 * SECONDS_PER_MINUTE,
    15 * SECONDS_PER_MINUTE,
)
NEIGHBORHOOD_SERVICE_DECAY = DecayConfig(
    10 * SECONDS_PER_MINUTE,
    30 * SECONDS_PER_MINUTE,
)
REGIONAL_SERVICE_DECAY = DecayConfig(
    15 * SECONDS_PER_MINUTE,
    30 * SECONDS_PER_MINUTE,
)

JOB_SECTORS: tuple[JobSectorDefinition, ...] = (
    JobSectorDefinition("all", r"^\d{6}"),
    JobSectorDefinition("manufacture", r"^(31|32|33)\d{4}"),
    JobSectorDefinition("construction", r"^23\d{4}"),
    JobSectorDefinition("logistics", r"^(48|49)\d{4}"),
    JobSectorDefinition("commerce", r"^(43|46)\d{4}"),
    JobSectorDefinition("business_services", r"^(51|52|53|54|55|56)\d{4}"),
    JobSectorDefinition("care_education_health", r"^(61|62)\d{4}"),
    JobSectorDefinition("local_services", r"^(71|72|81)\d{4}"),
)

SERVICE_DEFINITIONS: tuple[ServiceCategoryDefinition, ...] = (
    ServiceCategoryDefinition(
        "groceries",
        "groceries",
        r"^(?:4611|46211)",
        "workers",
        1,
        ("pobtot",),
        LOCAL_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "pharmacies",
        "pharmacies",
        r"^46411",
        "workers",
        120,
        ("pobtot",),
        LOCAL_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "childcare",
        "childcare",
        r"^6244",
        "workers",
        8,
        ("p_0a2", "p_3a5"),
        LOCAL_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "primary_schools",
        "primary_schools",
        r"^61112",
        "workers",
        30,
        ("p_6a11",),
        LOCAL_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "secondary_schools",
        "secondary_schools",
        r"^(?:61113|61114)",
        "workers",
        30,
        ("p_12a14",),
        NEIGHBORHOOD_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "primary_healthcare",
        "primary_healthcare",
        r"^(?:621111|621112|621115|621116)$",
        "workers",
        16,
        ("pobtot",),
        NEIGHBORHOOD_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "hospitals",
        "hospitals",
        r"^622",
        "workers",
        20,
        ("pobtot",),
        REGIONAL_SERVICE_DECAY,
    ),
    ServiceCategoryDefinition(
        "public_parks",
        "public_parks",
        None,
        "area",
        2 / 30,
        ("pobtot",),
        LOCAL_SERVICE_DECAY,
    ),
)

JOB_ACCESSIBILITY_COLUMNS = tuple(
    f"job_accessibility_{definition.name}" for definition in JOB_SECTORS
)
SERVICE_CATEGORIES = tuple(
    definition.output_category for definition in SERVICE_DEFINITIONS
)
SERVICE_ACCESSIBILITY_COLUMNS = tuple(
    f"service_accessibility_{category}" for category in SERVICE_CATEGORIES
)
SERVICE_MODEL = ServiceModelDefinition(
    SERVICE_DEFINITIONS,
    "service_accessibility_",
    SERVICE_ACCESSIBILITY_COLUMNS,
)


def exponential_decay_weights(
    travel_times_seconds: npt.ArrayLike,
    config: DecayConfig,
) -> npt.NDArray[np.float64]:
    """Return half-life weights, retaining the cutoff endpoint."""
    try:
        values = np.asarray(travel_times_seconds)
    except (TypeError, ValueError) as error:
        msg = "Travel times must be a numeric array"
        raise ValueError(msg) from error
    if not np.issubdtype(values.dtype, np.number) or np.issubdtype(
        values.dtype,
        np.bool_,
    ):
        msg = "Travel times must be a numeric array"
        raise ValueError(msg)
    times = values.astype(np.float64, copy=False)
    if not np.isfinite(times).all() or (times < 0).any():
        msg = "Travel times must be finite, nonmissing, and nonnegative"
        raise ValueError(msg)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.where(
            times <= config.cutoff_seconds,
            np.exp2(-(times / config.half_life_seconds)),
            0.0,
        )
    return weights.astype(np.float64, copy=False)


def build_drive_network(
    nodes: gpd.GeoDataFrame,
    edges: pd.DataFrame,
) -> pdna.Network:
    """Build the directed pandarm network used by all three models."""
    _require_columns(nodes, ("geometry",), "Network nodes")
    _require_columns(edges, ("u", "v", EDGE_WEIGHT), "Network edges")
    _require_crs(nodes, "Network nodes")
    projected = nodes.to_crs(WANTED_CRS)
    if not projected.geometry.geom_type.eq("Point").all():
        msg = "Network node geometries must all be points"
        raise ValueError(msg)
    edge_values = edges[[EDGE_WEIGHT]].apply(pd.to_numeric, errors="coerce")
    if (
        edge_values.isna().any(axis=None)
        or not np.isfinite(edge_values.to_numpy()).all()
        or (edge_values < 0).any(axis=None)
    ):
        msg = "Network travel times must be finite and nonnegative"
        raise ValueError(msg)
    return pdna.Network(
        projected.geometry.x.copy(),
        projected.geometry.y.copy(),
        edges["u"].copy(),
        edges["v"].copy(),
        edge_values.copy(),
        twoway=False,
        crs=WANTED_CRS,
    )


def build_drive_network_from_arrays(
    node_ids: npt.ArrayLike,
    node_x: npt.ArrayLike,
    node_y: npt.ArrayLike,
    edge_from: npt.ArrayLike,
    edge_to: npt.ArrayLike,
    travel_time: npt.ArrayLike,
) -> pdna.Network:
    """Build a one-impedance network from compact projected arrays."""
    ids = np.asarray(node_ids, dtype=np.int64)
    x = np.asarray(node_x, dtype=np.float64)
    y = np.asarray(node_y, dtype=np.float64)
    sources = np.asarray(edge_from, dtype=np.int64)
    targets = np.asarray(edge_to, dtype=np.int64)
    times = np.asarray(travel_time, dtype=np.float64)
    if len(ids) == 0 or len(sources) == 0:
        msg = "Drive network must contain nodes and edges"
        raise ValueError(msg)
    if len(ids) != len(x) or len(ids) != len(y):
        msg = "Drive network node arrays must have matching lengths"
        raise ValueError(msg)
    if len(sources) != len(targets) or len(sources) != len(times):
        msg = "Drive network edge arrays must have matching lengths"
        raise ValueError(msg)
    index = pd.Index(ids)
    if not index.is_unique:
        msg = "Drive network node identifiers must be unique"
        raise ValueError(msg)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        msg = "Drive network coordinates must be finite"
        raise ValueError(msg)
    if not np.isfinite(times).all() or (times < 0).any():
        msg = "Drive network travel times must be finite and nonnegative"
        raise ValueError(msg)
    if (index.get_indexer(pd.Index(sources)) < 0).any() or (
        index.get_indexer(pd.Index(targets)) < 0
    ).any():
        msg = "Drive network edges must reference known nodes"
        raise ValueError(msg)
    return pdna.Network(
        pd.Series(x, index=index),
        pd.Series(y, index=index),
        pd.Series(sources),
        pd.Series(targets),
        pd.DataFrame({EDGE_WEIGHT: times}),
        twoway=False,
        crs=WANTED_CRS,
    )


def snap_to_drive_network(
    frame: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    mapping_distance_meters: float = DEFAULT_MAPPING_DISTANCE_METERS,
) -> gpd.GeoDataFrame:
    """Project geometries and map their centroids to driving-network nodes."""
    _require_columns(frame, ("geometry",), "Geometry frame")
    _require_crs(frame, "Geometry frame")
    distance = _finite_positive_number(mapping_distance_meters, "Mapping distance")
    result = frame.to_crs(WANTED_CRS).copy()
    centroids = result.geometry.centroid
    result[NETWORK_NODE_COLUMN] = network.get_node_ids(
        x_col=centroids.x,
        y_col=centroids.y,
        mapping_distance=distance,
    )
    return result


def prepare_denue(
    raw_denue: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    mapping_distance_meters: float = DEFAULT_MAPPING_DISTANCE_METERS,
) -> gpd.GeoDataFrame:
    """Standardize raw DENUE activity, employment, geometry, and node fields."""
    _require_columns(raw_denue, ("codigo_act", "geometry"), "DENUE")
    if raw_denue["codigo_act"].isna().any():
        msg = "DENUE activity codes must be nonmissing"
        raise ValueError(msg)
    result = raw_denue.copy()
    result["codigo_act"] = result["codigo_act"].astype("string")
    if "num_workers" in result:
        result["num_workers"] = pd.to_numeric(result["num_workers"], errors="coerce")
    else:
        _require_columns(result, ("per_ocu",), "DENUE")
        result["num_workers"] = result["per_ocu"].map(EMPLOYEE_BAND_TO_WORKERS)
    valid_workers = result["num_workers"].dropna().to_numpy(dtype=float)
    if not np.isfinite(valid_workers).all() or (valid_workers < 0).any():
        msg = "DENUE worker estimates must be finite and nonnegative when present"
        raise ValueError(msg)
    return snap_to_drive_network(
        result,
        network,
        mapping_distance_meters=mapping_distance_meters,
    )


def prepare_mesh(
    raw_mesh: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    mapping_distance_meters: float = DEFAULT_MAPPING_DISTANCE_METERS,
) -> gpd.GeoDataFrame:
    """Project and snap accessibility origin cells."""
    return snap_to_drive_network(
        raw_mesh,
        network,
        mapping_distance_meters=mapping_distance_meters,
    )


def prepare_parks(
    raw_parks: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    mapping_distance_meters: float = DEFAULT_MAPPING_DISTANCE_METERS,
) -> gpd.GeoDataFrame:
    """Standardize Mexican public-space area and network-node fields."""
    _require_columns(raw_parks, ("geometry",), "Public parks")
    area_column = "area" if "area" in raw_parks else "Sup_M2"
    _require_columns(raw_parks, (area_column,), "Public parks")
    result = raw_parks.copy()
    result["area"] = pd.to_numeric(result[area_column], errors="coerce")
    area = result["area"].dropna().to_numpy(dtype=float)
    if not np.isfinite(area).all() or (area < 0).any():
        msg = "Park area must be finite and nonnegative when present"
        raise ValueError(msg)
    return snap_to_drive_network(
        result,
        network,
        mapping_distance_meters=mapping_distance_meters,
    )


def disaggregate_census_to_mesh(
    mesh: gpd.GeoDataFrame,
    census: gpd.GeoDataFrame,
    *,
    population_columns: Sequence[str] | None = None,
) -> gpd.GeoDataFrame:
    """Allocate census polygon counts to mesh cells by intersection area."""
    _require_columns(mesh, ("geometry", NETWORK_NODE_COLUMN), "Mesh")
    _require_columns(census, ("geometry",), "Census")
    _require_crs(mesh, "Mesh")
    _require_crs(census, "Census")
    columns = tuple(population_columns or _all_population_columns())
    _require_columns(census, columns, "Census")
    if not columns:
        msg = "At least one census population column is required"
        raise ValueError(msg)

    mesh_crs = mesh.crs
    if mesh_crs is None:
        msg = "Mesh must have a defined CRS"
        raise ValueError(msg)
    projected_census = census.to_crs(mesh_crs).copy()
    populations = (
        pd.DataFrame(projected_census.loc[:, list(columns)])
        .apply(
            pd.to_numeric,
            errors="coerce",
        )
        .fillna(0.0)
    )
    if not np.isfinite(populations.to_numpy()).all() or (populations < 0).any(
        axis=None
    ):
        msg = "Census populations must be finite and nonnegative"
        raise ValueError(msg)
    projected_census.loc[:, columns] = populations
    projected_census["_census_area"] = projected_census.geometry.area
    if (projected_census["_census_area"] <= 0).any():
        msg = "Census polygons must have positive area"
        raise ValueError(msg)

    mesh_work = (
        mesh.copy()
        .reset_index(drop=False)
        .rename(
            columns={mesh.index.name or "index": "_source_mesh_index"},
        )
    )
    mesh_work["_mesh_row"] = np.arange(len(mesh_work), dtype=np.int64)
    intersections = gpd.overlay(
        mesh_work[["_mesh_row", "geometry"]],
        projected_census[[*columns, "_census_area", "geometry"]],
        how="intersection",
        keep_geom_type=False,
    )
    intersections = intersections.loc[~intersections.geometry.is_empty].copy()
    intersections["_fraction"] = (
        intersections.geometry.area / intersections["_census_area"]
    )
    allocated = intersections.loc[:, columns].mul(
        intersections["_fraction"],
        axis=0,
    )
    allocated["_mesh_row"] = intersections["_mesh_row"].to_numpy()
    totals = allocated.groupby("_mesh_row", sort=False)[list(columns)].sum()

    result = mesh.copy()
    for column in columns:
        result[column] = (
            pd.Series(
                np.arange(len(result)),
                index=result.index,
            )
            .map(totals[column])
            .fillna(0.0)
        )
    return gpd.GeoDataFrame(result, geometry="geometry", crs=mesh.crs)


def calculate_job_accessibility(
    denue: gpd.GeoDataFrame,
    mesh: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    sectors: Sequence[JobSectorDefinition] = JOB_SECTORS,
    decay: DecayConfig = JOB_DECAY,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> gpd.GeoDataFrame:
    """Calculate raw worker-weighted job accessibility at every mesh cell."""
    configurations = {
        f"job_accessibility_{sector.name}": (sector, decay) for sector in sectors
    }
    return calculate_job_accessibility_configurations(
        denue,
        mesh,
        network,
        configurations,
        batch_size=batch_size,
    )


def calculate_job_accessibility_configurations(
    denue: gpd.GeoDataFrame,
    mesh: gpd.GeoDataFrame,
    network: RoutingNetwork,
    configurations: Mapping[str, tuple[JobSectorDefinition, DecayConfig]],
    *,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> gpd.GeoDataFrame:
    """Calculate differently configured job measures in one routing pass."""
    _require_columns(denue, ("codigo_act", "num_workers", NETWORK_NODE_COLUMN), "DENUE")
    origins = _mesh_origins(mesh)
    mapped = denue.loc[denue[NETWORK_NODE_COLUMN].notna()].copy()
    mapped[NETWORK_NODE_COLUMN] = mapped[NETWORK_NODE_COLUMN].astype(np.int64)
    mapped_workers = pd.to_numeric(mapped["num_workers"], errors="coerce")
    valid = mapped_workers.notna()
    if (
        not np.isfinite(mapped_workers.loc[valid].to_numpy()).all()
        or (mapped_workers.loc[valid] < 0).any()
    ):
        msg = "Job worker values must be finite and nonnegative"
        raise ValueError(msg)
    mapped = mapped.loc[valid].assign(num_workers=mapped_workers.loc[valid])

    values: list[pd.DataFrame] = []
    configs: dict[str, DecayConfig] = {}
    for output_name, (sector, decay) in configurations.items():
        selected = mapped.loc[
            mapped["codigo_act"].astype("string").str.match(sector.scian_pattern)
        ]
        grouped = selected.groupby(NETWORK_NODE_COLUMN)["num_workers"].sum()
        values.append(
            pd.DataFrame(
                {
                    "destination": grouped.index.to_numpy(dtype=np.int64),
                    "category": output_name,
                    "value": grouped.to_numpy(dtype=float),
                }
            )
        )
        configs[output_name] = decay
    destination_values = pd.concat(values, ignore_index=True)
    accessibility = gravity_accessibility(
        origins,
        destination_values,
        network,
        configs,
        batch_size=batch_size,
    )
    return _surface_from_accessibility(mesh, accessibility, tuple(configurations))


def calculate_service_accessibility(
    denue: gpd.GeoDataFrame,
    parks: gpd.GeoDataFrame,
    census_mesh: gpd.GeoDataFrame,
    network: RoutingNetwork,
    *,
    result_mesh: gpd.GeoDataFrame | None = None,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> gpd.GeoDataFrame:
    """Calculate eight narrow V3-style, demand-adjusted service measures."""
    return _calculate_service_accessibility(
        denue,
        parks,
        census_mesh,
        network,
        SERVICE_MODEL,
        result_mesh=result_mesh,
        batch_size=batch_size,
    )


def gravity_accessibility(
    origins: npt.ArrayLike,
    destination_values: pd.DataFrame,
    network: RoutingNetwork,
    configs: Mapping[str, DecayConfig],
    *,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> pd.DataFrame:
    """Sum decay-weighted destination values by origin and category.

    ``destination_values`` must have ``destination``, ``category``, and
    ``value`` columns. Its returned index contains the unique origin nodes and
    its columns follow the order of ``configs``.
    """
    origin_nodes = np.sort(np.unique(np.asarray(origins, dtype=np.int64)))
    if len(origin_nodes) == 0:
        msg = "Accessibility requires at least one origin"
        raise ValueError(msg)
    _require_columns(
        destination_values,
        ("destination", "category", "value"),
        "Destination values",
    )
    if not configs:
        msg = "Accessibility requires at least one category configuration"
        raise ValueError(msg)
    categories = tuple(configs)
    unknown = set(destination_values["category"].dropna()).difference(categories)
    if unknown:
        msg = f"Destination values contain unknown categories: {sorted(unknown)}"
        raise ValueError(msg)
    clean = destination_values.copy()
    clean["value"] = pd.to_numeric(clean["value"], errors="coerce")
    if clean[["destination", "category", "value"]].isna().any(axis=None):
        msg = "Destination values must be complete"
        raise ValueError(msg)
    if not np.isfinite(clean["value"].to_numpy()).all() or (clean["value"] < 0).any():
        msg = "Destination values must be finite and nonnegative"
        raise ValueError(msg)
    clean["destination"] = clean["destination"].astype(np.int64)
    grouped = clean.groupby(["destination", "category"], as_index=False)["value"].sum()
    result = pd.DataFrame(0.0, index=origin_nodes, columns=categories)
    maximum_cutoff = max(config.cutoff_seconds for config in configs.values())

    for routes in _route_batches(
        network,
        origin_nodes,
        maximum_cutoff,
        batch_size=batch_size,
    ):
        for category, config in configs.items():
            category_values = grouped.loc[grouped["category"].eq(category)].set_index(
                "destination"
            )["value"]
            if category_values.empty:
                continue
            selected_routes = routes.loc[
                routes["destination"].isin(category_values.index)
                & routes[EDGE_WEIGHT].le(config.cutoff_seconds)
            ]
            if selected_routes.empty:
                continue
            values = selected_routes["destination"].map(category_values)
            weights = exponential_decay_weights(
                selected_routes[EDGE_WEIGHT].to_numpy(),
                config,
            )
            contributions = (
                pd.Series(
                    values.to_numpy(dtype=float) * weights,
                    index=selected_routes["source"].to_numpy(dtype=np.int64),
                )
                .groupby(level=0)
                .sum()
            )
            result.loc[contributions.index, category] += contributions
    return result


def _calculate_service_accessibility(
    denue: gpd.GeoDataFrame,
    parks: gpd.GeoDataFrame,
    census_mesh: gpd.GeoDataFrame,
    network: RoutingNetwork,
    model: ServiceModelDefinition,
    *,
    result_mesh: gpd.GeoDataFrame | None = None,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> gpd.GeoDataFrame:
    definitions = model.definitions
    output_mesh = census_mesh if result_mesh is None else result_mesh
    result_origins = _mesh_origins(output_mesh)
    destinations = _service_destinations(denue, parks, definitions)
    output_categories = tuple(
        dict.fromkeys(item.output_category for item in definitions)
    )
    demand_by_node = _demand_by_node(census_mesh, definitions)
    competition_origins = demand_by_node.index[
        demand_by_node.gt(0).any(axis="columns")
    ].to_numpy(dtype=np.int64)
    adjusted = _population_adjusted_capacity(
        competition_origins,
        destinations,
        demand_by_node,
        network,
        definitions,
        batch_size=batch_size,
    )
    destination_values = adjusted.rename(
        columns={
            NETWORK_NODE_COLUMN: "destination",
            "output_category": "category",
            "adjusted_capacity": "value",
        }
    )[["destination", "category", "value"]]
    configs = {
        category: next(
            item.decay for item in definitions if item.output_category == category
        )
        for category in output_categories
    }
    accessibility = gravity_accessibility(
        result_origins,
        destination_values,
        network,
        configs,
        batch_size=batch_size,
    ).rename(columns=lambda name: f"{model.output_prefix}{name}")
    return _surface_from_accessibility(
        output_mesh,
        accessibility,
        model.output_columns,
    )


def _service_destinations(
    denue: gpd.GeoDataFrame,
    parks: gpd.GeoDataFrame,
    definitions: Sequence[ServiceCategoryDefinition],
) -> pd.DataFrame:
    _require_columns(denue, ("codigo_act", "num_workers", NETWORK_NODE_COLUMN), "DENUE")
    _require_columns(parks, ("area", NETWORK_NODE_COLUMN), "Public parks")
    classified = pd.Series(pd.NA, index=denue.index, dtype="string")
    for definition in definitions:
        if definition.scian_pattern is None:
            continue
        matches = classified.isna() & denue["codigo_act"].astype("string").str.match(
            definition.scian_pattern
        )
        classified.loc[matches] = definition.name

    rows: list[pd.DataFrame] = []
    for definition in definitions:
        source = (
            parks
            if definition.capacity_source == "area"
            else denue.loc[classified.eq(definition.name)]
        )
        capacity_column = (
            "area" if definition.capacity_source == "area" else "num_workers"
        )
        capacity = (
            pd.to_numeric(source[capacity_column], errors="coerce")
            * definition.capacity_multiplier
        )
        usable = source[NETWORK_NODE_COLUMN].notna() & capacity.notna()
        selected_capacity = capacity.loc[usable]
        if (
            not np.isfinite(selected_capacity.to_numpy()).all()
            or (selected_capacity < 0).any()
        ):
            msg = (
                f"Service capacity must be finite and nonnegative for {definition.name}"
            )
            raise ValueError(msg)
        rows.append(
            pd.DataFrame(
                {
                    NETWORK_NODE_COLUMN: source.loc[usable, NETWORK_NODE_COLUMN].astype(
                        np.int64
                    ),
                    "service_type": definition.name,
                    "output_category": definition.output_category,
                    "capacity": selected_capacity.to_numpy(dtype=float),
                },
                index=source.index[usable],
            ).reset_index(drop=True)
        )
    return pd.concat(rows, ignore_index=True)


def _demand_by_node(
    census_mesh: gpd.GeoDataFrame,
    definitions: Sequence[ServiceCategoryDefinition],
) -> pd.DataFrame:
    demands = tuple(dict.fromkeys(item.demand_columns for item in definitions))
    required = tuple(dict.fromkeys(column for demand in demands for column in demand))
    _require_columns(census_mesh, (*required, NETWORK_NODE_COLUMN), "Census mesh")
    result = pd.DataFrame(index=census_mesh.index)
    for demand in demands:
        name = _demand_key(demand)
        numeric = pd.DataFrame(census_mesh.loc[:, list(demand)]).apply(
            pd.to_numeric,
            errors="coerce",
        )
        if (
            numeric.isna().any(axis=None)
            or not np.isfinite(numeric.to_numpy()).all()
            or (numeric < 0).any(axis=None)
        ):
            msg = f"Census demand must be complete and nonnegative for {list(demand)}"
            raise ValueError(msg)
        result[name] = numeric.sum(axis=1)
    result[NETWORK_NODE_COLUMN] = census_mesh[NETWORK_NODE_COLUMN].to_numpy()
    result = result.loc[result[NETWORK_NODE_COLUMN].notna()]
    return result.groupby(NETWORK_NODE_COLUMN, sort=False).sum()


def _population_adjusted_capacity(
    origins: np.ndarray,
    destinations: pd.DataFrame,
    demand_by_node: pd.DataFrame,
    network: RoutingNetwork,
    definitions: Sequence[ServiceCategoryDefinition],
    *,
    batch_size: int = DEFAULT_ROUTING_BATCH_SIZE,
) -> pd.DataFrame:
    definitions_by_name = {item.name: item for item in definitions}
    reached = {
        name: pd.Series(
            0.0,
            index=np.sort(
                destinations.loc[
                    destinations["service_type"].eq(name),
                    NETWORK_NODE_COLUMN,
                ].unique()
            ),
        )
        for name in definitions_by_name
    }
    maximum_cutoff = max(item.decay.cutoff_seconds for item in definitions)
    for routes in _route_batches(
        network,
        origins,
        maximum_cutoff,
        batch_size=batch_size,
    ):
        for name, definition in definitions_by_name.items():
            nodes = reached[name].index
            if nodes.empty:
                continue
            selected = routes.loc[
                routes["destination"].isin(nodes)
                & routes[EDGE_WEIGHT].le(definition.decay.cutoff_seconds)
            ]
            if selected.empty:
                continue
            demand_key = _demand_key(definition.demand_columns)
            origin_demand = selected["source"].map(demand_by_node[demand_key])
            if origin_demand.isna().any():
                msg = "Routing contains an origin absent from census demand"
                raise ValueError(msg)
            weights = exponential_decay_weights(
                selected[EDGE_WEIGHT].to_numpy(),
                definition.decay,
            )
            contribution = (
                pd.Series(
                    origin_demand.to_numpy(dtype=float) * weights,
                    index=selected["destination"].to_numpy(dtype=np.int64),
                )
                .groupby(level=0)
                .sum()
            )
            reached[name] = reached[name].add(contribution, fill_value=0.0)

    result = destinations.copy()
    adjusted = np.zeros(len(result), dtype=float)
    for name in definitions_by_name:
        mask = result["service_type"].eq(name)
        population = result.loc[mask, NETWORK_NODE_COLUMN].map(reached[name])
        if population.isna().any():
            msg = f"Population adjustment omitted a {name} destination"
            raise ValueError(msg)
        adjusted[mask.to_numpy()] = result.loc[mask, "capacity"].to_numpy(
            dtype=float
        ) / population.where(population > 1, 1).to_numpy(dtype=float)
    result["adjusted_capacity"] = adjusted
    return result


def _route_batches(
    network: RoutingNetwork,
    origins: np.ndarray,
    maximum_cutoff: float,
    *,
    batch_size: int,
) -> Iterator[pd.DataFrame]:
    if batch_size <= 0:
        msg = "Routing batch size must be positive"
        raise ValueError(msg)
    batch_count = math.ceil(len(origins) / batch_size)
    for batch_index, start in enumerate(range(0, len(origins), batch_size), start=1):
        if batch_index == 1 or batch_index % 100 == 0 or batch_index == batch_count:
            LOGGER.info(
                "Routing %d origins in %d batches: batch %d/%d",
                len(origins),
                batch_count,
                batch_index,
                batch_count,
            )
        batch = origins[start : start + batch_size]
        routes = network.nodes_in_range(
            batch,
            maximum_cutoff,
            imp_name=EDGE_WEIGHT,
        )
        yield _validate_routes(routes, batch, maximum_cutoff)


def _validate_routes(
    routes: pd.DataFrame,
    expected_sources: np.ndarray,
    maximum_cutoff: float,
) -> pd.DataFrame:
    _require_columns(routes, ("source", "destination", EDGE_WEIGHT), "Routes")
    if routes.empty or routes[["source", "destination", EDGE_WEIGHT]].isna().any(
        axis=None
    ):
        msg = "Routes must be nonempty, complete, finite, and nonmissing"
        raise ValueError(msg)
    times = pd.to_numeric(routes[EDGE_WEIGHT], errors="coerce").to_numpy(dtype=float)
    if (
        not np.isfinite(times).all()
        or (times < 0).any()
        or (times > maximum_cutoff).any()
    ):
        msg = "Route times must be finite, nonnegative, and inside the routing cutoff"
        raise ValueError(msg)
    if routes.duplicated(["source", "destination"]).any():
        msg = "Routes must be unique by source and destination"
        raise ValueError(msg)
    missing = set(expected_sources).difference(routes["source"])
    if missing:
        msg = f"Routing is incomplete for origins: {sorted(missing)}"
        raise ValueError(msg)
    return routes


def _surface_from_accessibility(
    mesh: gpd.GeoDataFrame,
    accessibility: pd.DataFrame,
    columns: Sequence[str],
) -> gpd.GeoDataFrame:
    result = mesh.copy().merge(
        accessibility,
        left_on=NETWORK_NODE_COLUMN,
        right_index=True,
        how="left",
        validate="m:1",
    )
    unmapped = result[NETWORK_NODE_COLUMN].isna()
    result.loc[unmapped, list(columns)] = 0.0
    mapped_values = result.loc[~unmapped, list(columns)]
    if (
        mapped_values.isna().any(axis=None)
        or not np.isfinite(mapped_values.to_numpy()).all()
        or (mapped_values < 0).any(axis=None)
    ):
        msg = "Accessibility surface must be complete, finite, and nonnegative"
        raise ValueError(msg)
    return gpd.GeoDataFrame(result, geometry="geometry", crs=mesh.crs)


def _mesh_origins(mesh: gpd.GeoDataFrame) -> np.ndarray:
    _require_columns(mesh, ("geometry", NETWORK_NODE_COLUMN), "Mesh")
    _require_crs(mesh, "Mesh")
    origins = np.sort(mesh[NETWORK_NODE_COLUMN].dropna().astype(np.int64).unique())
    if len(origins) == 0:
        msg = "Mesh requires at least one mapped origin"
        raise ValueError(msg)
    return origins


def _all_population_columns() -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            column
            for definition in SERVICE_DEFINITIONS
            for column in definition.demand_columns
        )
    )


def _demand_key(columns: Sequence[str]) -> str:
    return " + ".join(columns)


def _require_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    label: str,
) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        msg = f"{label} is missing columns: {sorted(missing)}"
        raise ValueError(msg)


def _require_crs(frame: gpd.GeoDataFrame, label: str) -> None:
    if frame.crs is None:
        msg = f"{label} must have a defined CRS"
        raise ValueError(msg)
