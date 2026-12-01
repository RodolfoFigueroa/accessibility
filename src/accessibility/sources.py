"""Ephemeral PostgreSQL and OpenStreetMap data access."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import geopandas as gpd
import numpy as np
import osmnx as ox
import shapely
from shapely.geometry import LineString
from sqlalchemy import URL, create_engine
from sqlalchemy.pool import NullPool

from accessibility import local_osm
from accessibility import mexico_accessibility as engine

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import networkx as nx
    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.base import BaseGeometry
    from sqlalchemy.engine import Engine

DENUE_TABLES: Final[dict[tuple[int, int], str]] = {
    (2020, 11): "denue_2020_11",
    (2021, 11): "denue_2021_11",
    (2022, 11): "denue_2022_11",
    (2023, 11): "denue_2023_11",
    (2024, 11): "denue_2024_11",
    (2025, 5): "denue_2025_05",
}
CENSUS_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "pobtot",
        "p_0a2",
        "p_3a5",
        "p_6a11",
        "p_12a14",
        "p_15a17",
        "p_18a24",
        "pob15_64",
    }
)
REQUIRED_ENVIRONMENT: Final[tuple[str, ...]] = (
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_DB",
)
OSM_SPEED_FALLBACK_KPH: Final[float] = 30.0
NETWORK_CACHE_VERSION: Final[int] = 5
MAX_NETWORK_EDGE_LENGTH_METERS: Final[float] = 200.0
RETAIN_ALL_NETWORK_COMPONENTS: Final[bool] = False
LOGGER = logging.getLogger(__name__)
_AGEB_QUERY: Final = """
    SELECT cvegeo, geometry
    FROM census_2020_ageb
    WHERE cvegeo = ANY(%(cvegeos)s)
"""
_MESH_QUERY: Final = """
    SELECT codigo, geometry
    FROM public.mesh_level_9
    WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
      AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
"""
_CENSUS_QUERY: Final = """
    SELECT pobtot, p_0a2, p_3a5, p_6a11, p_12a14, p_15a17,
           p_18a24, pob15_64, geometry
    FROM public.census_2020_ageb
    WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
      AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
"""
_DENUE_QUERIES: Final[dict[tuple[int, int], str]] = {
    (2020, 11): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2020_11
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
    (2021, 11): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2021_11
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
    (2022, 11): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2022_11
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
    (2023, 11): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2023_11
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
    (2024, 11): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2024_11
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
    (2025, 5): """
        SELECT codigo_act, per_ocu, geometry FROM public.denue_2025_05
        WHERE geometry && ST_Envelope(ST_GeomFromText(%(context_wkt)s, 6372))
          AND ST_Intersects(geometry, ST_GeomFromText(%(context_wkt)s, 6372))
          AND (%(scian_pattern)s = '' OR codigo_act::text ~ %(scian_pattern)s)
    """,
}


class MexicoDataSources:
    """Read the national spatial layers required by one metric execution."""

    def __init__(
        self,
        database: Engine,
        *,
        osm_index: Path | None = None,
        network_cache_dir: Path | None = None,
        refresh_network_cache: bool = False,
    ) -> None:
        self._osm_index = osm_index
        self._database = database
        self._network_cache_dir = network_cache_dir
        self._refresh_network_cache = refresh_network_cache

    @classmethod
    def from_environment(
        cls,
        *,
        osm_index: Path | None = None,
        network_cache_dir: Path | None = None,
        refresh_network_cache: bool = False,
    ) -> MexicoDataSources:
        """Create a read-only, non-pooling database connection from the environment."""
        missing = [name for name in REQUIRED_ENVIRONMENT if not os.getenv(name)]
        if missing:
            message = f"Missing PostgreSQL environment variables: {', '.join(missing)}"
            raise RuntimeError(message)
        try:
            port = int(os.environ["POSTGRES_PORT"])
        except ValueError as error:
            message = "POSTGRES_PORT must be an integer"
            raise RuntimeError(message) from error
        url = URL.create(
            "postgresql+psycopg2",
            username=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            host=os.environ["POSTGRES_HOST"],
            port=port,
            database=os.environ["POSTGRES_DB"],
        )
        database = create_engine(
            url,
            connect_args={"options": "-c default_transaction_read_only=on"},
            poolclass=NullPool,
        )
        return cls(
            database,
            osm_index=osm_index,
            network_cache_dir=network_cache_dir,
            refresh_network_cache=refresh_network_cache,
        )

    def close(self) -> None:
        """Release database resources held during this execution."""
        self._database.dispose()

    def load_agebs(self, cvegeos: list[str]) -> gpd.GeoDataFrame:
        """Load AGEB geometries in the requested CVEGEO order."""
        requested = validate_cvegeos(cvegeos)
        loaded = self._read_postgis(_AGEB_QUERY, {"cvegeos": requested})
        loaded["cvegeo"] = loaded["cvegeo"].astype(str)

        duplicate_rows = loaded.loc[loaded["cvegeo"].duplicated(), "cvegeo"].tolist()
        if duplicate_rows:
            message = f"Database returned duplicate cvegeo values: {duplicate_rows}"
            raise RuntimeError(message)

        found = set(loaded["cvegeo"])
        missing = [cvegeo for cvegeo in requested if cvegeo not in found]
        if missing:
            message = f"Unknown cvegeo values: {missing}"
            raise ValueError(message)

        ordered = loaded.set_index("cvegeo").loc[requested, ["geometry"]].copy()
        ordered.index.name = "cvegeo"
        return gpd.GeoDataFrame(
            ordered,
            geometry="geometry",
            crs=engine.WANTED_CRS,
        )

    def load_mesh(self, context: BaseGeometry) -> gpd.GeoDataFrame:
        """Load national level-9 cells intersecting a projected context."""
        return self._read_postgis(_MESH_QUERY, {"context_wkt": context.wkt})

    def load_census(
        self,
        context: BaseGeometry,
        columns: Sequence[str],
    ) -> gpd.GeoDataFrame:
        """Load required 2020 census AGEB counts within a projected context."""
        requested = tuple(dict.fromkeys(columns))
        unknown = set(requested).difference(CENSUS_COLUMNS)
        if unknown:
            message = f"Unsupported census columns: {sorted(unknown)}"
            raise ValueError(message)
        loaded = self._read_postgis(_CENSUS_QUERY, {"context_wkt": context.wkt})
        return loaded[[*requested, "geometry"]]

    def load_denue(
        self,
        context: BaseGeometry,
        year: int,
        month: int,
        scian_patterns: Sequence[str],
    ) -> gpd.GeoDataFrame:
        """Load a supported DENUE snapshot, filtered to relevant SCIAN codes."""
        try:
            query = _DENUE_QUERIES[(year, month)]
        except KeyError as error:
            message = f"DENUE snapshot is not available for {year}-{month:02d}"
            raise ValueError(message) from error
        pattern = "|".join(f"(?:{item})" for item in scian_patterns)
        parameters = {"context_wkt": context.wkt, "scian_pattern": pattern}
        return self._read_postgis(query, parameters)

    @property
    def osm_index(self) -> Path:
        if self._osm_index is None:
            self._osm_index = local_osm.prepare_index()
        return self._osm_index

    def load_drive_network(self, context: BaseGeometry) -> engine.RoutingNetwork:
        """Load and prepare a directed OSM driving network."""
        cache_path = self._network_cache_path(context)
        if (
            cache_path is not None
            and cache_path.exists()
            and not self._refresh_network_cache
        ):
            try:
                arrays = _load_network_arrays(cache_path)
            except (OSError, ValueError, KeyError):
                corrupt = cache_path.with_suffix(f".corrupt-{os.getpid()}.npz")
                cache_path.replace(corrupt)
            else:
                return engine.build_drive_network_from_arrays(*arrays)

        polygon = _to_wgs84(context)
        graph = local_osm.drive_graph(self.osm_index, polygon)
        graph = ox.add_edge_speeds(graph, fallback=OSM_SPEED_FALLBACK_KPH)
        graph = ox.add_edge_travel_times(graph)
        graph = ox.project_graph(graph, to_crs=engine.WANTED_CRS)
        arrays = _compact_graph_arrays(graph)
        if cache_path is not None:
            _save_network_arrays(cache_path, arrays)
        del graph
        gc.collect()
        return engine.build_drive_network_from_arrays(*arrays)

    def _network_cache_path(self, context: BaseGeometry) -> Path | None:
        if self._network_cache_dir is None:
            return None
        normalized = shapely.normalize(context)
        settings = {
            "cache_version": NETWORK_CACHE_VERSION,
            "max_edge_length_meters": MAX_NETWORK_EDGE_LENGTH_METERS,
            "network_type": "drive",
            "osm_snapshot": self.osm_index.stem,
            "osmnx_version": ox.__version__,
            "retain_all": RETAIN_ALL_NETWORK_COMPONENTS,
            "speed_fallback_kph": OSM_SPEED_FALLBACK_KPH,
            "useful_tags_node": ox.settings.useful_tags_node,
            "useful_tags_way": ox.settings.useful_tags_way,
            "wanted_crs": engine.WANTED_CRS,
        }
        digest = hashlib.sha256()
        digest.update(normalized.wkb)
        digest.update(json.dumps(settings, sort_keys=True).encode())
        return self._network_cache_dir / f"{digest.hexdigest()}.npz"

    def load_parks(self, context: BaseGeometry) -> gpd.GeoDataFrame:
        """Read intersecting full park geometries from the local extract."""
        geometries = local_osm.park_geometries(self.osm_index, _to_wgs84(context))
        projected = gpd.GeoDataFrame(geometry=geometries, crs=4326).to_crs(
            engine.WANTED_CRS
        )
        projected["area"] = projected.geometry.area.astype(float)
        return projected[["area", "geometry"]].reset_index(drop=True)

    def _read_postgis(
        self,
        query: str,
        parameters: Mapping[str, object],
    ) -> gpd.GeoDataFrame:
        with self._database.connect() as connection:
            result = gpd.read_postgis(
                query,
                connection,
                geom_col="geometry",
                crs=engine.WANTED_CRS,
                params=cast("Mapping[str, str]", parameters),
            )
        return gpd.GeoDataFrame(result, geometry="geometry", crs=engine.WANTED_CRS)


def validate_cvegeos(values: object) -> list[str]:
    """Validate and normalize a nonempty list of unique CVEGEO strings."""
    if not isinstance(values, list) or not values:
        message = "cvegeos must be a nonempty list"
        raise TypeError(message)
    if any(not isinstance(value, str) for value in values):
        message = "cvegeo values must be strings"
        raise TypeError(message)
    normalized = [value.strip() for value in values]
    if any(not value for value in normalized):
        message = "cvegeo values must be nonempty"
        raise ValueError(message)
    if len(normalized) != len(set(normalized)):
        message = "cvegeos cannot contain duplicate values"
        raise ValueError(message)
    return normalized


def empty_parks() -> gpd.GeoDataFrame:
    """Return an empty standardized parks frame."""
    return gpd.GeoDataFrame(
        {"area": []},
        geometry=gpd.GeoSeries([], crs=engine.WANTED_CRS),
        crs=engine.WANTED_CRS,
    )


def _to_wgs84(context: BaseGeometry) -> Polygon | MultiPolygon:
    geometry = gpd.GeoSeries([context], crs=engine.WANTED_CRS).to_crs(4326).iloc[0]
    return cast("Polygon | MultiPolygon", geometry)


def _compact_graph_arrays(
    graph: nx.MultiDiGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Densify a projected OSMnx graph into compact routing arrays."""
    original_ids, original_x, original_y = _copy_original_nodes(graph)
    groups, edge_count = _collect_densification_groups(graph)
    node_ids, node_x, node_y = _create_densified_nodes(
        original_ids,
        original_x,
        original_y,
        groups,
    )
    edge_from, edge_to, travel_time = _create_densified_edges(
        graph,
        groups,
        edge_count,
    )
    LOGGER.info(
        "Densified drive network from %d nodes/%d edges to %d nodes/%d edges",
        len(original_ids),
        len(graph.edges),
        len(node_ids),
        len(edge_from),
    )
    return node_ids, node_x, node_y, edge_from, edge_to, travel_time


def _copy_original_nodes(
    graph: nx.MultiDiGraph,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    graph_nodes = graph.nodes
    original_node_count = len(graph_nodes)
    original_ids = np.empty(original_node_count, dtype=np.int64)
    original_x = np.empty(original_node_count, dtype=np.float64)
    original_y = np.empty(original_node_count, dtype=np.float64)
    for position, (node_id, attributes) in enumerate(graph_nodes(data=True)):
        original_ids[position] = node_id
        original_x[position] = attributes["x"]
        original_y[position] = attributes["y"]
    return original_ids, original_x, original_y


def _collect_densification_groups(
    graph: nx.MultiDiGraph,
) -> tuple[dict[_PhysicalEdgeKey, _DensifiedEdgeGroup], int]:
    groups: dict[_PhysicalEdgeKey, _DensifiedEdgeGroup] = {}
    edge_count = 0
    for source, target, edge_key, attributes in graph.edges(keys=True, data=True):
        edge = _edge_densification(
            graph,
            source,
            target,
            edge_key,
            attributes,
        )
        edge_count += edge.segment_count
        if edge.segment_count > 1 and edge.group_key not in groups:
            groups[edge.group_key] = _DensifiedEdgeGroup(
                geometry=edge.canonical_geometry,
                segment_count=edge.segment_count,
            )
    return groups, edge_count


def _create_densified_nodes(
    original_ids: np.ndarray,
    original_x: np.ndarray,
    original_y: np.ndarray,
    groups: dict[_PhysicalEdgeKey, _DensifiedEdgeGroup],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    original_node_count = len(original_ids)
    synthetic_node_count = sum(group.segment_count - 1 for group in groups.values())
    node_ids = np.empty(original_node_count + synthetic_node_count, dtype=np.int64)
    node_x = np.empty_like(node_ids, dtype=np.float64)
    node_y = np.empty_like(node_ids, dtype=np.float64)
    node_ids[:original_node_count] = original_ids
    node_x[:original_node_count] = original_x
    node_y[:original_node_count] = original_y
    next_node_id = _first_synthetic_node_id(original_ids, synthetic_node_count)
    node_position = original_node_count
    for group_key in sorted(groups):
        group = groups[group_key]
        count = group.segment_count - 1
        group.node_ids = np.arange(
            next_node_id,
            next_node_id + count,
            dtype=np.int64,
        )
        distances = group.geometry.length * (
            np.arange(1, group.segment_count, dtype=np.float64) / group.segment_count
        )
        points = shapely.line_interpolate_point(group.geometry, distances)
        node_ids[node_position : node_position + count] = group.node_ids
        node_x[node_position : node_position + count] = shapely.get_x(points)
        node_y[node_position : node_position + count] = shapely.get_y(points)
        node_position += count
        next_node_id += count
    return node_ids, node_x, node_y


def _create_densified_edges(
    graph: nx.MultiDiGraph,
    groups: dict[_PhysicalEdgeKey, _DensifiedEdgeGroup],
    edge_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_from = np.empty(edge_count, dtype=np.int64)
    edge_to = np.empty(edge_count, dtype=np.int64)
    travel_time = np.empty(edge_count, dtype=np.float64)
    edge_position = 0
    for source, target, edge_key, attributes in graph.edges(keys=True, data=True):
        edge = _edge_densification(
            graph,
            source,
            target,
            edge_key,
            attributes,
        )
        count = edge.segment_count
        if count == 1:
            edge_from[edge_position] = source
            edge_to[edge_position] = target
            travel_time[edge_position] = attributes[engine.EDGE_WEIGHT]
        else:
            sources, targets, times = _densified_edge_values(
                source,
                target,
                float(attributes[engine.EDGE_WEIGHT]),
                edge,
                groups[edge.group_key],
            )
            edge_from[edge_position : edge_position + count] = sources
            edge_to[edge_position : edge_position + count] = targets
            travel_time[edge_position : edge_position + count] = times
        edge_position += count
    return edge_from, edge_to, travel_time


def _densified_edge_values(
    source: int,
    target: int,
    total_time: float,
    edge: _EdgeDensification,
    group: _DensifiedEdgeGroup,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    synthetic_ids = group.node_ids
    if synthetic_ids is None:
        message = "Densified edge group has no synthetic nodes"
        raise RuntimeError(message)
    if not edge.follows_canonical_geometry:
        synthetic_ids = synthetic_ids[::-1]
    chain = np.concatenate(
        (
            np.asarray([source], dtype=np.int64),
            synthetic_ids,
            np.asarray([target], dtype=np.int64),
        ),
    )
    segment_time = total_time / edge.segment_count
    times = np.full(edge.segment_count, segment_time, dtype=np.float64)
    times[-1] = total_time - segment_time * (edge.segment_count - 1)
    return chain[:-1], chain[1:], times


type _PhysicalEdgeKey = tuple[int, int, tuple[str, ...], bytes, str]


@dataclass(slots=True)
class _DensifiedEdgeGroup:
    geometry: LineString
    segment_count: int
    node_ids: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class _EdgeDensification:
    group_key: _PhysicalEdgeKey
    canonical_geometry: LineString
    follows_canonical_geometry: bool
    segment_count: int


def _edge_densification(
    graph: nx.MultiDiGraph,
    source: int,
    target: int,
    edge_key: object,
    attributes: Mapping[str, object],
) -> _EdgeDensification:
    geometry = _oriented_edge_geometry(graph, source, target, attributes)
    if source < target:
        canonical = geometry
        follows_canonical = True
        self_loop_key = ""
    elif source > target:
        canonical = shapely.reverse(geometry)
        follows_canonical = False
        self_loop_key = ""
    else:
        canonical = geometry
        follows_canonical = True
        self_loop_key = str(edge_key)
    segment_count = max(
        1,
        math.ceil(geometry.length / MAX_NETWORK_EDGE_LENGTH_METERS),
    )
    osmid = attributes.get("osmid")
    osmids = osmid if isinstance(osmid, list) else [osmid]
    osmid_key = tuple(sorted(str(value) for value in osmids if value is not None))
    group_key = (
        min(source, target),
        max(source, target),
        osmid_key,
        hashlib.sha256(canonical.wkb).digest(),
        self_loop_key,
    )
    return _EdgeDensification(
        group_key=group_key,
        canonical_geometry=canonical,
        follows_canonical_geometry=follows_canonical,
        segment_count=segment_count,
    )


def _oriented_edge_geometry(
    graph: nx.MultiDiGraph,
    source: int,
    target: int,
    attributes: Mapping[str, object],
) -> LineString:
    source_xy = (float(graph.nodes[source]["x"]), float(graph.nodes[source]["y"]))
    target_xy = (float(graph.nodes[target]["x"]), float(graph.nodes[target]["y"]))
    value = attributes.get("geometry")
    geometry = LineString((source_xy, target_xy)) if value is None else value
    if not isinstance(geometry, LineString) or geometry.is_empty:
        message = "Drive-network edge geometry must be a nonempty LineString"
        raise ValueError(message)
    coordinates = np.asarray(geometry.coords, dtype=np.float64)
    if not np.isfinite(coordinates).all() or not math.isfinite(geometry.length):
        message = "Drive-network edge geometry must contain finite coordinates"
        raise ValueError(message)
    forward_distance = math.dist(coordinates[0], source_xy) + math.dist(
        coordinates[-1], target_xy
    )
    reverse_distance = math.dist(coordinates[-1], source_xy) + math.dist(
        coordinates[0], target_xy
    )
    if reverse_distance < forward_distance:
        geometry = shapely.reverse(geometry)
    return _complete_edge_geometry(geometry, source_xy, target_xy)


def _complete_edge_geometry(
    geometry: LineString,
    source_xy: tuple[float, float],
    target_xy: tuple[float, float],
) -> LineString:
    coordinates = np.asarray(geometry.coords, dtype=np.float64)
    if not np.allclose(coordinates[0], source_xy, rtol=0, atol=1e-6):
        coordinates = np.vstack((source_xy, coordinates))
    else:
        coordinates[0] = source_xy
    if not np.allclose(coordinates[-1], target_xy, rtol=0, atol=1e-6):
        coordinates = np.vstack((coordinates, target_xy))
    else:
        coordinates[-1] = target_xy
    return LineString(coordinates)


def _first_synthetic_node_id(node_ids: np.ndarray, count: int) -> int:
    maximum = int(node_ids.max(initial=-1))
    integer_limit = np.iinfo(np.int64).max
    if count > integer_limit - maximum:
        message = "Drive network has no available synthetic int64 node identifiers"
        raise OverflowError(message)
    return maximum + 1


def _load_network_arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as cached:
        node_ids = cached["node_ids"].copy()
        node_x = cached["node_x"].copy()
        node_y = cached["node_y"].copy()
        edge_from = cached["edge_from"].copy()
        edge_to = cached["edge_to"].copy()
        travel_time = cached["travel_time"].copy()
    return node_ids, node_x, node_y, edge_from, edge_to, travel_time


def _save_network_arrays(
    path: Path,
    arrays: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}-",
        suffix=".npz",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
        np.savez(
            temporary,
            node_ids=arrays[0],
            node_x=arrays[1],
            node_y=arrays[2],
            edge_from=arrays[3],
            edge_to=arrays[4],
            travel_time=arrays[5],
        )
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
