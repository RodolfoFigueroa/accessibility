"""Tests for concrete ephemeral source configuration."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import networkx as nx
import numpy as np
import pytest
from shapely.geometry import LineString, box

from accessibility import sources
from accessibility.sources import DENUE_TABLES, REQUIRED_ENVIRONMENT, MexicoDataSources

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from sqlalchemy.engine import Engine

    type NetworkArrays = tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]


class StubSources(MexicoDataSources):
    """Database-free source that records PostGIS query inputs."""

    def __init__(self, result: gpd.GeoDataFrame) -> None:
        super().__init__(cast("Engine", object()))
        self.result = result
        self.query: str | None = None
        self.parameters: Mapping[str, object] | None = None

    def _read_postgis(
        self,
        query: str,
        parameters: Mapping[str, object],
    ) -> gpd.GeoDataFrame:
        self.query = query
        self.parameters = parameters
        return self.result.copy()


def test_supported_denue_tables_match_available_database_snapshots() -> None:
    assert DENUE_TABLES == {
        (2020, 11): "denue_2020_11",
        (2021, 11): "denue_2021_11",
        (2022, 11): "denue_2022_11",
        (2023, 11): "denue_2023_11",
        (2024, 11): "denue_2024_11",
        (2025, 5): "denue_2025_05",
    }


def test_missing_environment_is_reported_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in REQUIRED_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="POSTGRES_USER") as captured:
        MexicoDataSources.from_environment()
    assert "PASSWORD=" not in str(captured.value)


def test_noninteger_port_fails_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in REQUIRED_ENVIRONMENT:
        monkeypatch.setenv(name, "configured")
    monkeypatch.setenv("POSTGRES_PORT", "not-a-port")
    with pytest.raises(RuntimeError, match="must be an integer"):
        MexicoDataSources.from_environment()


def test_environment_file_is_not_loaded_implicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in REQUIRED_ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    assert os.getenv("POSTGRES_HOST") is None


def ageb_rows(cvegeos: list[str]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"cvegeo": cvegeos},
        geometry=[box(index, 0, index + 1, 1) for index in range(len(cvegeos))],
        crs=6372,
    )


def test_load_agebs_uses_parameters_and_restores_requested_order() -> None:
    source = StubSources(ageb_rows(["190390001018A", "010010001001A"]))
    requested = ["010010001001A", "190390001018A"]
    result = source.load_agebs(requested)
    assert result.index.tolist() == requested
    assert result.index.name == "cvegeo"
    assert result.crs is not None
    assert result.crs.to_epsg() == 6372
    assert source.query is not None
    assert "ANY(%(cvegeos)s)" in source.query
    assert source.parameters == {"cvegeos": requested}


def test_load_agebs_reports_every_unknown_code() -> None:
    source = StubSources(ageb_rows(["010010001001A"]))
    with pytest.raises(ValueError, match=r"190390001018A.*1903900010194"):
        source.load_agebs(
            ["010010001001A", "190390001018A", "1903900010194"],
        )


def test_load_agebs_rejects_duplicate_database_rows() -> None:
    source = StubSources(ageb_rows(["190390001018A", "190390001018A"]))
    with pytest.raises(RuntimeError, match="Database returned duplicate"):
        source.load_agebs(["190390001018A"])


def test_load_census_uses_materialized_ageb_table() -> None:
    source = StubSources(
        gpd.GeoDataFrame(
            {"pobtot": [10]},
            geometry=[box(0, 0, 1, 1)],
            crs=6372,
        )
    )
    result = source.load_census(box(0, 0, 1, 1), ("pobtot",))
    assert result.columns.tolist() == ["pobtot", "geometry"]
    assert source.query is not None
    assert "FROM public.census_2020_ageb" in source.query


@pytest.mark.parametrize(("year", "month"), DENUE_TABLES)
def test_denue_queries_cast_numeric_activity_codes_to_text(
    year: int,
    month: int,
) -> None:
    source = StubSources(
        gpd.GeoDataFrame(
            {"codigo_act": [], "per_ocu": []},
            geometry=gpd.GeoSeries([], crs=6372),
            crs=6372,
        ),
    )
    source.load_denue(box(0, 0, 1, 1), year, month, [r"^23\d{4}"])
    assert source.query is not None
    assert "codigo_act::text ~ %(scian_pattern)s" in source.query


def test_drive_network_cache_skips_osmnx_reconstruction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=100.0, y=0.0)
    graph.add_edge(1, 2, travel_time=10.0)
    graph.add_edge(2, 1, travel_time=10.0)
    builds = 0

    def build(*_args: object, **_kwargs: object) -> nx.MultiDiGraph:
        nonlocal builds
        builds += 1
        return graph.copy()

    monkeypatch.setattr("accessibility.sources.local_osm.drive_graph", build)
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_speeds",
        lambda value, **_kwargs: value,
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_travel_times",
        lambda value: value,
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.project_graph",
        lambda value, **_kwargs: value,
    )
    source = MexicoDataSources(
        cast("Engine", object()),
        osm_index=tmp_path / "snapshot.sqlite",
        network_cache_dir=tmp_path,
    )
    source.load_drive_network(box(0, 0, 1, 1))
    source.load_drive_network(box(0, 0, 1, 1))
    assert builds == 1
    assert len(list(tmp_path.glob("*.npz"))) == 1


def compact_graph_arrays(
    graph: nx.MultiDiGraph,
    monkeypatch: pytest.MonkeyPatch,
) -> NetworkArrays:
    result: NetworkArrays | None = None

    def build(*arrays: np.ndarray) -> object:
        nonlocal result
        result = cast("NetworkArrays", arrays)
        return object()

    monkeypatch.setattr(
        "accessibility.sources.local_osm.drive_graph",
        lambda *_args, **_kwargs: graph.copy(),
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_speeds", lambda value, **_kwargs: value
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_travel_times", lambda value: value
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.project_graph", lambda value, **_kwargs: value
    )
    monkeypatch.setattr(
        "accessibility.sources.engine.build_drive_network_from_arrays", build
    )
    source = MexicoDataSources(cast("Engine", object()))
    source.load_drive_network(box(0, 0, 1, 1))
    if result is None:
        message = "Drive-network arrays were not constructed"
        raise AssertionError(message)
    return result


def test_long_reciprocal_edges_share_nodes_and_preserve_travel_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=450.0, y=0.0)
    graph.add_edge(1, 2, osmid=10, travel_time=45.0)
    graph.add_edge(2, 1, osmid=10, travel_time=54.0)

    node_ids, node_x, _node_y, edge_from, edge_to, times = compact_graph_arrays(
        graph,
        monkeypatch,
    )

    assert node_ids.tolist() == [1, 2, 3, 4]
    assert node_x.tolist() == [0.0, 450.0, 150.0, 300.0]
    assert list(zip(edge_from, edge_to, strict=True)) == [
        (1, 3),
        (3, 4),
        (4, 2),
        (2, 4),
        (4, 3),
        (3, 1),
    ]
    assert times[:3].sum() == pytest.approx(45.0)
    assert times[3:].sum() == pytest.approx(54.0)


def test_curved_edge_is_densified_by_geometry_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=100.0, y=0.0)
    graph.add_edge(
        1,
        2,
        osmid=20,
        travel_time=50.0,
        geometry=LineString([(0, 0), (0, 200), (100, 200), (100, 0)]),
    )

    node_ids, _node_x, _node_y, edge_from, _edge_to, times = compact_graph_arrays(
        graph, monkeypatch
    )

    assert len(node_ids) == 4
    assert len(edge_from) == 3
    assert times.sum() == pytest.approx(50.0)


def test_edge_geometry_is_completed_with_its_graph_node_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=0.0, y=500.0)
    graph.add_edge(
        1,
        2,
        osmid=20,
        travel_time=50.0,
        geometry=LineString([(0, 100), (0, 400)]),
    )

    node_ids, node_x, node_y, edge_from, edge_to, times = compact_graph_arrays(
        graph,
        monkeypatch,
    )

    positions = dict(zip(node_ids, zip(node_x, node_y, strict=True), strict=True))
    segment_lengths = [
        np.hypot(
            positions[target][0] - positions[source][0],
            positions[target][1] - positions[source][1],
        )
        for source, target in zip(edge_from, edge_to, strict=True)
    ]
    assert max(segment_lengths) <= sources.MAX_NETWORK_EDGE_LENGTH_METERS
    assert times.sum() == pytest.approx(50.0)


def test_self_loop_densification_preserves_geometry_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_edge(
        1,
        1,
        osmid=20,
        travel_time=60.0,
        geometry=LineString([(0, 0), (300, 0), (300, 300), (0, 0)]),
    )

    node_ids, node_x, node_y, edge_from, edge_to, times = compact_graph_arrays(
        graph,
        monkeypatch,
    )

    positions = dict(zip(node_ids, zip(node_x, node_y, strict=True), strict=True))
    segment_lengths = [
        np.hypot(
            positions[target][0] - positions[source][0],
            positions[target][1] - positions[source][1],
        )
        for source, target in zip(edge_from, edge_to, strict=True)
    ]
    assert max(segment_lengths) <= sources.MAX_NETWORK_EDGE_LENGTH_METERS
    assert edge_from[0] == 1
    assert edge_to[-1] == 1
    assert times.sum() == pytest.approx(60.0)


def test_distinct_parallel_directions_do_not_share_synthetic_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=450.0, y=0.0)
    graph.add_edge(1, 2, osmid=10, travel_time=45.0)
    graph.add_edge(2, 1, osmid=11, travel_time=45.0)

    node_ids, _node_x, _node_y, edge_from, edge_to, _times = compact_graph_arrays(
        graph,
        monkeypatch,
    )

    assert len(node_ids) == 6
    forward_nodes = set(edge_from[:3]) | set(edge_to[:3])
    reverse_nodes = set(edge_from[3:]) | set(edge_to[3:])
    assert forward_nodes.intersection(reverse_nodes) == {1, 2}


def test_synthetic_node_ids_are_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = nx.MultiDiGraph(crs=6372)
    second = nx.MultiDiGraph(crs=6372)
    for graph in (first, second):
        graph.add_node(10, x=0.0, y=0.0)
        graph.add_node(20, x=500.0, y=0.0)
        graph.add_node(30, x=0.0, y=500.0)
    first.add_edge(10, 20, osmid=20, travel_time=50.0)
    first.add_edge(10, 30, osmid=10, travel_time=50.0)
    second.add_edge(10, 30, osmid=10, travel_time=50.0)
    second.add_edge(10, 20, osmid=20, travel_time=50.0)

    first_arrays = compact_graph_arrays(first, monkeypatch)
    second_arrays = compact_graph_arrays(second, monkeypatch)

    first_nodes = dict(
        zip(
            zip(first_arrays[1], first_arrays[2], strict=True),
            first_arrays[0],
            strict=True,
        ),
    )
    second_nodes = dict(
        zip(
            zip(second_arrays[1], second_arrays[2], strict=True),
            second_arrays[0],
            strict=True,
        ),
    )
    assert first_nodes == second_nodes


def test_short_edge_remains_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=200.0, y=0.0)
    graph.add_edge(1, 2, osmid=10, travel_time=20.0)

    node_ids, _node_x, _node_y, edge_from, edge_to, times = compact_graph_arrays(
        graph,
        monkeypatch,
    )

    assert node_ids.tolist() == [1, 2]
    assert edge_from.tolist() == [1]
    assert edge_to.tolist() == [2]
    assert times.tolist() == [20.0]


def test_network_cache_fingerprint_includes_densification_spacing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    graph = nx.MultiDiGraph(crs=6372)
    graph.add_node(1, x=0.0, y=0.0)
    graph.add_node(2, x=100.0, y=0.0)
    graph.add_edge(1, 2, travel_time=10.0)
    builds = 0

    def build(*_args: object, **_kwargs: object) -> nx.MultiDiGraph:
        nonlocal builds
        builds += 1
        return graph.copy()

    monkeypatch.setattr("accessibility.sources.local_osm.drive_graph", build)
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_speeds", lambda value, **_kwargs: value
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.add_edge_travel_times", lambda value: value
    )
    monkeypatch.setattr(
        "accessibility.sources.ox.project_graph", lambda value, **_kwargs: value
    )
    source = MexicoDataSources(
        cast("Engine", object()),
        osm_index=tmp_path / "snapshot.sqlite",
        network_cache_dir=tmp_path,
    )
    source.load_drive_network(box(0, 0, 1, 1))
    monkeypatch.setattr(sources, "MAX_NETWORK_EDGE_LENGTH_METERS", 100.0)
    source.load_drive_network(box(0, 0, 1, 1))

    assert builds == 2
    assert len(list(tmp_path.glob("*.npz"))) == 2
