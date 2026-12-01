"""Exercise the local reader with real PBF encoding and no external services."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import geopandas as gpd
import networkx as nx
import osmium.io
import osmnx as ox
import pandas as pd
import pytest
from shapely.geometry import box

from accessibility import (
    AccessibilityRequest,
    BatchExecutionConfig,
    _worker,
    calculate_accessibility_for_agebs,
    calculate_job_accessibility,
    calculate_public_transport_accessibility_for_agebs,
    execution,
    local_osm,
    transit_index,
)
from accessibility.sources import MexicoDataSources

if TYPE_CHECKING:
    from pathlib import Path

    from sqlalchemy.engine import Engine

# Two directions on way 10, reverse-only on way 11. The elevated way 12
# crosses at node 2's coordinates but uses a separate node at that position.
_NODES = """n1 x-99.003 y19
n2 x-99 y19
n3 x-98.997 y19
n4 x-99 y19.002
n5 x-99 y18.998
n6 x-99 y19
n7 x-99.002 y19.002
n8 x-99.003 y19.002
n9 x-99.002 y19.003
n10 x-99.003 y19.003
n11 x-99.0028 y19.0022
n12 x-99.0024 y19.0022
n13 x-99.0024 y19.0026
n14 x-99.0028 y19.0026
"""
_ROADS = """w10 Thighway=residential,maxspeed=30 Nn1,n2
w11 Thighway=residential,maxspeed=60,oneway=-1 Nn2,n3
w12 Thighway=primary,bridge=yes Nn5,n6,n4
w13 Thighway=residential Nn8,n1
"""
_OTHER = """w14 Thighway=service Nn2,n6
w15 Thighway=residential,access=private Nn4,n8
w20 Nn7,n8,n10,n9,n7
w21 Nn11,n12,n13,n14,n11
w22 Tleisure=park,access=customers Nn1,n2,n4,n1
r1 Ttype=multipolygon,leisure=park Mw20@outer,w21@inner
"""


def write_osm(path: Path, text: str) -> None:
    source = osmium.io.FileBuffer(text.encode(), "opl")
    with osmium.SimpleWriter(path, overwrite=True) as writer:
        for item in osmium.FileProcessor(source):
            writer.add(item)


@pytest.fixture
def snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "mexico.osm.pbf"
    write_osm(path, _NODES + _ROADS + _OTHER)
    monkeypatch.setenv("ACCESSIBILITY_OSM_PBF", str(path))
    monkeypatch.setattr(
        "requests.sessions.Session.request",
        Mock(side_effect=AssertionError("Unexpected HTTP request")),
    )
    return path


def test_routing_matches_osmnx_local_reference(snapshot: Path, tmp_path: Path) -> None:
    index = local_osm.prepare_index(snapshot.parent)
    reference = tmp_path / "roads.osm"
    write_osm(reference, _NODES + _ROADS)
    expected = ox.graph_from_xml(reference)
    # The requested polygon cuts through the road to node 3. The adjacent
    # outside node must survive truncation in both implementations.
    polygon = box(-99.004, 18.997, -98.998, 19.004)
    expected = ox.truncate.truncate_graph_polygon(
        expected, polygon, truncate_by_edge=True
    )
    actual = local_osm.drive_graph(index, polygon)
    assert set(actual.edges) == set(expected.edges)
    assert 6 not in actual
    assert 3 in actual
    assert nx.has_path(actual, 3, 8)
    assert not nx.has_path(actual, 8, 3)
    times = []
    for graph in (expected, actual):
        weighted = ox.add_edge_travel_times(ox.add_edge_speeds(graph, fallback=30))
        times.append(nx.shortest_path_length(weighted, 3, 8, weight="travel_time"))
    assert times[0] == pytest.approx(times[1])


def test_full_park_geometry_and_access_filter(snapshot: Path) -> None:
    index = local_osm.prepare_index(snapshot.parent)
    source = MexicoDataSources(cast("Engine", object()), osm_index=index)
    area = gpd.GeoSeries([box(-99.004, 18.997, -98.997, 19.0021)], crs=4326).to_crs(
        6372
    )
    parks = source.load_parks(area.iloc[0])
    assert len(parks) == 1
    polygon = parks.geometry.iloc[0].geoms[0]
    assert len(polygon.interiors) == 1
    assert parks["area"].iloc[0] == pytest.approx(polygon.area)
    assert polygon.area > polygon.intersection(area.iloc[0]).area
    assert local_osm.park_geometries(index, box(0, 0, 1, 1)) == []


def test_snapshot_identity_and_atomic_recovery(snapshot: Path) -> None:
    index = local_osm.prepare_index(snapshot.parent)
    original = index.stat()
    assert local_osm.prepare_index(snapshot.parent).stat() == original
    snapshot.write_bytes(b"invalid PBF")
    with pytest.raises(RuntimeError):
        local_osm.prepare_index(snapshot.parent)
    assert list(index.parent.glob("*.sqlite")) == [index]
    write_osm(snapshot, _NODES + _ROADS)
    replacement = local_osm.prepare_index(snapshot.parent)
    assert replacement != index
    assert local_osm.park_geometries(replacement, box(-100, 18, -98, 20)) == []


def test_unreadable_extract_names_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ACCESSIBILITY_OSM_PBF", str(tmp_path / "missing.pbf"))
    with pytest.raises(OSError, match=r"missing.pbf.*ACCESSIBILITY_OSM_PBF"):
        local_osm.prepare_index(tmp_path)


def test_polygon_and_resumable_worker_use_snapshot(
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = snapshot.parent / "work"
    monkeypatch.chdir(snapshot.parent)
    codes = ["b", "a"]
    polygons = gpd.GeoDataFrame(
        geometry=[box(-99.003, 19, -99.002, 19.001), box(-99.002, 19, -99.001, 19.001)],
        index=pd.Index(codes, name="cvegeo"),
        crs=4326,
    ).to_crs(6372)
    jobs = gpd.GeoDataFrame(
        {"codigo_act": ["461110"], "num_workers": [10.0]},
        geometry=polygons.geometry.centroid.iloc[:1].values,
        crs=6372,
    )
    mock_db = Mock()
    monkeypatch.setattr(
        MexicoDataSources,
        "from_environment",
        lambda **kwargs: MexicoDataSources(mock_db, **kwargs),
    )
    monkeypatch.setattr(
        MexicoDataSources,
        "load_agebs",
        lambda _self, requested: polygons.loc[requested],
    )
    monkeypatch.setattr(MexicoDataSources, "load_denue", lambda *_args: jobs)
    monkeypatch.setattr(
        MexicoDataSources, "load_mesh", lambda *_args: polygons.assign(codigo=codes)
    )
    monkeypatch.setattr(
        MexicoDataSources, "load_census", lambda *_args: polygons.assign(pobtot=100)
    )
    polygon_result = calculate_job_accessibility(
        polygons, year=2025, month=5, job_sector=["all"]
    )
    calls = []

    def run_worker(path: Path, _config: BatchExecutionConfig) -> tuple[bool, int, int]:
        calls.append(path)
        monkeypatch.setattr(sys, "argv", ["worker", str(path)])
        _worker.main()
        return False, 0, 0

    monkeypatch.setattr(execution, "_run_worker", run_worker)
    write_osm(
        snapshot, _NODES.replace("n1 x", "n1 Thighway=bus_stop x") + _ROADS + _OTHER
    )
    request = AccessibilityRequest(
        2025, 5, ["all"], ["public_parks"], include_public_transport=True
    )
    config = BatchExecutionConfig(work_dir=work_dir)
    result = calculate_accessibility_for_agebs(codes, request, execution=config)
    pd.testing.assert_frame_equal(result[polygon_result.columns], polygon_result)
    assert result.iloc[:, 1].gt(0).all()
    reused = calculate_accessibility_for_agebs(codes, request, execution=config)
    pd.testing.assert_frame_equal(result, reused)
    assert len(calls) == 1

    write_osm(snapshot, _NODES + _ROADS)
    updated = calculate_accessibility_for_agebs(codes, request, execution=config)
    assert len(calls) == 2
    assert result[transit_index.COLUMN].tolist() == [100.0, 100.0]
    assert updated[transit_index.COLUMN].eq(0).all()

    # The first stop lies outside the second reporting area.
    write_osm(
        snapshot, _NODES.replace("n1 x", "n1 Thighway=bus_stop x") + _ROADS + _OTHER
    )
    for code in codes:
        individual = calculate_public_transport_accessibility_for_agebs(
            [code], execution=config
        )
        assert individual[transit_index.COLUMN].tolist() == [
            result.loc[code, transit_index.COLUMN]
        ]
    assert updated.iloc[:, 1].eq(0).all()
    assert len(list((work_dir / "networks").glob("*.npz"))) == 2
