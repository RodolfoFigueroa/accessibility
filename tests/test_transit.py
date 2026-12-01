"""Local transit indexing, network coverage and population percentages."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from typing import TYPE_CHECKING
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point, box

from accessibility import (
    BatchExecutionConfig,
    calculate_public_transport_accessibility,
    calculate_public_transport_accessibility_for_agebs,
    execution,
    transit,
    transit_index,
)
from tests.test_local_osm import write_osm

if TYPE_CHECKING:
    from pathlib import Path


def test_inclusive_budget_and_connectors() -> None:
    lines = [LineString([(0, 0), (1200, 0)])]
    origins = shapely.points([[50, 50], [49.99, 50], [700, 100], [700, 101], [800, 0]])
    stops = shapely.points([[750, 50], [750, 50]])
    result = transit.reachable_origins(lines, [(1, 2, 1)], origins, stops)
    assert result.tolist() == [True, False, True, False, False]


def test_crossings_and_detours() -> None:
    lines = [
        LineString(coords)
        for coords in [
            [(0, 0), (0, 600)],
            [(0, 600), (10, 600)],
            [(10, 600), (10, 0)],
            [(-20, 5), (20, 5)],
        ]
    ]
    topology = [(1, 2, 0), (2, 3, 0), (3, 4, 0), (5, 6, 0)]
    covered = transit.reachable_origins(
        lines,
        topology,
        shapely.points([[0, 0], [0, 550], [-10, 5]]),
        shapely.points([[10, 0]]),
    )
    assert covered.tolist() == [False, True, False]


def test_passenger_stops_and_entrance_priority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "extract.osm.pbf"
    write_osm(
        path,
        """n1 Tentrance=main x-99 y19
n2 x-98.99 y19
n3 x-98.99 y19.01
n4 x-99 y19.01
n5 Tbus=yes,public_transport=platform x-98.995 y19.005
n6 Trailway=station x-98.98 y19
n7 Trailway=station x-98.97 y19
n8 Trailway=station,passenger=no x-98.96 y19
n9 Thighway=bus_stop,disused=yes x-98.95 y19
n10 Thighway=bus_stop x-98.94 y19
n11 x-98.93 y19
n12 Tpublic_transport=platform,passenger=yes,ferry=yes x-98.92 y19
w1 Thighway=footway Nn1,n10
w2 Nn1,n2,n3,n4,n1
r1 Ttype=multipolygon,amenity=bus_station Mw2@outer
r2 Ttype=route,route=train Mn7@stop,n8@stop,n11@stop
""",
    )
    monkeypatch.setenv("ACCESSIBILITY_OSM_PBF", str(path))
    index = transit_index.prepare_index(tmp_path)
    with closing(sqlite3.connect(index)) as db:
        points = set(db.execute("SELECT x,y FROM stops"))
        assert points == {(-99, 19), (-98.97, 19), (-98.94, 19), (-98.93, 19)}
        assert db.execute("SELECT id FROM ways").fetchall() == [(1,)]


def test_population_intersections_and_zero_denominator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cells = gpd.GeoDataFrame(
        geometry=[box(0, 0, 500, 10), box(500, 0, 2100, 10), box(2100, 0, 2200, 10)],
        crs=6372,
    )
    # Population 100 in the western half of cell 1, and 25 in its eastern half.
    census = gpd.GeoDataFrame(
        {"pobtot": [100, 25, 75, 0]},
        geometry=[box(0, 0, 250, 10), box(250, 0, 500, 10), *cells.geometry.iloc[1:]],
        crs=6372,
    )
    source = Mock()
    source.load_mesh.return_value = cells
    source.load_census.return_value = census
    monkeypatch.setattr(
        "accessibility.metrics.MexicoDataSources.from_environment", lambda: source
    )
    monkeypatch.setattr(transit_index, "prepare_index", lambda: tmp_path)
    monkeypatch.setattr(
        transit,
        "_walking_data",
        lambda *_: (
            [LineString([(0, 5), (2200, 5)])],
            [(1, 2, 0)],
            np.array([Point(0, 5)]),
        ),
    )
    targets = gpd.GeoDataFrame(
        geometry=[box(250, 0, 2100, 10), *cells.geometry],
        index=["mixed", "west", "east", "empty"],
        crs=6372,
    )
    result = calculate_public_transport_accessibility(targets)
    assert result.iloc[:3, 0].tolist() == [25, 100, 0]
    assert result.iloc[:, 0].isna().iloc[3]
    source.load_drive_network.assert_not_called()
    source.load_denue.assert_not_called()


def test_transit_checkpoint_preserves_undefined_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codes = ["second", "first"]
    source = Mock()
    source.load_agebs.return_value = gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)], index=codes, crs=6372
    )
    monkeypatch.setattr(execution.MexicoDataSources, "from_environment", lambda: source)
    monkeypatch.setattr(
        transit_index, "prepare_index", lambda _: tmp_path / "transit.sqlite"
    )

    def frame(*_args: object) -> list[pd.DataFrame]:
        return [pd.DataFrame({transit_index.COLUMN: [np.nan, 0.0]}, index=codes[::-1])]

    monkeypatch.setattr(execution, "execute_batch_queue", frame)
    result = calculate_public_transport_accessibility_for_agebs(
        codes, execution=BatchExecutionConfig(work_dir=tmp_path)
    )
    assert result.index.tolist() == codes
    assert result.iloc[0, 0] == 0
    assert result.iloc[:, 0].isna().iloc[1]
    monkeypatch.setattr(execution, "execute_batch_queue", lambda *_: [result.iloc[:1]])
    with pytest.raises(RuntimeError, match="every requested AGEB"):
        calculate_public_transport_accessibility_for_agebs(codes)
