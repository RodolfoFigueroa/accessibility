"""Tests for the polygon-level public metric contract."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from accessibility import (
    calculate_job_accessibility,
    calculate_job_accessibility_for_agebs,
    calculate_service_accessibility,
    calculate_service_accessibility_for_agebs,
    metrics,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shapely.geometry.base import BaseGeometry


class SyntheticNetwork:
    """Small directed network that records expensive route calls."""

    def __init__(self, routes: Sequence[tuple[int, int, float]]) -> None:
        self.routes = pd.DataFrame(
            routes,
            columns=["source", "destination", "travel_time"],
        )
        self.route_calls = 0

    def nodes_in_range(
        self,
        nodes: np.ndarray,
        radius: float,
        imp_name: str | None = None,
    ) -> pd.DataFrame:
        self.route_calls += 1
        assert imp_name == "travel_time"
        return self.routes.loc[
            self.routes["source"].isin(nodes) & self.routes["travel_time"].le(radius)
        ].copy()

    def get_node_ids(
        self,
        x_col: pd.Series,
        y_col: pd.Series,
        mapping_distance: float | None = None,
    ) -> pd.Series:
        del y_col
        assert mapping_distance is not None
        return pd.Series(
            np.rint(x_col.to_numpy()).astype(np.int64) + 100,
            index=x_col.index,
        )


class FakeSources:
    """Synthetic replacement for all external data access."""

    def __init__(self) -> None:
        self.network = SyntheticNetwork(
            [
                (100, 100, 0.0),
                (102, 102, 0.0),
                (100, 110, 0.0),
                (102, 110, 300.0),
            ]
        )
        self.closed = False
        self.close_calls = 0
        self.requested_agebs: list[str] | None = None
        self.network_calls = 0

    def close(self) -> None:
        self.closed = True
        self.close_calls += 1

    def load_agebs(self, cvegeos: Sequence[str]) -> gpd.GeoDataFrame:
        self.requested_agebs = list(cvegeos)
        return gpd.GeoDataFrame(
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            index=pd.Index(cvegeos, name="cvegeo"),
            crs=metrics.engine.WANTED_CRS,
        )

    def load_drive_network(self, context: BaseGeometry) -> SyntheticNetwork:
        assert context.area > 0
        self.network_calls += 1
        return self.network

    def load_denue(
        self,
        context: BaseGeometry,
        year: int,
        month: int,
        scian_patterns: Sequence[str],
    ) -> gpd.GeoDataFrame:
        assert context.area > 0
        assert (year, month) == (2025, 5)
        assert scian_patterns
        return gpd.GeoDataFrame(
            {"codigo_act": ["461110"], "per_ocu": ["0 a 5 personas"]},
            geometry=[Point(10, 0)],
            crs=metrics.engine.WANTED_CRS,
        )

    def load_mesh(self, context: BaseGeometry) -> gpd.GeoDataFrame:
        assert context.area > 0
        return gpd.GeoDataFrame(
            {"codigo": ["a", "b"]},
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs=metrics.engine.WANTED_CRS,
        )

    def load_census(
        self,
        context: BaseGeometry,
        columns: Sequence[str],
    ) -> gpd.GeoDataFrame:
        assert context.area > 0
        values = {column: [100.0, 300.0] for column in columns}
        return gpd.GeoDataFrame(
            values,
            geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
            crs=metrics.engine.WANTED_CRS,
        )

    def load_parks(self, context: BaseGeometry) -> gpd.GeoDataFrame:
        assert context.area > 0
        return metrics.empty_parks()


def query_polygons(*, duplicate_index: bool = True) -> gpd.GeoDataFrame:
    index = pd.Index([7, 7] if duplicate_index else [7, 8], name="query_id")
    return gpd.GeoDataFrame(
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        index=index,
        crs=metrics.engine.WANTED_CRS,
    )


def install_fake_sources(monkeypatch: pytest.MonkeyPatch) -> FakeSources:
    source = FakeSources()
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda: source,
    )
    return source


def test_jobs_preserve_duplicate_index_and_cartesian_column_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = install_fake_sources(monkeypatch)
    polygons = query_polygons()
    result = calculate_job_accessibility(
        polygons,
        year=2025,
        month=5,
        job_sector=["all", "commerce"],
        half_life_minutes=[5.0, 10.0],
        max_travel_time_minutes=[20.0],
        polygon_weighting=["area"],
    )
    expected_columns = [
        (
            "job_accessibility__year=2025__month=05"
            f"__job_sector={sector}__half_life_minutes={half_life}"
            "__max_travel_time_minutes=20__polygon_weighting=area"
        )
        for sector in ("all", "commerce")
        for half_life in (5, 10)
    ]
    assert result.columns.tolist() == expected_columns
    assert result.index.equals(polygons.index)
    assert result.index.name == "query_id"
    assert result.dtypes.eq("float64").all()
    assert source.network.route_calls == 1
    assert source.closed


def test_services_resolve_defaults_with_two_streaming_route_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = install_fake_sources(monkeypatch)
    result = calculate_service_accessibility(
        query_polygons(duplicate_index=False),
        year=2025,
        month=5,
        service_type=["groceries", "hospitals"],
    )
    assert result.columns.tolist() == [
        (
            "service_accessibility__year=2025__month=05"
            "__service_type=groceries__half_life_minutes=5"
            "__max_travel_time_minutes=15__polygon_weighting=area"
        ),
        (
            "service_accessibility__year=2025__month=05"
            "__service_type=hospitals__half_life_minutes=15"
            "__max_travel_time_minutes=30__polygon_weighting=area"
        ),
    ]
    assert (result.iloc[:, 0] > 0).all()
    assert (result.iloc[:, 1] == 0).all()
    assert source.network.route_calls == 2


def test_ageb_job_api_loads_codes_and_uses_cvegeo_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cvegeos = ["010010001001A", "190390001018A"]

    def execute(
        requested: list[str],
        request: metrics.AccessibilityRequest,
        **kwargs: object,
    ) -> pd.DataFrame:
        del kwargs
        assert request.job_sector == ["all"]
        assert request.service_type == []
        return pd.DataFrame(index=pd.Index(requested, name="cvegeo"))

    monkeypatch.setattr(metrics, "execute_ageb_batches", execute)
    result = calculate_job_accessibility_for_agebs(
        cvegeos,
        year=2025,
        month=5,
        job_sector=["all"],
    )
    assert result.index.tolist() == cvegeos
    assert result.index.name == "cvegeo"


def test_ageb_service_api_loads_codes_and_uses_cvegeo_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cvegeos = ["010010001001A", "190390001018A"]

    def execute(
        requested: list[str],
        request: metrics.AccessibilityRequest,
        **kwargs: object,
    ) -> pd.DataFrame:
        del kwargs
        assert request.job_sector == []
        assert request.service_type == ["groceries"]
        return pd.DataFrame(index=pd.Index(requested, name="cvegeo"))

    monkeypatch.setattr(metrics, "execute_ageb_batches", execute)
    result = calculate_service_accessibility_for_agebs(
        cvegeos,
        year=2025,
        month=5,
        service_type=["groceries"],
    )
    assert result.index.tolist() == cvegeos
    assert result.index.name == "cvegeo"


def test_combined_ageb_batch_reuses_one_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = FakeSources()
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda **_kwargs: source,
    )
    result = metrics.calculate_accessibility_for_ageb_batch(
        ["010010001001A", "190390001018A"],
        metrics.AccessibilityRequest(
            year=2025,
            month=5,
            job_sector=["all"],
            service_type=["groceries"],
        ),
        network_cache_dir=None,
        refresh_network_cache=False,
        routing_batch_size=16,
    )
    assert result.shape == (2, 2)
    assert source.network_calls == 1
    assert source.network.route_calls == 3
    assert source.closed


def test_ageb_api_closes_source_when_lookup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = install_fake_sources(monkeypatch)

    def fail_lookup(cvegeos: list[str]) -> gpd.GeoDataFrame:
        del cvegeos
        message = "Unknown cvegeo values"
        raise ValueError(message)

    monkeypatch.setattr(source, "load_agebs", fail_lookup)
    with pytest.raises(ValueError, match="Unknown cvegeo"):
        calculate_job_accessibility_for_agebs(
            ["190390001018A"],
            year=2025,
            month=5,
            job_sector=["all"],
        )
    assert source.close_calls == 1


@pytest.mark.parametrize(
    ("cvegeos", "error", "message"),
    [
        ([], TypeError, "nonempty list"),
        ([""], ValueError, "nonempty"),
        (["190390001018A", "190390001018A"], ValueError, "duplicate"),
        ([190390001018], TypeError, "strings"),
    ],
)
def test_invalid_ageb_codes_fail_before_source_creation(
    monkeypatch: pytest.MonkeyPatch,
    cvegeos: object,
    error: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda: pytest.fail("Invalid codes must not create a source"),
    )
    with pytest.raises(error, match=message):
        calculate_job_accessibility_for_agebs(
            cast("list[str]", cvegeos),
            year=2025,
            month=5,
            job_sector=["all"],
        )


def test_population_and_area_weighting_produce_distinct_polygon_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_sources(monkeypatch)
    polygons = gpd.GeoDataFrame(
        geometry=[box(0, 0, 2, 1)],
        index=pd.Index(["combined"], name="query_id"),
        crs=metrics.engine.WANTED_CRS,
    )
    result = calculate_job_accessibility(
        polygons,
        year=2025,
        month=5,
        job_sector=["all"],
        half_life_minutes=[5.0],
        max_travel_time_minutes=[20.0],
        polygon_weighting=["area", "population"],
    )
    assert result.shape == (1, 2)
    values = result.to_numpy(dtype=float)[0]
    assert values[0] > values[1]


def test_empty_input_builds_columns_without_loading_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda: pytest.fail("Empty input must not load external data"),
    )
    polygons = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries([], crs=metrics.engine.WANTED_CRS),
        index=pd.Index([], dtype="int64", name="query_id"),
        crs=metrics.engine.WANTED_CRS,
    )
    result = calculate_job_accessibility(
        polygons,
        year=2025,
        month=5,
        job_sector=["all"],
    )
    assert result.empty
    assert result.index.equals(polygons.index)
    assert len(result.columns) == 1


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("date", "not available"),
        ("sector", "duplicate"),
        ("half_life", "positive"),
        ("decay_pair", "greater"),
    ],
)
def test_invalid_parameters_fail_before_external_loading(
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    message: str,
) -> None:
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda: pytest.fail("Validation must happen before external data loading"),
    )
    with pytest.raises((TypeError, ValueError), match=message):
        _call_invalid_job_metric(case)


def _call_invalid_job_metric(case: str) -> None:
    if case == "date":
        calculate_job_accessibility(
            query_polygons(),
            year=2025,
            month=11,
            job_sector=["all"],
        )
    elif case == "sector":
        calculate_job_accessibility(
            query_polygons(),
            year=2025,
            month=5,
            job_sector=["all", "all"],
        )
    elif case == "half_life":
        calculate_job_accessibility(
            query_polygons(),
            year=2025,
            month=5,
            job_sector=["all"],
            half_life_minutes=[0.0],
        )
    else:
        calculate_job_accessibility(
            query_polygons(),
            year=2025,
            month=5,
            job_sector=["all"],
            half_life_minutes=[15.0],
            max_travel_time_minutes=[15.0],
        )


def test_polygon_geometry_validation_precedes_external_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        metrics.MexicoDataSources,
        "from_environment",
        lambda: pytest.fail("Invalid geometry must not load external data"),
    )
    points = gpd.GeoDataFrame(
        geometry=[Point(0, 0)],
        crs=metrics.engine.WANTED_CRS,
    )
    with pytest.raises(ValueError, match="Polygon"):
        calculate_job_accessibility(
            points,
            year=2025,
            month=5,
            job_sector=["all"],
        )
