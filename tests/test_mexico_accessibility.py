"""Tests for the adjacent standalone Mexico accessibility module."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import TYPE_CHECKING

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from accessibility import mexico_accessibility as access

if TYPE_CHECKING:
    from collections.abc import Sequence


def check(condition: object) -> None:
    """Fail through pytest without relying on Python's removable assert."""
    if not bool(condition):
        pytest.fail("Standalone accessibility check failed")


class SyntheticNetwork:
    """Small in-memory replacement for the two pandarm methods under test."""

    def __init__(self, routes: Sequence[tuple[int, int, float]]) -> None:
        self.routes = pd.DataFrame(
            routes,
            columns=["source", "destination", "travel_time"],
        )
        self.route_sources: list[list[int]] = []

    def nodes_in_range(
        self,
        nodes: np.ndarray,
        radius: float,
        imp_name: str | None = None,
    ) -> pd.DataFrame:
        check(imp_name == "travel_time")
        self.route_sources.append(nodes.tolist())
        return self.routes.loc[
            self.routes["source"].isin(nodes)
            & (
                self.routes["travel_time"].le(radius)
                | ~np.isfinite(self.routes["travel_time"])
            )
        ].copy()

    def get_node_ids(
        self,
        x_col: pd.Series,
        y_col: pd.Series,
        mapping_distance: float | None = None,
    ) -> pd.Series:
        del y_col
        check(mapping_distance is not None)
        return pd.Series(
            np.rint(x_col.to_numpy()).astype(np.int64) + 100,
            index=x_col.index,
        )


def mesh(
    origins: tuple[int, ...] = (1,),
    population: float = 100.0,
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "osmid_drive": origins,
            "pobtot": population,
            "p_0a2": population,
            "p_3a5": population,
            "p_6a11": population,
            "p_12a14": population,
            "p_15a17": population,
            "p_18a24": population,
            "pob15_64": population,
        },
        geometry=[box(index, 0, index + 1, 1) for index in range(len(origins))],
        crs=access.WANTED_CRS,
    )


def denue(
    rows: Sequence[tuple[str, int, float]],
) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "codigo_act": [row[0] for row in rows],
            "osmid_drive": [row[1] for row in rows],
            "num_workers": [row[2] for row in rows],
        },
        geometry=[Point(index, 0) for index in range(len(rows))],
        crs=access.WANTED_CRS,
    )


def all_narrow_denue() -> gpd.GeoDataFrame:
    return denue(
        [
            ("461110", 10, 1.0),
            ("464111", 11, 1.0),
            ("624411", 12, 1.0),
            ("611121", 13, 1.0),
            ("611131", 14, 1.0),
            ("621111", 15, 1.0),
            ("622111", 16, 1.0),
        ]
    )


def parks(*, node: int = 17, area: float = 300.0) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {"osmid_drive": [node], "area": [area]},
        geometry=[Point(0, 0)],
        crs=access.WANTED_CRS,
    )


def all_routes(
    *,
    origins: tuple[int, ...] = (1,),
    destination_time: float = 0.0,
) -> list[tuple[int, int, float]]:
    return [
        *[(origin, origin, 0.0) for origin in origins],
        *[
            (origin, destination, destination_time)
            for origin in origins
            for destination in range(10, 18)
        ],
    ]


def test_module_has_no_project_internal_imports() -> None:
    module_path = Path(access.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    check(not any(name.startswith("nu_housing_choice") for name in imported))


def test_decay_has_exact_half_life_and_inclusive_cutoff() -> None:
    config = access.DecayConfig(600, 1_800)
    weights = access.exponential_decay_weights([0, 600, 1_200, 1_800, 1_801], config)
    check(weights == pytest.approx([1.0, 0.5, 0.25, 0.125, 0.0]))


@pytest.mark.parametrize(
    ("half_life", "cutoff"),
    [(0, 1), (-1, 2), (np.nan, 2), (1, 1), (2, 1), (True, 2)],
)
def test_invalid_decay_configurations_fail(
    half_life: float,
    cutoff: float,
) -> None:
    with pytest.raises((TypeError, ValueError)):
        access.DecayConfig(half_life, cutoff)


@pytest.mark.parametrize(
    "times",
    [[-1], [np.nan], [np.inf], [None], [True]],
)
def test_invalid_travel_times_fail(times: list[object]) -> None:
    with pytest.raises(ValueError, match="Travel times"):
        access.exponential_decay_weights(
            np.asarray(times),
            access.DecayConfig(10, 30),
        )


def test_prepare_denue_maps_worker_bands_and_snaps_geometry() -> None:
    raw = gpd.GeoDataFrame(
        {
            "codigo_act": ["461110", "622111"],
            "per_ocu": ["0 a 5 personas", "251 y más personas"],
        },
        geometry=[Point(0, 0), Point(2, 0)],
        crs=access.WANTED_CRS,
    )
    prepared = access.prepare_denue(raw, SyntheticNetwork([]))
    check(prepared["num_workers"].tolist() == [3.0, 500.0])
    check(prepared["osmid_drive"].tolist() == [100, 102])


def test_build_drive_network_routes_on_travel_time() -> None:
    nodes = gpd.GeoDataFrame(
        geometry=[Point(0, 0), Point(100, 0)],
        index=[1, 2],
        crs=access.WANTED_CRS,
    )
    edges = pd.DataFrame(
        {
            "u": [1, 2],
            "v": [2, 1],
            "length": [100.0, 100.0],
            "travel_time": [10.0, 10.0],
        }
    )
    network = access.build_drive_network(nodes, edges)
    check(network.impedance_names == ["travel_time"])
    routes = network.nodes_in_range(np.array([1]), 10, imp_name="travel_time")
    check(set(routes["destination"]) == {1, 2})


def test_prepare_parks_standardizes_area_and_snaps() -> None:
    raw = gpd.GeoDataFrame(
        {"Sup_M2": [300.0]},
        geometry=[box(0, 0, 2, 2)],
        crs=access.WANTED_CRS,
    )
    prepared = access.prepare_parks(raw, SyntheticNetwork([]))
    check(prepared["area"].tolist() == [300.0])
    check(prepared["osmid_drive"].tolist() == [101])


def test_unknown_worker_band_remains_missing() -> None:
    raw = gpd.GeoDataFrame(
        {"codigo_act": ["461110"], "per_ocu": ["No disponible"]},
        geometry=[Point(0, 0)],
        crs=access.WANTED_CRS,
    )
    prepared = access.prepare_denue(raw, SyntheticNetwork([]))
    check(prepared["num_workers"].isna().all())


def test_census_counts_are_allocated_by_census_intersection_area() -> None:
    origin_mesh = gpd.GeoDataFrame(
        {"osmid_drive": [1, 2]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs=access.WANTED_CRS,
    )
    census = gpd.GeoDataFrame(
        {"pobtot": [200.0]},
        geometry=[box(0, 0, 2, 1)],
        crs=access.WANTED_CRS,
    )
    result = access.disaggregate_census_to_mesh(
        origin_mesh,
        census,
        population_columns=("pobtot",),
    )
    check(result["pobtot"].tolist() == pytest.approx([100.0, 100.0]))
    check(result["pobtot"].sum() == pytest.approx(200.0))


def test_job_sector_contributions_add_and_scale_with_workers() -> None:
    routes = [(1, 1, 0.0), (1, 10, 900.0), (1, 11, 1_800.0)]
    first = access.calculate_job_accessibility(
        denue([("541111", 10, 4.0)]),
        mesh(),
        SyntheticNetwork(routes),
    )
    both = access.calculate_job_accessibility(
        denue([("541111", 10, 8.0), ("541111", 11, 12.0)]),
        mesh(),
        SyntheticNetwork(routes),
    )
    check(first.iloc[0]["job_accessibility_business_services"] == pytest.approx(2.0))
    check(
        both.iloc[0]["job_accessibility_business_services"]
        == pytest.approx(8 * 0.5 + 12 * 0.25)
    )


def test_job_categories_match_the_accepted_scian_groups() -> None:
    rows = [
        ("311111", 10, 1.0),
        ("236111", 11, 2.0),
        ("484111", 12, 3.0),
        ("461111", 13, 4.0),
        ("541111", 14, 5.0),
        ("611111", 15, 6.0),
        ("711111", 16, 7.0),
        ("111111", 17, 8.0),
    ]
    surface = access.calculate_job_accessibility(
        denue(rows),
        mesh(),
        SyntheticNetwork(all_routes()),
    )
    check(
        surface[list(access.JOB_ACCESSIBILITY_COLUMNS)].iloc[0].tolist()
        == pytest.approx([36, 1, 2, 3, 4, 5, 6, 7])
    )


def test_generic_gravity_supports_category_specific_cutoffs() -> None:
    destinations = pd.DataFrame(
        {
            "destination": [10, 11],
            "category": ["local", "regional"],
            "value": [8.0, 8.0],
        }
    )
    result = access.gravity_accessibility(
        [1],
        destinations,
        SyntheticNetwork([(1, 1, 0), (1, 10, 901), (1, 11, 900)]),
        {
            "local": access.DecayConfig(300, 900),
            "regional": access.DecayConfig(900, 1_800),
        },
    )
    check(result.loc[1, "local"] == 0)
    check(result.loc[1, "regional"] == pytest.approx(4.0))


def test_narrow_services_use_capacity_and_relevant_competing_population() -> None:
    surface = access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        mesh(),
        SyntheticNetwork(all_routes()),
    )
    check(
        surface[list(access.SERVICE_ACCESSIBILITY_COLUMNS)].iloc[0].tolist()
        == pytest.approx([0.01, 1.2, 0.04, 0.3, 0.3, 0.16, 0.2, 0.2])
    )


def test_service_final_pass_only_routes_result_origins() -> None:
    competition = mesh((1, 2))
    result_mesh = competition.iloc[[0]].copy()
    network = SyntheticNetwork([(1, 1, 0), (1, 10, 0), (2, 2, 0), (2, 10, 300)])
    access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        competition,
        network,
        result_mesh=result_mesh,
    )
    check(network.route_sources == [[1, 2], [1]])


def test_service_competition_skips_origins_with_zero_demand() -> None:
    competition = mesh((1, 2))
    population_columns = [
        "pobtot",
        "p_0a2",
        "p_3a5",
        "p_6a11",
        "p_12a14",
        "p_15a17",
        "p_18a24",
        "pob15_64",
    ]
    competition.loc[competition.index[1], population_columns] = 0
    result_mesh = competition.iloc[[0]].copy()
    network = SyntheticNetwork(all_routes())
    access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        competition,
        network,
        result_mesh=result_mesh,
    )
    check(network.route_sources == [[1], [1]])


def test_greater_competing_population_reduces_all_narrow_services() -> None:
    network = SyntheticNetwork(all_routes())
    low = access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        mesh(population=100),
        network,
    )
    high = access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        mesh(population=200),
        network,
    )
    low_values = low[list(access.SERVICE_ACCESSIBILITY_COLUMNS)].to_numpy()
    high_values = high[list(access.SERVICE_ACCESSIBILITY_COLUMNS)].to_numpy()
    check(high_values == pytest.approx(low_values / 2))


def test_local_absence_produces_zero_instead_of_missing() -> None:
    routes = all_routes()
    routes = [row for row in routes if row[1] != 10]
    surface = access.calculate_service_accessibility(
        all_narrow_denue(),
        parks(),
        mesh(),
        SyntheticNetwork(routes),
    )
    check(surface.iloc[0]["service_accessibility_groceries"] == 0)


def test_unmapped_mesh_origins_produce_zero_accessibility() -> None:
    origins = mesh(origins=(1, 2))
    origins.loc[origins.index[1], "osmid_drive"] = np.nan
    surface = access.calculate_job_accessibility(
        denue([("111111", 10, 5.0)]),
        origins,
        SyntheticNetwork([(1, 1, 0), (1, 10, 0)]),
        sectors=(access.JOB_SECTORS[0],),
    )
    check(surface.iloc[0]["job_accessibility_all"] == 5)
    check(surface.iloc[1]["job_accessibility_all"] == 0)


def test_unmapped_and_missing_capacity_destinations_are_not_imputed() -> None:
    source = all_narrow_denue()
    extra = denue([("622111", 20, np.nan), ("622111", 21, 1_000.0)])
    extra.loc[extra["osmid_drive"].eq(21), "osmid_drive"] = np.nan
    combined = pd.concat([source, extra], ignore_index=True)
    combined = gpd.GeoDataFrame(combined, geometry="geometry", crs=source.crs)
    surface = access.calculate_service_accessibility(
        combined,
        parks(),
        mesh(),
        SyntheticNetwork([*all_routes(), (1, 20, 0), (1, 21, 0)]),
    )
    check(surface.iloc[0]["service_accessibility_hospitals"] == pytest.approx(0.2))


@pytest.mark.parametrize(
    ("routes", "message"),
    [
        ([(1, 10, 0)], "incomplete"),
        ([(1, 1, 0), (1, 10, np.nan)], "finite"),
        ([(1, 1, 0), (1, 10, -1)], "nonnegative"),
        ([(1, 1, 0), (1, 10, 0), (1, 10, 1)], "unique"),
    ],
)
def test_invalid_routes_fail_clearly(
    routes: list[tuple[int, int, float]],
    message: str,
) -> None:
    values = pd.DataFrame({"destination": [10], "category": ["x"], "value": [1.0]})
    with pytest.raises(ValueError, match=message):
        access.gravity_accessibility(
            [1, 2] if len(routes) == 1 else [1],
            values,
            SyntheticNetwork(routes),
            {"x": access.DecayConfig(10, 30)},
        )


def test_end_to_end_raw_preparation_and_current_models() -> None:
    raw_denue = all_narrow_denue().drop(columns=["osmid_drive", "num_workers"])
    raw_denue["per_ocu"] = "0 a 5 personas"
    raw_mesh = mesh().drop(columns=["osmid_drive"])
    raw_parks = parks().drop(columns=["osmid_drive", "area"])
    raw_parks["Sup_M2"] = 300.0
    snapping = SyntheticNetwork([])

    prepared_denue = access.prepare_denue(raw_denue, snapping)
    prepared_mesh = access.prepare_mesh(raw_mesh, snapping)
    prepared_parks = access.prepare_parks(raw_parks, snapping)
    origin = int(prepared_mesh.iloc[0]["osmid_drive"])
    destinations = sorted(
        {
            *prepared_denue["osmid_drive"].astype(int),
            *prepared_parks["osmid_drive"].astype(int),
        }
    )
    routing = SyntheticNetwork(
        [
            (origin, origin, 0),
            *[(origin, node, 0) for node in destinations if node != origin],
        ]
    )
    prepared_mesh = prepared_mesh.assign(
        pobtot=100.0,
        p_0a2=100.0,
        p_3a5=100.0,
        p_6a11=100.0,
        p_12a14=100.0,
        p_15a17=100.0,
        p_18a24=100.0,
        pob15_64=100.0,
    )

    jobs = access.calculate_job_accessibility(prepared_denue, prepared_mesh, routing)
    narrow = access.calculate_service_accessibility(
        prepared_denue,
        prepared_parks,
        prepared_mesh,
        routing,
    )
    check(jobs[list(access.JOB_ACCESSIBILITY_COLUMNS)].notna().all(axis=None))
    check(narrow[list(access.SERVICE_ACCESSIBILITY_COLUMNS)].notna().all(axis=None))
