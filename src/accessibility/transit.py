"""Walking catchments and population coverage for mapped passenger stops."""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from contextlib import closing
from itertools import pairwise
from typing import TYPE_CHECKING

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

from accessibility import local_osm, transit_index
from accessibility.mexico_accessibility import WANTED_CRS

if TYPE_CHECKING:
    from pathlib import Path

    from shapely.geometry import LineString
    from shapely.geometry.base import BaseGeometry

    from accessibility.sources import MexicoDataSources

type Topology = list[tuple[int, int, int]]
type Node = int | tuple[str, int]
type Cuts = dict[int, list[tuple[float, Node]]]

WALK_MINUTES = 10
METRES_PER_MINUTE = 80.0
WALK_BUDGET = WALK_MINUTES * METRES_PER_MINUTE
MAX_CONNECTOR = 100.0
_WAYS = """SELECT direction,nodes FROM way_bounds JOIN ways USING(id)
WHERE xmin<=? AND xmax>=? AND ymin<=? AND ymax>=? ORDER BY id"""
_STOPS = """SELECT x,y FROM stop_bounds JOIN stops USING(id)
WHERE xmin<=? AND xmax>=? AND ymin<=? AND ymax>=? ORDER BY id"""


def _walking_data(
    index: Path, origins: gpd.GeoSeries
) -> tuple[list[LineString], Topology, np.ndarray]:
    xmin, ymin, xmax, ymax = origins.total_bounds
    margin = WALK_BUDGET + MAX_CONNECTOR + 1
    to_wgs = Transformer.from_crs(WANTED_CRS, 4326, always_xy=True)
    bounds = to_wgs.transform_bounds(
        xmin - margin, ymin - margin, xmax + margin, ymax + margin
    )
    params = (bounds[2], bounds[0], bounds[3], bounds[1])
    segments = []
    topology = []
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        stops = db.execute(_STOPS, params).fetchall()
        if stops:
            for direction, blob in db.execute(_WAYS, params):
                for (a, ax, ay), (b, bx, by) in pairwise(
                    local_osm.NODE.iter_unpack(blob)
                ):
                    if a != b and (ax, ay) != (bx, by):
                        segments.append(((ax, ay), (bx, by)))
                        # A closed gate terminates each incident segment separately.
                        key = 2 * len(segments)
                        topology.append(
                            (a if a > 0 else -key, b if b > 0 else -key - 1, direction)
                        )
    if not segments:
        return [], [], np.empty(0)
    lines = gpd.GeoSeries(shapely.linestrings(segments), crs=4326).to_crs(WANTED_CRS)
    points = gpd.GeoSeries(shapely.points(stops), crs=4326).to_crs(WANTED_CRS)
    return list(lines), topology, points.to_numpy()


def reachable_origins(
    lines: list[LineString], topology: Topology, origins: np.ndarray, stops: np.ndarray
) -> np.ndarray:
    covered = np.zeros(len(origins), dtype=bool)
    if not lines or not len(stops):
        return covered
    points = np.concatenate((origins, stops))
    by_edge, attached = _attachments(lines, topology, points)
    graph = _split_graph(lines, topology, by_edge)
    sink = "nearest stop"
    graph.add_node(sink)
    for i in range(len(origins), len(points)):
        if i in attached:
            node, cost = attached[i]
            graph.add_edge(node, sink, weight=cost)
    distances = nx.single_source_dijkstra_path_length(
        graph.reverse(copy=False), sink, cutoff=WALK_BUDGET
    )
    for i in range(len(origins)):
        if i in attached:
            node, cost = attached[i]
            covered[i] = distances.get(node, np.inf) + cost <= WALK_BUDGET
    return covered


def _attachments(
    lines: list[LineString], topology: Topology, points: np.ndarray
) -> tuple[Cuts, dict[int, tuple[Node, float]]]:
    matches, offsets = shapely.STRtree(lines).query_nearest(
        points, max_distance=MAX_CONNECTOR, return_distance=True
    )
    # Choose ties by segment order (way ID and position), independent of batch size.
    by_edge: Cuts = defaultdict(list)
    attached: dict[int, tuple[Node, float]] = {}
    for pair in np.lexsort((matches[1], matches[0])):
        i, edge = map(int, matches[:, pair])
        if i in attached:
            continue
        a, b, _ = topology[edge]
        along = lines[edge].project(points[i])
        if along == 0:
            node = a
        elif along == lines[edge].length:
            node = b
        else:
            node = ("attachment", i)
            by_edge[edge].append((along, node))
        attached[i] = (node, offsets[pair])
    return by_edge, attached


def _split_graph(
    lines: list[LineString], topology: Topology, by_edge: Cuts
) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for edge, (a, b, direction) in enumerate(topology):
        cuts = sorted(by_edge.get(edge, ()), key=lambda item: item[0])
        # Coincident projections must be mutually reachable even on one-way paths.
        prev_node, prev_dist = a, 0.0
        for position, node in [*cuts, (lines[edge].length, b)]:
            distance = position - prev_dist
            if direction >= 0 or distance == 0:
                graph.add_edge(prev_node, node, weight=distance)
            if direction <= 0 or distance == 0:
                graph.add_edge(node, prev_node, weight=distance)
            prev_node, prev_dist = node, position
    return graph


def calculate(
    projected: gpd.GeoDataFrame,
    context: BaseGeometry,
    source: MexicoDataSources,
    index: Path,
) -> pd.DataFrame:
    mesh = source.load_mesh(context).to_crs(WANTED_CRS)
    cells = mesh[["geometry"]].reset_index(drop=True)
    cells["cell"] = np.arange(len(cells))
    pieces = gpd.overlay(
        projected[["_polygon_row", "geometry"]], cells, keep_geom_type=True
    )
    if not np.allclose(
        pieces.area.groupby(pieces["_polygon_row"])
        .sum()
        .reindex(projected["_polygon_row"]),
        projected.area,
        rtol=1e-7,
        atol=1e-3,
    ):
        message = "Population mesh must cover every reporting polygon"
        raise ValueError(message)
    census = source.load_census(context, ("pobtot",)).to_crs(WANTED_CRS).copy()
    pop = pd.to_numeric(census["pobtot"], errors="raise")
    if (
        pop.isna().any()
        or not np.isfinite(pop).all()
        or (pop < 0).any()
        or (census.area <= 0).any()
    ):
        message = "Invalid census population or geometry area"
        raise ValueError(message)
    census["density"] = pop / census.area
    pieces = gpd.overlay(pieces, census[["density", "geometry"]], keep_geom_type=True)
    pieces["population"] = pieces.area * pieces["density"]
    active = pieces.loc[pieces["population"] > 0, "cell"].unique()
    origins = cells.loc[active].centroid
    if len(active):
        lines, topology, stops = _walking_data(index, origins)
        covered = reachable_origins(lines, topology, origins.to_numpy(), stops)
        served = set(active[covered])
    else:
        served = set()
    pieces["covered"] = pieces["population"].where(pieces["cell"].isin(served), 0.0)
    totals = (
        pieces.groupby("_polygon_row")[["covered", "population"]]
        .sum()
        .reindex(projected["_polygon_row"])
    )
    percent = 100 * (
        totals["covered"] / totals["population"].where(totals["population"] > 0)
    )
    return pd.DataFrame(
        {transit_index.COLUMN: percent.to_numpy(dtype=float)}, index=projected.index
    )
