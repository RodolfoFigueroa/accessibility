"""Spatially indexed roads and parks from a user-supplied Geofabrik snapshot."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import sqlite3
import struct
import tempfile
from contextlib import closing
from itertools import groupby, pairwise
from pathlib import Path
from typing import TYPE_CHECKING, cast

import networkx as nx
import osmium.filter
import osmium.geom
import osmium.osm
import osmnx as ox
import shapely

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from shapely.geometry import MultiPolygon, Polygon
    from shapely.geometry.base import BaseGeometry

LOGGER = logging.getLogger(__name__)
DEFAULT_WORK_DIR = Path(".accessibility-work")
DEFAULT_PBF = Path("data/mexico-261126.osm.pbf")
INDEX_VERSION = 1
# OSMnx's standard drive preset uses unanchored Overpass regular expressions.
EXCLUDED_HIGHWAY = re.compile(
    "abandoned|bridleway|bus_guideway|construction|corridor|cycleway|elevator|"
    "escalator|footway|no|path|pedestrian|planned|platform|proposed|raceway|"
    "razed|rest_area|service|services|steps|track"
)
EXCLUDED_SERVICE = re.compile(
    "alley|driveway|emergency_access|parking|parking_aisle|private"
)
NODE = struct.Struct("<qdd")
_CREATE_TABLES = """
CREATE TABLE roads (id INTEGER PRIMARY KEY, tags TEXT, nodes BLOB);
CREATE VIRTUAL TABLE road_bounds USING rtree(id, xmin, xmax, ymin, ymax);
CREATE TABLE parks (id INTEGER PRIMARY KEY, geometry BLOB);
CREATE VIRTUAL TABLE park_bounds USING rtree(id, xmin, xmax, ymin, ymax);
"""
_ROADS = """
SELECT roads.id, tags, nodes FROM road_bounds JOIN roads USING(id)
WHERE xmin <= ? AND xmax >= ? AND ymin <= ? AND ymax >= ?
ORDER BY roads.id
"""
_PARKS = """
SELECT geometry FROM park_bounds JOIN parks USING(id)
WHERE xmin <= ? AND xmax >= ? AND ymin <= ? AND ymax >= ?
ORDER BY parks.id
"""


def prepare_index(work_dir: Path = DEFAULT_WORK_DIR) -> Path:
    return prepare_snapshot_index(work_dir, f"v{INDEX_VERSION}", _build_index)


def prepare_snapshot_index(
    work_dir: Path, version: str, build: Callable[[Path, Path], None]
) -> Path:
    path = (
        Path(os.environ.get("ACCESSIBILITY_OSM_PBF", DEFAULT_PBF))
        .expanduser()
        .resolve()
    )
    try:
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as error:
        message = f"Cannot read {path}. Set ACCESSIBILITY_OSM_PBF to a readable PBF."
        raise OSError(message) from error

    directory = (work_dir / "osm").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{version}-{digest}.sqlite"
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.exists():
            LOGGER.info("Preparing %s from %s", target.name, path)
            with tempfile.TemporaryDirectory(dir=directory) as staging:
                database = Path(staging) / "index.sqlite"
                build(database, path)
                after = path.stat()
                if (before.st_ino, before.st_ctime_ns) != (
                    after.st_ino,
                    after.st_ctime_ns,
                ):
                    message = f"OSM extract changed during preparation: {path}"
                    raise RuntimeError(message)
                database.replace(target)
    return target


def _drivable(tags: Mapping[str, str]) -> bool:
    highway = tags.get("highway")
    return bool(
        highway
        and not EXCLUDED_HIGHWAY.search(highway)
        and "yes" not in tags.get("area", "")
        and "private" not in tags.get("access", "")
        and "no" not in tags.get("motor_vehicle", "")
        and "no" not in tags.get("motorcar", "")
        and not EXCLUDED_SERVICE.search(tags.get("service", ""))
    )


def _store_way(db: sqlite3.Connection, way: osmium.osm.Way) -> None:
    tags = dict(way.tags)
    if not _drivable(tags) or len(way.nodes) < 2:
        return
    nodes = [(node.ref, node.lon, node.lat) for node in way.nodes]
    _, xs, ys = zip(*nodes, strict=True)
    db.execute(
        "INSERT INTO roads VALUES (?, ?, ?)",
        (
            way.id,
            json.dumps(tags),
            b"".join(NODE.pack(*node) for node in nodes),
        ),
    )
    db.execute(
        "INSERT INTO road_bounds VALUES (?, ?, ?, ?, ?)",
        (
            way.id,
            min(xs),
            max(xs),
            min(ys),
            max(ys),
        ),
    )


def _store_park(
    db: sqlite3.Connection, area: osmium.osm.Area, factory: osmium.geom.WKBFactory
) -> None:
    if area.tags.get("leisure") != "park" or area.tags.get("access") in {
        "private",
        "no",
        "customers",
    }:
        return
    blob = bytes.fromhex(factory.create_multipolygon(area))
    xmin, ymin, xmax, ymax = shapely.from_wkb(blob).bounds
    db.execute("INSERT INTO parks VALUES (?, ?)", (area.id, blob))
    db.execute(
        "INSERT INTO park_bounds VALUES (?, ?, ?, ?, ?)",
        (area.id, xmin, xmax, ymin, ymax),
    )


def _build_index(database: Path, path: Path) -> None:
    processor = (
        osmium.FileProcessor(path)
        .with_locations(f"sparse_file_array,{database.parent / 'locations'}")
        .with_areas(osmium.filter.TagFilter(("leisure", "park")))
        .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY | osmium.osm.AREA))
        .with_filter(osmium.filter.KeyFilter("highway", "leisure"))
    )
    factory = osmium.geom.WKBFactory()
    with closing(sqlite3.connect(database)) as db:
        db.executescript(_CREATE_TABLES)
        for item in processor:
            if isinstance(item, osmium.osm.Way):
                _store_way(db, item)
            elif isinstance(item, osmium.osm.Area):
                _store_park(db, item, factory)
        db.commit()


def _query_bounds(polygon: BaseGeometry) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = polygon.bounds
    return xmax, xmin, ymax, ymin


def park_geometries(index: Path, polygon: BaseGeometry) -> list[BaseGeometry]:
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        candidates = (
            shapely.from_wkb(row[0])
            for row in db.execute(_PARKS, _query_bounds(polygon))
        )
        return [geom for geom in candidates if geom.intersects(polygon)]


def _add_way(
    graph: nx.MultiDiGraph, way_id: int, tags: dict[str, str], blob: bytes
) -> None:
    refs = []
    for node_id, x, y in NODE.iter_unpack(blob):
        graph.add_node(node_id, x=x, y=y)
        refs.append(node_id)
    nodes = [node for node, _ in groupby(refs)]
    direction = tags.get("oneway")
    oneway = (
        direction in {"yes", "true", "1", "-1", "reverse", "T", "F"}
        or tags.get("junction") == "roundabout"
    )
    if direction in {"-1", "reverse", "T"}:
        nodes.reverse()
    attributes = {
        key: tags[key]
        for key in ox.settings.useful_tags_way
        if key in tags and key != "oneway"
    }
    graph.add_edges_from(
        pairwise(nodes), osmid=way_id, oneway=oneway, reversed=False, **attributes
    )
    if not oneway:
        graph.add_edges_from(
            pairwise(reversed(nodes)),
            osmid=way_id,
            oneway=False,
            reversed=True,
            **attributes,
        )


def drive_graph(index: Path, polygon: Polygon | MultiPolygon) -> nx.MultiDiGraph:
    projected, crs = ox.projection.project_geometry(polygon)
    buffered, _ = ox.projection.project_geometry(
        shapely.buffer(projected, 500, quad_segs=16), crs=crs, to_latlong=True
    )
    buffered = cast("Polygon | MultiPolygon", buffered)
    graph = nx.MultiDiGraph(crs="EPSG:4326")
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        for way_id, tags, nodes in db.execute(_ROADS, _query_bounds(buffered)):
            _add_way(graph, way_id, json.loads(tags), nodes)
    if not graph.edges:
        message = "No drivable roads in the requested area of the local OSM extract"
        raise ValueError(message)
    graph = ox.distance.add_edge_lengths(graph)
    graph = ox.truncate.truncate_graph_polygon(graph, buffered, truncate_by_edge=True)
    graph = ox.simplification.simplify_graph(ox.truncate.largest_component(graph))
    graph = ox.truncate.truncate_graph_polygon(graph, polygon, truncate_by_edge=True)
    return ox.truncate.largest_component(graph)
