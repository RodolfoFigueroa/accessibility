"""Index walkable ways and public passenger access points from a local PBF."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import networkx as nx
import osmium.filter
import osmium.geom
import osmium.osm
import shapely
from shapely.geometry import LineString, Point, Polygon

from accessibility import local_osm

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from shapely.geometry.base import BaseGeometry

type FeatureId = tuple[str, int]
MODES = {"bus", "trolleybus", "train", "subway", "light_rail", "tram", "monorail"}
DENIED = {"no", "private"}
WALKABLE_HIGHWAYS = {
    "living_street",
    "residential",
    "service",
    "road",
    "unclassified",
    "tertiary",
    "tertiary_link",
    "secondary",
    "secondary_link",
    "primary",
    "primary_link",
    "track",
    "path",
    "footway",
    "pedestrian",
    "steps",
    "corridor",
    "elevator",
    "crossing",
    "platform",
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "cycleway",
    "bridleway",
}
PASSENGER_RAIL = {"subway", "light_rail", "tram", "monorail"}
STOP_TYPES = {"platform", "stop_position", "station"}
VERSION = "transit-v2"
COLUMN = "public_transport_accessibility_pct__walk_minutes=10"
MODEL_VERSION = 1

_SCHEMA = """
CREATE TABLE ways(id INTEGER PRIMARY KEY, direction INTEGER, nodes BLOB);
CREATE VIRTUAL TABLE way_bounds USING rtree(id,xmin,xmax,ymin,ymax);
CREATE TABLE stops(id INTEGER PRIMARY KEY,x REAL,y REAL);
CREATE VIRTUAL TABLE stop_bounds USING rtree(id,xmin,xmax,ymin,ymax);
"""


def prepare_index(work_dir: Path = local_osm.DEFAULT_WORK_DIR) -> Path:
    return local_osm.prepare_snapshot_index(work_dir, VERSION, _build)


def _walk_direction(tags: Mapping[str, str]) -> int | None:
    highway = tags.get("highway")
    foot = tags.get("foot")
    if (
        highway not in WALKABLE_HIGHWAYS
        or tags.get("area") == "yes"
        or tags.get("sidewalk") == "separate"
    ):
        return None
    access = foot or tags.get("access")
    if access in DENIED or access in {"use_sidepath", "customers"}:
        return None
    if (
        highway
        in {"motorway", "motorway_link", "trunk", "trunk_link", "cycleway", "bridleway"}
        and foot not in {"yes", "designated", "permissive"}
        and tags.get("sidewalk") not in {"both", "left", "right", "yes"}
    ):
        return None
    direction = tags.get("oneway:foot")
    if direction == "-1" or tags.get("foot:forward") == "no":
        return -1 if tags.get("foot:backward") != "no" else None
    if direction in {"yes", "1", "true"} or tags.get("foot:backward") == "no":
        return 1
    return 0


def _store_walk(
    db: sqlite3.Connection, way: osmium.osm.Way, barriers: set[int]
) -> None:
    direction = _walk_direction(dict(way.tags))
    if direction is None or len(way.nodes) < 2:
        return
    nodes = [(-n.ref if n.ref in barriers else n.ref, n.lon, n.lat) for n in way.nodes]
    _, xs, ys = zip(*nodes, strict=True)
    db.execute(
        "INSERT INTO ways VALUES(?,?,?)",
        (way.id, direction, b"".join(local_osm.NODE.pack(*node) for node in nodes)),
    )
    db.execute(
        "INSERT INTO way_bounds VALUES(?,?,?,?,?)",
        (way.id, min(xs), max(xs), min(ys), max(ys)),
    )


def _inactive(tags: Mapping[str, str]) -> bool:
    return (
        tags.get("access") in DENIED
        or tags.get("passenger") == "no"
        or tags.get("railway:traffic_mode") == "freight"
        or tags.get("station") in {"freight", "yard"}
        or tags.get("usage") in {"freight", "industrial", "military"}
        or any(
            tags.get(k) == "yes"
            for k in ("abandoned", "disused", "construction", "proposed")
        )
    )


def _evidence(tags: Mapping[str, str]) -> bool:
    return (
        any(tags.get(mode) == "yes" for mode in MODES)
        or tags.get("station") in PASSENGER_RAIL
        or (
            tags.get("passenger") == "yes"
            and tags.get("railway") in {"station", "halt", "stop", "platform"}
        )
        or tags.get("highway") == "bus_stop"
        or tags.get("amenity") == "bus_station"
        or tags.get("railway")
        in {
            "tram_stop",
            "subway_entrance",
            "train_station_entrance",
            "halt",
            "platform",
        }
    )


def _rank(tags: Mapping[str, str]) -> int | None:
    if tags.get("entrance") not in {
        None,
        "no",
        "service",
        "exit",
        "emergency",
        "garage",
        "home",
        "private",
    } or tags.get("railway") in {"subway_entrance", "train_station_entrance"}:
        return 0
    if (
        tags.get("public_transport") == "platform"
        or tags.get("railway") == "platform"
        or tags.get("highway") == "bus_stop"
    ):
        return 1
    if (
        tags.get("public_transport") in STOP_TYPES
        or tags.get("railway") in {"station", "halt", "tram_stop", "stop"}
        or tags.get("amenity") == "bus_station"
    ):
        return 2
    return None


@dataclass
class _Stops:
    features: dict[FeatureId, tuple[int, bool, BaseGeometry]] = field(
        default_factory=dict
    )
    route_stops: set[FeatureId] = field(default_factory=set)
    groups: list[tuple[set[FeatureId], bool]] = field(default_factory=list)

    def relation(self, rel: osmium.osm.Relation) -> None:
        tags = dict(rel.tags)
        if _inactive(tags):
            return
        if tags.get("type") == "route" and tags.get("route") in MODES:
            self.route_stops.update(
                (m.type, m.ref)
                for m in rel.members
                if m.role.startswith(("stop", "platform"))
            )
        elif tags.get("public_transport") == "stop_area":
            self.groups.append(
                ({(m.type, m.ref) for m in rel.members}, _evidence(tags))
            )

    def store(self, db: sqlite3.Connection) -> None:
        # Link station areas to mapped entrances/platforms even without a stop_area.
        ids = list(self.features)
        geometries = [self.features[key][2] for key in ids]
        tree = shapely.STRtree(geometries)
        for key, (rank, evidence, geom) in self.features.items():
            if rank == 2 and geom.geom_type in {"Polygon", "MultiPolygon"}:
                members = {
                    ids[i]
                    for i in tree.query(geom, predicate="covers")
                    if self.features[ids[i]][0] < 2
                }
                if members:
                    self.groups.append((members | {key}, evidence))
        eligible = {
            key for key, (_, evidence, _) in self.features.items() if evidence
        } | self.route_stops
        facilities = nx.Graph()
        for members, evidence in self.groups:
            known = sorted(members & self.features.keys())
            if not known:
                continue
            facilities.add_node(known[0])
            facilities.add_edges_from((known[0], member) for member in known[1:])
            if evidence:
                eligible.update(known)
        for members in nx.connected_components(facilities):
            if members & eligible:
                best = min(self.features[key][0] for key in members)
                eligible.difference_update(members)
                eligible.update(key for key in members if self.features[key][0] == best)
        points = {
            self.features[key][2].representative_point().coords[0]
            for key in eligible & self.features.keys()
        }
        for i, (x, y) in enumerate(sorted(points)):
            db.execute("INSERT INTO stops VALUES(?,?,?)", (i, x, y))
            db.execute("INSERT INTO stop_bounds VALUES(?,?,?,?,?)", (i, x, x, y, y))


def _feature(
    item: osmium.osm.Node | osmium.osm.Way | osmium.osm.Area,
    factory: osmium.geom.WKBFactory,
    stops: _Stops,
) -> None:
    tags = dict(item.tags)
    rank = _rank(tags)
    if rank is None and (item.type_str(), item.id) in stops.route_stops:
        rank = 2
    if rank is None or _inactive(tags):
        return
    key = (item.type_str(), item.id)
    if isinstance(item, osmium.osm.Area):
        key = ("w" if item.from_way() else "r", item.orig_id())
        geom = shapely.from_wkb(bytes.fromhex(factory.create_multipolygon(item)))
    elif isinstance(item, osmium.osm.Node):
        geom = Point(item.lon, item.lat)
    elif isinstance(item, osmium.osm.Way) and len(item.nodes) >= 2:
        coords = [(n.lon, n.lat) for n in item.nodes]
        geom = (
            Polygon(coords)
            if len(coords) >= 4 and coords[0] == coords[-1]
            else LineString(coords)
        )
    else:
        return
    stops.features[key] = (rank, _evidence(tags), geom)


def _build(database: Path, path: Path) -> None:
    stops = _Stops()
    for relation in osmium.FileProcessor(path, osmium.osm.RELATION).with_filter(
        osmium.filter.KeyFilter("route", "public_transport")
    ):
        if isinstance(relation, osmium.osm.Relation):
            stops.relation(relation)
    barriers: set[int] = set()
    inputs = (
        osmium.FileProcessor(path)
        .with_locations(f"sparse_file_array,{database.parent / 'locations'}")
        .with_areas(
            osmium.filter.KeyFilter("public_transport", "railway", "amenity", "highway")
        )
        .with_filter(
            osmium.filter.KeyFilter(
                "highway",
                "amenity",
                "railway",
                "public_transport",
                "barrier",
                "foot",
                "access",
                "entrance",
            )
        )
    )
    factory = osmium.geom.WKBFactory()
    with closing(sqlite3.connect(database)) as db:
        db.executescript(_SCHEMA)
        for item in inputs:
            if (
                isinstance(item, osmium.osm.Node)
                and item.tags.get("foot", item.tags.get("access")) in DENIED
            ):
                barriers.add(item.id)
            elif isinstance(item, osmium.osm.Way) and "highway" in item.tags:
                _store_walk(db, item, barriers)
                if (
                    item.tags.get("highway") != "bus_stop"
                    and "public_transport" not in item.tags
                    and "railway" not in item.tags
                    and "amenity" not in item.tags
                ):
                    continue
            if isinstance(item, (osmium.osm.Node, osmium.osm.Way, osmium.osm.Area)):
                _feature(item, factory, stops)
        _load_route_nodes(path, stops, factory)
        stops.store(db)
        db.commit()


def _load_route_nodes(
    path: Path, stops: _Stops, factory: osmium.geom.WKBFactory
) -> None:
    # A passenger route may identify an otherwise untagged stop node.
    missing_nodes = [
        ref for kind, ref in stops.route_stops - stops.features.keys() if kind == "n"
    ]
    if missing_nodes:
        for node in osmium.FileProcessor(path, osmium.osm.NODE).with_filter(
            osmium.filter.IdFilter(missing_nodes)
        ):
            if isinstance(node, osmium.osm.Node):
                _feature(node, factory, stops)
