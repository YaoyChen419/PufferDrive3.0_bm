"""Project Canonical Map into the current Drive binary records."""

import math

from waymo.canonical_schema.models import BinIndexMapping, BinRoadIndex, PointRange
from .lane_graph import dense_graph
from .parser import lane_geometry

LANE_TYPES = {1: 1, 2: 2, 3: 3}
ROAD_EDGE_TYPES = {1: 21, 2: 22}
ROAD_LINE_TYPES = {i: i + 10 for i in range(1, 9)}
STOP_SIGN_TYPE = 2


MAX_MERGED_ARC_M = 3.0


def _chord_error(points, start, end, tolerance):
    a, b = points[start], points[end]
    direction = tuple(y - x for x, y in zip(a, b))
    squared = sum(d * d for d in direction)
    if not squared or a[:2] == b[:2]:
        return None
    previous = error = 0.0
    for i in range(start + 1, end):
        point = points[i]
        fraction = sum((x - y) * d for x, y, d in zip(point, a, direction)) / squared
        if not previous <= fraction <= 1.0:
            return None
        projected = tuple(x + fraction * d for x, d in zip(a, direction))
        error = max(error, math.dist(point, projected))
        if error > tolerance:
            return None
        previous = fraction
    return error


def _simplify(points, tolerance):
    kept, errors = [0], []
    start = 0
    arc = 0.0
    for end in range(1, len(points)):
        arc += math.dist(points[end - 1], points[end])
        if end == start + 1:
            continue
        error = _chord_error(points, start, end, tolerance) if arc <= MAX_MERGED_ARC_M else None
        if error is None:
            kept.append(end - 1)
            start = end - 1
            arc = math.dist(points[start], points[end])
        else:
            errors.append(error)
    kept.append(len(points) - 1)
    return kept, max(errors, default=0.0)


def _road(points, road_type, road_id, tolerance=0.0):
    if len(points) < 2:
        return None, []
    kept = [0]
    for index in range(1, len(points)):
        previous = points[kept[-1]]
        point = points[index]
        if previous[:2] != point[:2]:
            kept.append(index)
        elif previous[2] != point[2]:
            return None, []
    if len(kept) < 2:
        return None, []
    geometry = [points[index] for index in kept]
    duplicate_count = len(points) - len(kept)
    simplification_error = 0.0
    if tolerance and len(geometry) > 2 and road_type in (*LANE_TYPES.values(), *ROAD_EDGE_TYPES.values()):
        simplified, simplification_error = _simplify(geometry, tolerance)
        kept = [kept[index] for index in simplified]
        geometry = [points[index] for index in kept]
    headings, lengths = lane_geometry(geometry)
    x, y, z = zip(*geometry)
    road = dict(id=road_id, type=road_type, S=len(geometry), x=x, y=y, z=z, headings=headings)
    if road_type in LANE_TYPES.values():
        road.update(cum_lengths=lengths, length=lengths[-1])
    road["_duplicate_count"] = duplicate_count
    road["_simplification_error_m"] = simplification_error
    return road, kept


def _id(value):
    return str(value) if value is not None else None


def _lane_connections(lanes, road_by_source, max_gap_m, allow_one_sided=False):
    entries = {road["id"]: [] for road in road_by_source.values()}
    exits = {road["id"]: [] for road in road_by_source.values()}
    dropped = []
    missing_predecessors = []
    anomalies = []
    predecessors = {lane.lane_id: set(lane.predecessor_lanes) for lane in lanes}
    successors = {lane.lane_id: set(lane.successor_lanes) for lane in lanes}
    if allow_one_sided:
        for target, parents in predecessors.items():
            for parent in parents:
                if parent in successors:
                    successors[parent].add(target)
        for parent, targets in successors.items():
            for target in targets:
                if target in predecessors:
                    predecessors[target].add(parent)
    for lane in lanes:
        source_id = lane.lane_id
        for target in sorted(successors[source_id]):
            a = road_by_source.get(source_id)
            b = road_by_source.get(target)
            issue = {"from": _id(source_id), "to": _id(target)}
            if a is None or b is None:
                dropped.append({**issue, "reason": "lane_not_exported"})
                continue
            a_end = tuple(a[k][-1] for k in "xyz")
            b_start = tuple(b[k][0] for k in "xyz")
            gap = math.dist(a_end, b_start)
            if gap > max_gap_m:
                issue = {**issue, "gap_m": gap}
                anomalies.append(issue)
                dropped.append({**issue, "reason": "endpoint_gap"})
                continue
            if source_id not in predecessors[target]:
                dropped.append({**issue, "reason": "unconfirmed_predecessor"})
                continue
            exits[a["id"]].append(b["id"])
            entries[b["id"]].append(a["id"])
        for parent in sorted(predecessors[source_id]):
            if source_id not in successors.get(parent, ()):
                missing_predecessors.append({"from": _id(parent), "to": _id(source_id),
                                             "reason": "unconfirmed_successor"})
    for road in road_by_source.values():
        road.update(entry_lanes=entries[road["id"]], exit_lanes=exits[road["id"]])
    return dropped + missing_predecessors, anomalies


def _traffic_records(canonical, road_by_source, filtered):
    records, sources = [], []
    stop_lines = {line.stop_line_id: line for line in canonical.stop_lines}
    for control in canonical.traffic_controls:
        line = stop_lines.get(control.stop_line_id)
        lanes = [road_by_source[lane]["id"] for lane in control.controlled_lanes if lane in road_by_source]
        if (line is None or line.approach_heading_rad is None or not line.evidence_refs
                or line.endpoints[0][:2] == line.endpoints[1][:2]):
            filtered.append(dict(feature_id=_id(control.source_feature_id), kind="stop_sign",
                                 reason="no_supported_stop_line"))
        elif not lanes or len(lanes) != len(control.controlled_lanes):
            filtered.append(dict(feature_id=_id(control.source_feature_id), kind="stop_sign",
                                 reason="controlled_lane_not_exported"))
        else:
            records.append(dict(id=len(records), type=STOP_SIGN_TYPE,
                                stop_line=(*line.endpoints[0], *line.endpoints[1]),
                                heading=line.approach_heading_rad, states=[], controlled_lanes=lanes))
            sources.append(control.traffic_control_id)
    return records, tuple(sources)


def _label(value, width):
    label = value.encode("utf-8")
    if len(label) >= width:
        raise ValueError(f"BIN label exceeds {width - 1} bytes: {value}")
    return label.ljust(width, b"\0")


def build_bin_projection(canonical, artifact_id, max_gap_m, tolerance=0.0, *, allow_one_sided=False):
    roads, road_indices, filtered, removed_points, simplified = [], [], [], [], []
    lane_roads = {}
    def add_road(feature_id, kind, points, road_type):
        if road_type is None:
            filtered.append(dict(feature_id=_id(feature_id), kind=kind, reason="unsupported_type"))
            return None
        road, kept = _road(points, road_type, len(roads), tolerance)
        if road is None:
            filtered.append(dict(feature_id=_id(feature_id), kind=kind, reason="invalid_or_degenerate_geometry"))
            return None
        duplicate_count = road.pop("_duplicate_count")
        deviation = road.pop("_simplification_error_m")
        roads.append(road)
        road_indices.append(BinRoadIndex(road["id"], feature_id, PointRange(kept[0], kept[-1])))
        if duplicate_count > 0:
            removed_points.append(dict(feature_id=_id(feature_id), count=duplicate_count))
        if len(points) - duplicate_count > len(kept):
            simplified.append(dict(feature_id=_id(feature_id), max_accepted_chord_error_m=deviation,
                                   retained_source_point_indices=kept, original_point_count=len(points),
                                   duplicate_points_removed=duplicate_count))
        return road

    for lane in canonical.lanes:
        road = add_road(lane.lane_id, "lane", lane.centerline, LANE_TYPES.get(lane.lane_type))
        if road is not None:
            road["speed_limit"] = lane.speed_limit_mps or 0.0
            lane_roads[lane.lane_id] = road
    if not any(road["type"] in (1, 2) for road in lane_roads.values()):
        raise ValueError("No supported vehicle lane survived static BIN projection")
    for boundary in canonical.boundaries:
        types = ROAD_EDGE_TYPES if boundary.kind == "road_edge" else ROAD_LINE_TYPES
        add_road(boundary.boundary_id, boundary.kind, boundary.polyline, types.get(boundary.source_type))
    filtered.extend(dict(feature_id=_id(area.feature_id), kind=area.kind, reason="polygon_preserved_in_canonical")
                    for area in canonical.areas)
    dropped, anomalies = _lane_connections(canonical.lanes, lane_roads, max_gap_m, allow_one_sided)
    traffic, traffic_ids = _traffic_records(canonical, lane_roads, filtered)
    sparse = {road["id"]: (road["length"], road["exit_lanes"]) for road in lane_roads.values()}
    graph = dense_graph(sparse, tuple(sparse))
    meta = canonical.metadata
    # The existing writer defines the little-endian layout and ordered optional sections.
    projection = dict(
        agents=[], roads=roads, traffic=traffic, objects=[], lane_graph=graph,
        scenario_id=_label(meta.source.scenario_id or artifact_id, 128),
        dataset_name=_label("womd", 32), log_length=0, log_dt=0.0,
        objects_of_interest=[], tracks_to_predict=[], has_phase_section=False,
        has_width_section=False, has_zone_section=False,
    )
    index = BinIndexMapping(meta.schema_version, meta.map_id, meta.source.scenario_id, artifact_id,
                            tuple(road_indices), traffic_ids, (), tuple(sparse))
    notes = dict(filtered_features=filtered, dropped_connections=dropped, endpoint_gap_anomalies=anomalies,
                 removed_duplicate_points=removed_points, simplified_features=simplified,
                 max_merged_arc_m=MAX_MERGED_ARC_M if tolerance else None)
    return projection, index, notes
