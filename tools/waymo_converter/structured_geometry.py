"""Lane widths and signal stop lines for the native replay BIN."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np
from shapely.geometry import LineString, Point
from py123d.datatypes.map_objects import RoadEdge
from py123d.geometry import Polyline3D
from py123d.geometry.utils.units import mph_to_mps
from py123d.parser.wod.utils.wod_boundary_utils import WaymoLaneData, fill_lane_boundaries
from py123d.parser.wod.utils.wod_constants import WAYMO_LANE_TYPE_CONVERSION, WAYMO_ROAD_EDGE_TYPE_CONVERSION

DEFAULT_HALF_WIDTH_M = 3.7 / 2
MAX_SIDE_WIDTH_M = 7
MIN_SIDE_WIDTH_M = 0.25
MAX_HEIGHT_GAP_M = 1
MAX_POINT_DRIFT_M = 0.30
MAX_STOP_CENTER_OFFSET_M = 1.0
MAX_APPROACH_JOIN_GAP_M = 0.35
MAX_STOP_ENDPOINT_LONGITUDINAL_GAP_M = 0.35
MIN_STOP_LONGITUDINAL_ALIGNMENT = math.cos(math.radians(35))
SIGNAL_STATE = {None: 0, 0: 0, 1: 1, 2: 2, 3: 3, 4: 1, 5: 2, 6: 3, 7: 0, 8: 0}


@dataclass
class BoundaryHit:
    point: tuple
    distance_m: float
    kind: str
    source_id: int | None = None
    endpoint_offset_m: float = 0.0


def _crossing(line, xyz, lateral, sign, kind, source=None, aligned=False):
    origin = np.asarray(xyz)
    vector = np.asarray(lateral) * sign
    ray = LineString([origin[:2], origin[:2] + MAX_SIDE_WIDTH_M * vector])
    hit = ray.intersection(line)
    points = [hit] if hit.geom_type == "Point" else getattr(hit, "geoms", ())
    candidates = []
    for position in points:
        if position.is_empty or position.geom_type != "Point":
            continue
        distance = ray.project(position)
        if distance < MIN_SIDE_WIDTH_M:
            continue
        along = line.project(position)
        projected = line.interpolate(along)
        if abs(projected.z - xyz[2]) > MAX_HEIGHT_GAP_M:
            continue
        before = line.interpolate(max(0, along - 0.25))
        after = line.interpolate(min(line.length, along + 0.25))
        direction = np.array([after.x - before.x, after.y - before.y])
        norm = np.linalg.norm(direction)
        if aligned and (norm == 0 or abs(direction @ vector) / norm > math.sqrt(1 - MIN_STOP_LONGITUDINAL_ALIGNMENT**2)):
            continue
        candidates.append(BoundaryHit((projected.x, projected.y, projected.z), distance, kind, source))
    if aligned and not candidates:
        # A real marking may end slightly before the stopping cross-section.
        for arc, index in ((0, 0), (line.length, -1)):
            x, y, z = line.coords[index]
            delta = np.array([x, y]) - origin[:2]
            lateral_m = delta @ vector
            longitudinal_m = abs(delta @ [-vector[1], vector[0]])
            if (MIN_SIDE_WIDTH_M <= lateral_m <= MAX_SIDE_WIDTH_M
                    and longitudinal_m <= MAX_STOP_ENDPOINT_LONGITUDINAL_GAP_M
                    and abs(z - xyz[2]) <= MAX_HEIGHT_GAP_M):
                other = line.interpolate(0.25 if index == 0 else max(0, arc - 0.25))
                tangent = np.array([other.x - x, other.y - y])
                length = np.linalg.norm(tangent)
                if length > 0 and abs(tangent @ [-vector[1], vector[0]]) / length >= MIN_STOP_LONGITUDINAL_ALIGNMENT:
                    candidates.append(BoundaryHit((x, y, z), float(lateral_m), kind, source, float(longitudinal_m)))
    return min(candidates, key=lambda point: point.distance_m, default=None)


def _source_hits(lane, index, xyz, lateral, boundaries, aligned=False):
    result = []
    for relations, sign in ((lane.left_boundaries, 1), (lane.right_boundaries, -1)):
        hits = []
        for relation in relations:
            low, high = relation.lane_range.start_index, relation.lane_range.end_index
            boundary = boundaries.get(relation.boundary_id)
            if boundary is None or low is None or high is None or not low <= index <= high:
                continue
            hit = _crossing(boundary[1], xyz, lateral, sign, boundary[0], relation.boundary_id, aligned)
            if hit:
                hits.append(hit)
        result.append(min(hits, key=lambda hit: hit.distance_m, default=None))
    return result


def _py_lanes(canonical):
    return {lane.lane_id: WaymoLaneData(lane.lane_id, Polyline3D.from_array(np.asarray(lane.centerline)),
                                      list(lane.predecessor_lanes), list(lane.successor_lanes),
                                      lane.speed_limit_mps, WAYMO_LANE_TYPE_CONVERSION[lane.lane_type], [], [])
            for lane in canonical.lanes if lane.lane_type in WAYMO_LANE_TYPE_CONVERSION
            and len(lane.centerline) >= 2 and lane.cumulative_length_xy_m[-1] > 0}


def apply_widths(canonical, roads, mapping):
    boundaries = {}
    local_edges = []
    for boundary in canonical.boundaries:
        kind, source_type, points = boundary.kind, boundary.source_type, boundary.polyline
        if len(points) < 2 or len({point[:2] for point in points}) < 2:
            continue
        if not (source_type in (1, 2) if kind == "road_edge" else source_type in range(1, 9)):
            continue
        boundaries[boundary.boundary_id] = (kind, LineString(points))
        if kind == "road_edge":
            local_edges.append(RoadEdge(boundary.boundary_id, WAYMO_ROAD_EDGE_TYPE_CONVERSION[source_type],
                                        Polyline3D.from_array(np.asarray(points))))
    lane_data = _py_lanes(canonical)
    fill_lane_boundaries(lane_data, [], local_edges)
    lanes = {lane.lane_id: lane for lane in canonical.lanes}
    quality = {}
    for entry in mapping.roads:
        lane = lanes.get(entry.source_feature_id)
        if lane is None:
            continue
        data = lane_data.get(lane.lane_id)
        estimates = [LineString(way.array) if way is not None else None
                     for way in (data.left_boundary, data.right_boundary)] if data else [None, None]
        road = roads[entry.road_idx]
        widths, provenance = [], []
        start = 0
        for xyz, heading in zip(zip(road["x"], road["y"], road["z"]), road["headings"]):
            index = lane.centerline.index(xyz, start)
            start = index + 1
            lateral = (-math.sin(heading), math.cos(heading))
            measured = _source_hits(lane, index, xyz, lateral, boundaries)
            for side, (estimate, sign) in enumerate(zip(estimates, (1, -1))):
                if measured[side] is None and estimate is not None:
                    hit = _crossing(estimate, xyz, lateral, sign, "py123d_estimate")
                    if hit is not None and abs(hit.distance_m - DEFAULT_HALF_WIDTH_M) > 0.05:
                        measured[side] = hit
                if measured[side] is None:
                    measured[side] = BoundaryHit(xyz, DEFAULT_HALF_WIDTH_M, "default")
            widths.append(sum(hit.distance_m for hit in measured))
            provenance.append([dict(kind=hit.kind, source_id=hit.source_id) for hit in measured])
        road["widths"] = widths
        quality[str(lane.lane_id)] = provenance
        if lane.speed_limit_mph is not None and lane.speed_limit_mph > 0:
            road["speed_limit"] = mph_to_mps(lane.speed_limit_mph)
    return boundaries, quality


def _stop_line(lane, points, boundaries, predecessors):
    if not points:
        return None, "missing_stop_point"
    point = np.median(points, axis=0)
    if np.max(np.linalg.norm(np.asarray(points) - point, axis=1)) > MAX_POINT_DRIFT_M:
        return None, "time_varying_stop_point"
    center = LineString(lane.centerline)
    projected = center.interpolate(center.project(Point(point)))
    index = int(np.argmin(np.linalg.norm(np.asarray(lane.centerline)[:, :2] - [projected.x, projected.y], axis=1)))
    if (Point(point).distance(projected) > MAX_STOP_CENTER_OFFSET_M
            or abs(point[2] - projected.z) > MAX_HEIGHT_GAP_M):
        return None, "stop_point_off_lane"
    heading = lane.heading_rad[index]
    position = (projected.x, projected.y, projected.z)
    lateral = (-math.sin(heading), math.cos(heading))
    hits = _source_hits(lane, index, position, lateral, boundaries, aligned=True)
    approach_id = None
    if None in hits and center.project(Point(point)) <= MAX_APPROACH_JOIN_GAP_M:
        approaches = [parent for parent in predecessors if len(parent.centerline) >= 2
                      and math.dist(parent.centerline[-1], lane.centerline[0]) <= MAX_APPROACH_JOIN_GAP_M
                      and math.cos(parent.heading_rad[-1] - heading) >= MIN_STOP_LONGITUDINAL_ALIGNMENT]
        if len(approaches) == 1:
            approach = approaches[0]
            upstream = _source_hits(approach, len(approach.centerline) - 1, position, lateral,
                                    boundaries, aligned=True)
            hits = [direct or inherited for direct, inherited in zip(hits, upstream)]
            approach_id = approach.lane_id
    if None in hits or hits[0].source_id == hits[1].source_id:
        return None, "missing_two_distinct_source_boundaries"
    return dict(stop_line=(*hits[0].point, *hits[1].point), heading=heading,
                evidence=[hit.source_id for hit in hits], source_approach_lane=approach_id,
                endpoint_along_offsets_m=[hit.endpoint_offset_m for hit in hits]), None


def apply_signals(canonical, scenario, projection, mapping, boundaries):
    grouped = defaultdict(dict)
    issues = []
    roads = {entry.source_feature_id: entry.road_idx for entry in mapping.roads}
    lanes = {lane.lane_id: lane for lane in canonical.lanes}
    for frame, states in enumerate(scenario.dynamic_map_states):
        for item in states:
            if item.lane_id is None:
                issues.append(dict(frame=frame, reason="missing_signal_lane_id"))
                continue
            old = grouped[item.lane_id].get(frame)
            if old and old != item:
                raise ValueError(f"Conflicting signal records at lane {item.lane_id}, frame {frame}")
            grouped[item.lane_id][frame] = item
    signals = []
    for lane_id, states in sorted(grouped.items()):
        if lane_id not in roads or lane_id not in lanes:
            issues.append(dict(lane_id=lane_id, reason="signal_lane_not_exported"))
            continue
        points = [state.stop_point for state in states.values() if state.stop_point is not None]
        lane = lanes[lane_id]
        native = projection["roads"][roads[lane_id]]
        predecessors = [lanes[parent] for parent in lane.predecessor_lanes if parent in roads
                        and roads[parent] in native["entry_lanes"]]
        geometry, failure = _stop_line(lane, points, boundaries, predecessors)
        if failure:
            issues.append(dict(lane_id=lane_id, reason=failure))
            continue
        raw = Counter(str(item.state) for item in states.values())
        timeline = [SIGNAL_STATE.get(states[frame].state, 0) if frame in states else 0
                    for frame in range(projection["log_length"])]
        data = dict(id=len(projection["traffic"]), type=1, heading=geometry["heading"],
                    stop_line=geometry["stop_line"], states=timeline, controlled_lanes=[roads[lane_id]],
                    junction_id=-1, phase_idx=-1)
        signals.append(dict(feature_id=f"signal_lane:{lane_id}", lane_id=lane_id, traffic_idx=data["id"],
                            source_boundaries=geometry["evidence"], source_approach_lane=geometry["source_approach_lane"],
                            stop_endpoint_along_offsets_m=geometry["endpoint_along_offsets_m"], raw_states=dict(raw)))
        projection["traffic"].append(data)
    for item in projection["traffic"]:
        item.setdefault("junction_id", -1)
        item.setdefault("phase_idx", -1)
    return signals, issues
