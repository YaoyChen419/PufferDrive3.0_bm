"""Source-side filtering of standard 91-frame WOMD scenes."""

import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree, get_x, get_y, intersection, linestrings, point_on_surface

FRAME_COUNT = 91
INIT_FRAME = 10
NOMINAL_DT_S = 0.1
NATIVE_DT_TOLERANCE = 0.0001
MAX_TIMING_DRIFT_S = 0.001
_EDGE_LAYER_TOLERANCE_M = 0.2
DEFAULT_SCREENING = {
    "max_edge_z_span_m": 4.0,
    "max_crossing_layer_gap_m": 2.0,
    "min_start_vehicles": 12,
}

def maximum_crossing_layer_gap(proto):
    segments, lanes = [], []
    for feature in proto.map_features:
        if not feature.HasField("lane") or feature.lane.type not in (1, 2):
            continue
        points = np.array([(p.x, p.y, p.z) for p in feature.lane.polyline]).reshape(-1, 3)
        for a, b in zip(points, points[1:]):
            if np.linalg.norm(b[:2] - a[:2]) > 1e-6:
                segments.append((a, b))
                lanes.append(feature.id)
    if not segments:
        return None
    segments = np.asarray(segments)
    lanes = np.asarray(lanes)
    xy = linestrings(segments[:, :, :2])
    a, b = STRtree(xy).query(xy, predicate="intersects")
    pairs = (a < b) & (lanes[a] != lanes[b])
    a, b = a[pairs], b[pairs]
    if not len(a):
        return 0.0
    overlap = point_on_surface(intersection(xy[a], xy[b]))
    point = np.column_stack((get_x(overlap), get_y(overlap)))
    z = []
    for indices in (a, b):
        start, end = segments[indices, 0], segments[indices, 1]
        delta = end - start
        ratio = np.sum((point - start[:, :2]) * delta[:, :2], axis=1) / np.sum(delta[:, :2] ** 2, axis=1)
        z.append(start[:, 2] + np.clip(ratio, 0, 1) * delta[:, 2])
    return float(np.max(np.abs(z[0] - z[1])))



def road_edge_polylines(proto):
    return [np.asarray([(p.x, p.y, p.z) for p in feature.road_edge.polyline], dtype=np.float32).reshape(-1, 3)
            for feature in proto.map_features if feature.HasField("road_edge")]


def _stacked_road_edges(edge_points):
    # Match the source-side float32 predicate, including its exclusion of identical XY.
    tolerance = np.float32(_EDGE_LAYER_TOLERANCE_M)
    xy = edge_points[:, :2]
    candidates = cKDTree(xy).query_pairs(float(np.nextafter(tolerance, np.float32(np.inf))), output_type="ndarray")
    a, b = candidates.T
    xy_distance = np.linalg.norm(xy[a] - xy[b], axis=1)
    return bool(np.any((xy_distance > 0) & (xy_distance < tolerance)
                       & (np.abs(edge_points[a, 2] - edge_points[b, 2]) > tolerance)))


def screen(proto, settings):
    times = np.asarray(proto.timestamps_seconds)
    row = dict(scenario=proto.scenario_id, frames=len(times))
    if len(times) != FRAME_COUNT or any(len(track.states) != FRAME_COUNT for track in proto.tracks):
        return row, "unsupported_frame_count"
    if not proto.HasField("sdc_track_index") or not 0 <= proto.sdc_track_index < len(proto.tracks):
        return row, "sdc_index"
    sdc = proto.tracks[proto.sdc_track_index]
    vehicles = sum(track.object_type == 1 and track.states[INIT_FRAME].valid for track in proto.tracks)
    row.update(vehicles_at_frame_10=vehicles, sdc_track_id=sdc.id, sdc_index=proto.sdc_track_index)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return row, "native_bin_timebase"
    dt = float((times[-1] - times[0]) / (len(times) - 1))
    drift = float(np.max(np.abs(times - times[0] - np.arange(FRAME_COUNT) * dt)))
    row.update(dt_s=dt, source_dt_s=dt, source_dt_offset_s=dt - NOMINAL_DT_S,
               uniform_timebase_max_drift_s=drift)
    if drift > MAX_TIMING_DRIFT_S:
        return row, "native_bin_timebase"
    if vehicles < settings["min_start_vehicles"] or sdc.object_type != 1 or not sdc.states[INIT_FRAME].valid:
        return row, "insufficient_starting_vehicles"
    edges = road_edge_polylines(proto)
    edge_z = np.array([p.z for feature in proto.map_features if feature.HasField("road_edge")
                       for p in feature.road_edge.polyline])
    if not edge_z.size or not np.isfinite(edge_z).all():
        return row, "missing_road_edges"
    edge_points = np.concatenate(edges)
    if not np.isfinite(edge_points).all():
        return row, "nonfinite_road_edge"
    if _stacked_road_edges(edge_points):
        return row, "stacked_road_edge"
    row.update(road_edge_z_span_m=float(np.ptp(edge_z)), road_edge_filter_passed=True)
    if row["road_edge_z_span_m"] > settings["max_edge_z_span_m"]:
        return row, "edge_elevation_span"
    layer_gap = maximum_crossing_layer_gap(proto)
    row["max_crossing_lane_layer_gap_m"] = layer_gap
    if layer_gap is None or layer_gap > settings["max_crossing_layer_gap_m"]:
        return row, "stacked_lane_crossing"
    return row, None
