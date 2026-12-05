"""Source-side filtering of standard 91-frame WOMD scenes."""

import numpy as np
from shapely import STRtree, get_x, get_y, intersection, linestrings, point_on_surface

from data_utils.womd_to_opengigaflow3_map import MAX_TIMING_DRIFT_S

FRAME_COUNT = 91
INIT_FRAME = 10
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



def screen(proto, settings, convert_waymo_scenario, convert_map_features, source_name):
    times = np.asarray(proto.timestamps_seconds)
    row = dict(scenario=proto.scenario_id, frames=len(times))
    if len(times) != FRAME_COUNT or any(len(track.states) != FRAME_COUNT for track in proto.tracks):
        return row, "unsupported_frame_count"
    if not proto.HasField("sdc_track_index") or not 0 <= proto.sdc_track_index < len(proto.tracks):
        return row, "sdc_index"
    sdc = proto.tracks[proto.sdc_track_index]
    vehicles = sum(track.object_type == 1 and track.states[INIT_FRAME].valid for track in proto.tracks)
    dt = float((times[-1] - times[0]) / (len(times) - 1))
    drift = float(np.max(np.abs(times - times[0] - np.arange(FRAME_COUNT) * dt)))
    row.update(vehicles_at_frame_10=vehicles, sdc_track_id=sdc.id, sdc_index=proto.sdc_track_index)
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or drift > MAX_TIMING_DRIFT_S:
        return row, "native_bin_timebase"
    row.update(dt_s=dt, uniform_timebase_max_drift_s=drift)
    if vehicles < settings["min_start_vehicles"] or sdc.object_type != 1 or not sdc.states[INIT_FRAME].valid:
        return row, "insufficient_starting_vehicles"
    old_id = proto.scenario_id
    try:
        proto.scenario_id = f"{old_id}|{source_name}"
        unified = convert_waymo_scenario(proto, "source-protobuf")
    finally:
        proto.scenario_id = old_id
    roads, _ = convert_map_features(unified["static_map_elements"])
    if roads is None:
        return row, "spiced_stacked_road_edge"
    edge_z = np.array([p.z for feature in proto.map_features if feature.HasField("road_edge")
                       for p in feature.road_edge.polyline])
    if not edge_z.size or not np.isfinite(edge_z).all():
        return row, "missing_road_edges"
    row.update(road_edge_z_span_m=float(np.ptp(edge_z)), spiced_road_filter_passed=True)
    if row["road_edge_z_span_m"] > settings["max_edge_z_span_m"]:
        return row, "edge_elevation_span"
    layer_gap = maximum_crossing_layer_gap(proto)
    row["max_crossing_lane_layer_gap_m"] = layer_gap
    if layer_gap is None or layer_gap > settings["max_crossing_layer_gap_m"]:
        return row, "stacked_lane_crossing"
    return row, None
