"""Read one WOMD Scenario and preserve its static and dynamic data separately."""

from collections import defaultdict
import math
import struct

from waymo.canonical_schema.models import (
    AreaFeature, Boundary, BoundaryIssue, BoundarySegment, CanonicalMap, CanonicalScenario,
    Lane, LaneNeighbor, LaneSignalAssociation, LaneSignalState, MapFrame, MapMetadata, PointRange,
    PredictionTarget, ScenarioMapOverlay, SourceRecord, Track, TrackState, TrafficControl,
)

SCHEMA_VERSION = "1.0.0"
MPH_TO_MPS = 0.44704
SPAWNABLE_LANE_TYPES = (1, 2)
COORDINATE_FIELDS = ("x", "y", "z")


def read_scenario(path, record_index):
    try:
        from waymo_open_dataset.protos.scenario_pb2 import Scenario
    except ImportError as exc:
        raise RuntimeError("Use the official WOMD Scenario bindings described in 06_converter_implementation.md") from exc
    if path.suffix == ".pb":
        if record_index != 0:
            raise ValueError("A serialized Scenario .pb has only record 0")
        payload = path.read_bytes()
    else:
        with path.open("rb") as stream:
            size = path.stat().st_size
            for index in range(record_index + 1):
                header = stream.read(12)
                if len(header) != 12:
                    raise ValueError(f"TFRecord record {index} has no complete header")
                length = struct.unpack_from("<Q", header)[0]
                if length == 0 or length + 4 > size - stream.tell():
                    raise ValueError(f"TFRecord record {index} has an invalid payload length")
                if index == record_index:
                    payload = stream.read(length)
                else:
                    stream.seek(length + 4, 1)
    scenario = Scenario.FromString(payload)
    if not scenario.scenario_id or not scenario.map_features:
        raise ValueError("Expected a WOMD Scenario with an ID and map features")
    return scenario


def present(message, name):
    return getattr(message, name) if message.HasField(name) else None


def finite_scalar(value):
    return value if value is not None and math.isfinite(value) else None


def vector(message, names):
    values = tuple(finite_scalar(present(message, name)) for name in names)
    return values if None not in values else None


def local_point(point, origin):
    return tuple(value - offset for value, offset in zip(point, origin, strict=True)) if point is not None else None


def select_origin(scenario):
    step = present(scenario, "current_time_index")
    sdc = present(scenario, "sdc_track_index")
    if sdc is not None and 0 <= sdc < len(scenario.tracks):
        states = scenario.tracks[sdc].states
        if step is not None and 0 <= step < len(states) and states[step].valid:
            point = vector(states[step], ("center_x", "center_y", "center_z"))
            if point is not None:
                return point
    for feature in scenario.map_features:
        if feature.WhichOneof("feature_data") == "lane":
            for point in feature.lane.polyline:
                coords = vector(point, COORDINATE_FIELDS)
                if coords is not None:
                    return coords
    raise ValueError("No valid SDC origin or lane point")


def polyline(points, origin):
    coords = [local_point(vector(point, COORDINATE_FIELDS), origin) for point in points]
    # Preserve the point-index contract. A missing point invalidates the entire export geometry.
    return tuple(coords) if None not in coords else ()


def lane_geometry(points):
    if not points:
        return (), ()
    headings = []
    lengths = [0.0]
    for a, b in zip(points, points[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        distance = math.hypot(dx, dy)
        headings.append(math.atan2(dy, dx) if distance else None)
        lengths.append(lengths[-1] + distance)
    headings.append(None)
    next_heading = None
    for i in reversed(range(len(headings))):
        if headings[i] is not None:
            next_heading = headings[i]
        else:
            headings[i] = next_heading
    last_heading = None
    for i, value in enumerate(headings):
        if value is None:
            headings[i] = last_heading
        else:
            last_heading = value
    return tuple(headings), tuple(lengths)


def boundary_segment(value):
    return BoundarySegment(present(value, "boundary_feature_id"),
                           PointRange(present(value, "lane_start_index"), present(value, "lane_end_index")),
                           present(value, "boundary_type"))


def neighbor(value):
    return LaneNeighbor(
        present(value, "feature_id"),
        PointRange(present(value, "self_start_index"), present(value, "self_end_index")),
        PointRange(present(value, "neighbor_start_index"), present(value, "neighbor_end_index")),
        tuple(map(boundary_segment, value.boundaries)),
    )


def build_lane(feature, origin):
    lane = feature.lane
    points = polyline(lane.polyline, origin)
    headings, lengths = lane_geometry(points)
    speed_mph = finite_scalar(present(lane, "speed_limit_mph"))
    lane_type = present(lane, "type")
    vertical_jump = any(a[:2] == b[:2] and a[2] != b[2] for a, b in zip(points, points[1:]))
    spawnable = lane_type in SPAWNABLE_LANE_TYPES and bool(lengths and lengths[-1] > 0) and not vertical_jump
    return Lane(
        feature.id, points, headings, lengths, lane_type, spawnable, speed_mph,
        speed_mph * MPH_TO_MPS if speed_mph is not None and speed_mph > 0 else None,
        present(lane, "interpolating"), tuple(lane.entry_lanes), tuple(lane.exit_lanes),
        tuple(map(neighbor, lane.left_neighbors)), tuple(map(neighbor, lane.right_neighbors)),
        tuple(map(boundary_segment, lane.left_boundaries)), tuple(map(boundary_segment, lane.right_boundaries)),
    )


def build_map(scenario, source, origin):
    lanes, boundaries, areas, controls, issues, unsupported = [], [], [], [], [], []
    seen_ids = set()
    for feature in scenario.map_features:
        if not feature.HasField("id") or feature.id in seen_ids:
            raise ValueError(f"Missing or duplicate source MapFeature ID {feature.id}")
        seen_ids.add(feature.id)
        kind = feature.WhichOneof("feature_data")
        if kind == "lane":
            lanes.append(build_lane(feature, origin))
        elif kind in ("road_line", "road_edge"):
            value = getattr(feature, kind)
            boundary = Boundary(feature.id, kind, present(value, "type"), polyline(value.polyline, origin))
            boundaries.append(boundary)
            if len(boundary.polyline) < 2:
                issues.append(BoundaryIssue("invalid_geometry", feature.id, None, None, None))
            if boundary.source_type not in (range(1, 9) if kind == "road_line" else (1, 2)):
                issues.append(BoundaryIssue("unknown_type", feature.id, None, None, None))
        elif kind == "stop_sign":
            stop = feature.stop_sign
            controls.append(TrafficControl(f"stop_sign:{feature.id}", "stop_sign", tuple(stop.lane),
                                           feature.id, local_point(vector(stop.position, COORDINATE_FIELDS), origin), None))
        elif kind in ("crosswalk", "speed_bump", "driveway"):
            areas.append(AreaFeature(feature.id, kind, polyline(getattr(feature, kind).polygon, origin)))
        else:
            unsupported.append({"feature_id": str(feature.id), "kind": kind, "reason": "unsupported_feature_kind"})
    boundary_ids = {item.boundary_id for item in boundaries}
    for lane in lanes:
        for side, relations in (("left", lane.left_boundaries), ("right", lane.right_boundaries)):
            if not relations:
                issues.append(BoundaryIssue("unconfirmed_coverage", None, lane.lane_id, side, None))
            for segment in relations:
                if segment.boundary_id not in boundary_ids:
                    issues.append(BoundaryIssue("missing_reference", segment.boundary_id, lane.lane_id,
                                                side, segment.lane_range))
    map_id = f"womd:{source.release or 'release_unknown'}:{scenario.scenario_id}"
    frame = MapFrame("east-north-up", "east-north-up", origin, 0.0, "m-rad-s")
    return CanonicalMap(MapMetadata(SCHEMA_VERSION, map_id, source, frame), tuple(lanes), tuple(boundaries),
                        tuple(areas), tuple(controls), boundary_issues=tuple(issues)), unsupported


def build_scenario(scenario, map_id, source, origin):
    evidence = defaultdict(set)
    frames = []
    for index, frame in enumerate(scenario.dynamic_map_states):
        states = []
        for value in frame.lane_states:
            lane_id = present(value, "lane")
            if lane_id is not None:
                evidence[lane_id].add(index)
            stop_point = local_point(vector(value.stop_point, COORDINATE_FIELDS), origin)
            states.append(LaneSignalState(lane_id, present(value, "state"), stop_point))
        frames.append(tuple(states))
    tracks = []
    for track in scenario.tracks:
        if not track.HasField("id"):
            raise ValueError("WOMD Track ID is missing")
        states = tuple(
            TrackState(local_point(vector(state, ("center_x", "center_y", "center_z")), origin),
                       vector(state, ("length", "width", "height")), finite_scalar(present(state, "heading")),
                       vector(state, ("velocity_x", "velocity_y")), present(state, "valid"))
            for state in track.states
        )
        tracks.append(Track(track.id, present(track, "object_type"), states))
    overlay = ScenarioMapOverlay(tuple(
        LaneSignalAssociation(lane, tuple(sorted(indices)), None) for lane, indices in sorted(evidence.items())
    )) if evidence else None
    return CanonicalScenario(
        SCHEMA_VERSION, map_id, source, tuple(scenario.timestamps_seconds),
        present(scenario, "current_time_index"), tuple(tracks), present(scenario, "sdc_track_index"),
        tuple(scenario.objects_of_interest), tuple(
            PredictionTarget(present(item, "track_index"), present(item, "difficulty"))
            for item in scenario.tracks_to_predict
        ), tuple(frames), overlay,
    )


def build_canonical(scenario, path, record_index, proto_revision, release, split):
    source = SourceRecord("WOMD", release, proto_revision, split, path.name, record_index, scenario.scenario_id)
    origin = select_origin(scenario)
    canonical, unsupported = build_map(scenario, source, origin)
    return canonical, build_scenario(scenario, canonical.metadata.map_id, source, origin), unsupported
