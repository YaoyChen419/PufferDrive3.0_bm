"""Canonical WOMD map and scenario contracts for Task 1.2."""

from dataclasses import dataclass
from typing import Literal, NewType, TypeAlias

Point3: TypeAlias = tuple[float, float, float]
Velocity2: TypeAlias = tuple[float, float]
WomdId = NewType("WomdId", int)
DerivedId: TypeAlias = str
UnitSystem: TypeAlias = Literal["m-rad-s"]


@dataclass(frozen=True, slots=True)
class SourceRecord:
    dataset: str
    release: str | None
    proto_revision: str
    split: str | None
    shard_uri: str | None
    record_index: int | None
    scenario_id: str | None


@dataclass(frozen=True, slots=True)
class MapFrame:
    source_axes: Literal["east-north-up"]
    target_axes: Literal["east-north-up", "local-z-up"]
    source_origin: Point3
    yaw_rad: float
    units: UnitSystem


@dataclass(frozen=True, slots=True)
class MapMetadata:
    schema_version: str
    map_id: str
    source: SourceRecord
    frame: MapFrame


@dataclass(frozen=True, slots=True)
class PointRange:
    """Endpoints in the untouched source lane polyline."""

    start_index: int | None
    end_index: int | None


@dataclass(frozen=True, slots=True)
class BoundarySegment:
    boundary_id: WomdId | None
    lane_range: PointRange
    marking_type: int | None


@dataclass(frozen=True, slots=True)
class LaneNeighbor:
    lane_id: WomdId | None
    self_range: PointRange
    neighbor_range: PointRange
    boundaries: tuple[BoundarySegment, ...]


@dataclass(frozen=True, slots=True)
class LaneWidth:
    per_point_m: tuple[float | None, ...]
    method: str
    boundary_ids: tuple[WomdId, ...]


@dataclass(frozen=True, slots=True)
class Lane:
    lane_id: WomdId
    centerline: tuple[Point3, ...]
    heading_rad: tuple[float | None, ...]
    cumulative_length_xy_m: tuple[float, ...]
    lane_type: int | None
    is_vehicle_spawnable: bool
    speed_limit_mph: float | None
    speed_limit_mps: float | None
    interpolating: bool | None
    predecessor_lanes: tuple[WomdId, ...]
    successor_lanes: tuple[WomdId, ...]
    left_neighbors: tuple[LaneNeighbor, ...]
    right_neighbors: tuple[LaneNeighbor, ...]
    left_boundaries: tuple[BoundarySegment, ...]
    right_boundaries: tuple[BoundarySegment, ...]
    width: LaneWidth | None = None
    intersection_id: DerivedId | None = None


@dataclass(frozen=True, slots=True)
class Boundary:
    boundary_id: WomdId
    kind: Literal["road_line", "road_edge"]
    source_type: int | None
    polyline: tuple[Point3, ...]


@dataclass(frozen=True, slots=True)
class BoundaryIssue:
    kind: Literal["missing_reference", "unconfirmed_coverage", "unknown_type", "invalid_geometry"]
    boundary_id: WomdId | None
    lane_id: WomdId | None
    side: Literal["left", "right"] | None
    lane_range: PointRange | None


@dataclass(frozen=True, slots=True)
class AreaFeature:
    feature_id: WomdId
    kind: Literal["crosswalk", "speed_bump", "driveway"]
    polygon: tuple[Point3, ...]


@dataclass(frozen=True, slots=True)
class StopLine:
    stop_line_id: DerivedId
    endpoints: tuple[Point3, Point3]
    approach_heading_rad: float | None
    controlled_lanes: tuple[WomdId, ...]
    method: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TrafficControl:
    traffic_control_id: DerivedId
    control_type: Literal["stop_sign"]
    controlled_lanes: tuple[WomdId, ...]
    source_feature_id: WomdId | None
    source_position: Point3 | None
    stop_line_id: DerivedId | None


@dataclass(frozen=True, slots=True)
class Intersection:
    intersection_id: DerivedId
    connected_lanes: tuple[WomdId, ...]
    associated_stop_lines: tuple[DerivedId, ...]
    associated_traffic_controls: tuple[DerivedId, ...]
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CanonicalMap:
    metadata: MapMetadata
    lanes: tuple[Lane, ...]
    boundaries: tuple[Boundary, ...]
    areas: tuple[AreaFeature, ...]
    traffic_controls: tuple[TrafficControl, ...]
    stop_lines: tuple[StopLine, ...] = ()
    intersections: tuple[Intersection, ...] | None = None
    boundary_issues: tuple[BoundaryIssue, ...] = ()


@dataclass(frozen=True, slots=True)
class TrackState:
    position: Point3 | None
    size_lwh_m: Point3 | None
    heading_rad: float | None
    velocity_xy_mps: Velocity2 | None
    valid: bool | None


@dataclass(frozen=True, slots=True)
class Track:
    track_id: WomdId
    object_type: int | None
    states: tuple[TrackState, ...]


@dataclass(frozen=True, slots=True)
class PredictionTarget:
    track_index: int | None
    difficulty: int | None


@dataclass(frozen=True, slots=True)
class LaneSignalState:
    lane_id: WomdId | None
    state: int | None
    stop_point: Point3 | None


@dataclass(frozen=True, slots=True)
class LaneSignalAssociation:
    lane_id: WomdId
    evidence_frame_indices: tuple[int, ...]
    stop_line_id: DerivedId | None


@dataclass(frozen=True, slots=True)
class ScenarioMapOverlay:
    lane_signal_associations: tuple[LaneSignalAssociation, ...]
    stop_lines: tuple[StopLine, ...] = ()


@dataclass(frozen=True, slots=True)
class CanonicalScenario:
    schema_version: str
    map_id: str
    source: SourceRecord
    timestamps_seconds: tuple[float, ...]
    current_time_index: int | None
    tracks: tuple[Track, ...]
    sdc_track_index: int | None
    objects_of_interest: tuple[WomdId, ...]
    tracks_to_predict: tuple[PredictionTarget, ...]
    dynamic_map_states: tuple[tuple[LaneSignalState, ...], ...]
    map_overlay: ScenarioMapOverlay | None = None


@dataclass(frozen=True, slots=True)
class BinRoadIndex:
    road_idx: int
    source_feature_id: WomdId
    source_range: PointRange | None


@dataclass(frozen=True, slots=True)
class BinIndexMapping:
    schema_version: str
    map_id: str
    scenario_id: str | None
    artifact_id: str
    roads: tuple[BinRoadIndex, ...]
    traffic_by_index: tuple[DerivedId, ...]
    agents_by_index: tuple[WomdId, ...]
    graph_road_indices: tuple[int, ...]
