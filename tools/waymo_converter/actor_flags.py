"""Preserve replay-only flags for logged actors with geometry conflicts."""

import math

import numpy as np
import trimesh

_EDGE_BOX_WIDTH_M = 0.2
_EDGE_BOX_HEIGHT_M = 2.0
_MIN_SEGMENT_M = 1e-6
_UP_AXIS = (0, 0, 1)


def _oriented_box(extents, heading, center):
    pose = trimesh.transformations.rotation_matrix(heading, _UP_AXIS)
    pose[:3, 3] = center
    return trimesh.creation.box(extents, transform=pose)


def _trajectory_mesh(segments):
    boxes = []
    for start, end in segments:
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length >= _MIN_SEGMENT_M:
            heading = np.arctan2(delta[1], delta[0])
            center = start + np.array((np.cos(heading), np.sin(heading), 0.0)) * length / 2
            boxes.append(_oriented_box((length, _EDGE_BOX_WIDTH_M, _EDGE_BOX_HEIGHT_M), heading, center))
    return trimesh.util.concatenate(boxes) if boxes else None


def replay_only_tracks(proto, edge_polylines):
    initial = trimesh.collision.CollisionManager()
    paths = trimesh.collision.CollisionManager()
    edges = trimesh.collision.CollisionManager()
    road = _trajectory_mesh((start, end) for line in edge_polylines
                            for start, end in zip(line.astype(float), line[1:].astype(float)))
    if road is not None:
        edges.add_object("edges", road)
    for track in proto.tracks:
        if track.object_type not in (1, 3):
            continue
        valid = np.asarray([state.valid for state in track.states], dtype=bool)
        indices = np.flatnonzero(valid)
        if not indices.size:
            raise ValueError(f"Track {track.id} has no valid states")
        first, last = (track.states[i] for i in (indices[0], indices[-1]))
        xyz = np.asarray([(s.center_x, s.center_y, s.center_z) for s in track.states], dtype=np.float32)
        name = str(track.id)
        heading = (first.heading + math.pi) % math.tau - math.pi
        initial.add_object(name, _oriented_box((last.length, last.width, last.height), heading, xyz[indices[0]]))
        pairs = np.flatnonzero(valid[:-1] & valid[1:])
        path = _trajectory_mesh((xyz[i].astype(float), xyz[i + 1].astype(float)) for i in pairs)
        if path is not None:
            paths.add_object(name, path)
    _, overlaps = initial.in_collision_internal(return_names=True)
    _, edge_hits = initial.in_collision_other(edges, return_names=True)
    _, path_hits = paths.in_collision_other(edges, return_names=True)
    return {int(name) for pair in overlaps for name in pair} | {int(name) for name, _ in edge_hits | path_hits}
