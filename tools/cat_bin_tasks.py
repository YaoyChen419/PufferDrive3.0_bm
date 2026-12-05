"""Select a CAT opponent by native BIN index and export candidate task BINs.

Requires a trusted, same-source MetaDrive scene pickle for the predictor input.
The native map is never reconstructed from the MetaDrive geometry.
"""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_utils.mirror_map_bin import read_bin, write_bin

FRAME_COUNT = 91
HISTORY_COUNT = 11
DT_SECONDS = 0.1
# Same float32 acceptance rule as womd_to_opengigaflow3_map; avoid its heavy geometry imports.
NATIVE_DT_TOLERANCE_SECONDS = 0.0001
MATCH_TOLERANCE_METERS = 0.05


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_native(path):
    data = read_bin(path)
    if "waymo_identity" not in data or data["log_length"] != FRAME_COUNT:
        raise ValueError("Require a 91-frame native Waymo BIN with identity section")
    dt_seconds = data["log_dt"]
    offset_seconds = abs(np.float32(dt_seconds) - np.float32(DT_SECONDS))
    if not np.isfinite(dt_seconds) or offset_seconds > np.float32(NATIVE_DT_TOLERANCE_SECONDS):
        raise ValueError(f"BIN log_dt={dt_seconds!r} s; expected {DT_SECONDS} "
                         f"+/- {NATIVE_DT_TOLERANCE_SECONDS} s (converter tolerance)")
    return data


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def inspect_map(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    data = load_native(args.bin)
    if not 0 <= args.frame < FRAME_COUNT:
        raise ValueError(f"Frame must be between 0 and {FRAME_COUNT-1}")
    args.output.mkdir(parents=True, exist_ok=False)
    fig, axis = plt.subplots(figsize=(14, 14))
    for road in data["roads"]:
        lane = 0 <= road["type"] <= 9
        axis.plot(road["x"], road["y"], color="#bbbbbb" if lane else "#555555",
                  linewidth=.5 if lane else .8)
    rows = []
    for agent, (source_index, track_id) in zip(data["agents"], data["waymo_identity"]["tracks"]):
        columns = agent["cols"]
        valid = np.flatnonzero(columns["valid"])
        rows.append(dict(bin_index=agent["id"], source_track_index=source_index,
                         track_id=track_id, type=agent["type"], valid_frames=len(valid),
                         replay_only=bool(agent["mark_as_expert"]),
                         selected_frame=args.frame,
                         visible_at_selected_frame=bool(columns["valid"][args.frame]),
                         valid_all_frames=len(valid) == FRAME_COUNT))
        if not columns["valid"][args.frame] or agent["type"] != 1:
            continue
        frame = args.frame
        x, y, heading = (columns[key][frame] for key in ("x", "y", "h"))
        length, width = (columns[key][frame] for key in ("len", "wid"))
        corners = np.array([[length,width],[length,-width],[-length,-width],[-length,width]])/2
        rotation = np.array([[np.cos(heading),-np.sin(heading)],[np.sin(heading),np.cos(heading)]])
        color = "#169b52" if agent["id"] == data["waymo_identity"]["sdc_agent_index"] else "#2563eb"
        axis.add_patch(Polygon(corners @ rotation.T + [x,y], color=color, alpha=.7))
        axis.annotate(str(agent["id"]), (x,y), xytext=(4,5), textcoords="offset points", fontsize=9,
                      bbox=dict(facecolor="white", alpha=.8, edgecolor="none"))
    axis.set_aspect("equal")
    axis.set_title(f"BIN vehicle indices | frame {args.frame} | "
                   f"t={args.frame * data['log_dt']:.2f}s | green = original SDC")
    fig.tight_layout()
    fig.savefig(args.output / "vehicle_ids.png", dpi=180)
    plt.close(fig)
    write_json(args.output / "vehicle_ids.json", rows)
    print("Original ego BIN index:", data["waymo_identity"]["sdc_agent_index"])


def match_scene(data, scene, origin):
    scenario_id = data["scenario_id"].rstrip(b"\0").decode()
    if scene["metadata"]["scenario_id"] != scenario_id:
        raise ValueError("BIN and MetaDrive scene have different scenario IDs")
    if scene["metadata"]["track_length"] != FRAME_COUNT:
        raise ValueError("MetaDrive scene has wrong frame count")
    for agent, (_, track_id) in zip(data["agents"], data["waymo_identity"]["tracks"]):
        track = scene["tracks"].get(str(track_id))
        if track is None:
            raise ValueError(f"Missing source track {track_id}")
        valid = np.asarray(agent["cols"]["valid"], dtype=bool)
        source_valid = np.asarray(track["state"]["valid"], dtype=bool).reshape(-1)
        if not np.array_equal(valid, source_valid):
            raise ValueError(f"Track validity mismatch: {track_id}")
        native_xy = np.column_stack([agent["cols"]["x"], agent["cols"]["y"]])
        source_xy = np.asarray(track["state"]["position"])[:, :2] - origin[:2]
        if not np.allclose(native_xy[valid], source_xy[valid], atol=MATCH_TOLERANCE_METERS, rtol=0):
            raise ValueError(f"Coordinates do not match source scene: track {track_id}")


def prepare(args):
    data = load_native(args.bin)
    compatibility_path = args.compatibility or args.bin.parent / "vehicle_compatibility.json"
    compatibility = json.loads(compatibility_path.read_text())
    origin = np.asarray(compatibility["vehicle_origin_xyz"], dtype=float)
    scenario_id = data["scenario_id"].rstrip(b"\0").decode()
    if compatibility["scenario_id"] != scenario_id or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid or mismatched converter coordinate metadata")
    ego = data["waymo_identity"]["sdc_agent_index"]
    opponent = args.opponent
    if opponent == ego or not 0 <= opponent < len(data["agents"]):
        raise ValueError("Opponent must be a distinct valid BIN agent index")
    for index in (ego, opponent):
        agent = data["agents"][index]
        if agent["type"] != 1 or not all(agent["cols"]["valid"]):
            raise ValueError("Ego and opponent must both be vehicles valid throughout 91 frames")
    if data["agents"][ego]["mark_as_expert"]:
        raise ValueError("Original ego is replay-only; choose another source scene for training")
    with args.md_scene.open("rb") as handle:
        scene = pickle.load(handle)
    match_scene(data, scene, origin)
    ego_id, opponent_id = (str(data["waymo_identity"]["tracks"][index][1]) for index in (ego, opponent))
    if any(scene["tracks"][key]["type"] != "VEHICLE" for key in (ego_id, opponent_id)):
        raise ValueError("MetaDrive role type mismatch")
    scene = copy.deepcopy(scene)
    scene["metadata"]["sdc_id"] = ego_id
    scene["metadata"]["objects_of_interest"] = [ego_id, opponent_id]
    args.output.mkdir(parents=True, exist_ok=False)
    scene_directory = args.output / "scenes"
    scene_directory.mkdir()
    with (scene_directory / "0.pkl").open("wb") as handle:
        pickle.dump(scene, handle)
    shutil.copyfile(args.bin, args.output / "base.bin")
    write_json(args.output / "task.json", dict(
        scenario_id=scenario_id, ego_bin_index=ego, opponent_bin_index=opponent,
        ego_track_id=ego_id, opponent_track_id=opponent_id,
        origin_xyz=origin.tolist(), base_sha256=file_hash(args.bin),
        log_dt_seconds=float(data["log_dt"]),
        predictor_map_source="same-source MetaDrive scene; not native BIN geometry",
        training_map_source="base.bin; latest conversion supplied by user",
        source_md_scene=str(args.md_scene.resolve())))
    print("Prepared one scene:", args.output.resolve())


def boxes_overlap(first, second):
    axes = np.array([[np.cos(first[2]),np.sin(first[2])],[-np.sin(first[2]),np.cos(first[2])],
                     [np.cos(second[2]),np.sin(second[2])],[-np.sin(second[2]),np.cos(second[2])]])
    delta = np.asarray(second[:2])-first[:2]
    def radii(state):
        forward = np.array([np.cos(state[2]),np.sin(state[2])])
        left = np.array([-np.sin(state[2]),np.cos(state[2])])
        return np.abs(axes @ forward)*state[3]/2 + np.abs(axes @ left)*state[4]/2
    return bool(np.all(np.abs(axes @ delta) < radii(first)+radii(second)))


def risk_metrics(data, ego_index, opponent_index):
    opponent = data["agents"][opponent_index]["cols"]
    ego = data["agents"][ego_index]["cols"]
    xy = np.column_stack([opponent["x"],opponent["y"]])
    ego_xy = np.column_stack([ego["x"],ego["y"]])
    velocity = np.column_stack([opponent["vx"],opponent["vy"]])
    collision_counts = Counter()
    for agent in data["agents"]:
        if agent["id"] == opponent_index:
            continue
        columns = agent["cols"]
        for frame in range(HISTORY_COUNT, FRAME_COUNT):
            if not columns["valid"][frame] or not opponent["valid"][frame]:
                continue
            first = [opponent[key][frame] for key in ("x","y","h","len","wid")]
            second = [columns[key][frame] for key in ("x","y","h","len","wid")]
            if boxes_overlap(first, second):
                collision_counts[str(agent["id"])] += 1
    background = sum(count for index,count in collision_counts.items() if int(index) != ego_index)
    return dict(min_ego_center_distance_m=float(np.linalg.norm(xy-ego_xy,axis=1)[HISTORY_COUNT:].min()),
                max_speed_mps=float(np.linalg.norm(velocity,axis=1).max()),
                max_acceleration_mps2=float(np.linalg.norm(np.diff(velocity,axis=0)/data["log_dt"],axis=1).max()),
                opponent_overlap_frames_by_agent=dict(collision_counts),
                ego_overlap_frames=collision_counts[str(ego_index)],
                background_overlap_agent_frames=background)


def export_candidate(args):
    task = json.loads((args.task / "task.json").read_text())
    base = args.task / "base.bin"
    if file_hash(base) != task["base_sha256"]:
        raise ValueError("Base BIN changed after role selection")
    data = load_native(base)
    preview_report = json.loads((args.preview / "report.json").read_text())
    if preview_report["opponent_id"] != task["opponent_track_id"]:
        raise ValueError("Generated opponent ID differs from selected BIN identity")
    trajectory = np.load(args.preview / "opponent_trajectory.npy", allow_pickle=False)
    if trajectory.shape != (FRAME_COUNT,5) or not np.isfinite(trajectory).all():
        raise ValueError("Expected 91x5 finite world-coordinate CAT trajectory")
    opponent_index, ego_index = task["opponent_bin_index"], task["ego_bin_index"]
    opponent = data["agents"][opponent_index]
    origin = np.asarray(task["origin_xyz"])
    old_xy = np.column_stack([opponent["cols"]["x"],opponent["cols"]["y"]])
    local_xy = trajectory[:,:2] - origin[:2]
    if not np.allclose(local_xy[:HISTORY_COUNT],old_xy[:HISTORY_COUNT],
                       atol=MATCH_TOLERANCE_METERS, rtol=0):
        raise ValueError("CAT history differs from selected BIN; wrong scene or frame")
    baseline_metrics = risk_metrics(data, ego_index, opponent_index)
    original_sections = {key:copy.deepcopy(data[key]) for key in
                         ("roads","traffic","objects","lane_graph","waymo_identity")}
    for key, values in (("x",local_xy[:,0]),("y",local_xy[:,1]),
                        ("vx",trajectory[:,2]),("vy",trajectory[:,3]),("h",trajectory[:,4])):
        original = list(opponent["cols"][key])
        original[HISTORY_COUNT:] = values[HISTORY_COUNT:].tolist()
        opponent["cols"][key] = original
    opponent["goal"] = (local_xy[-1,0],local_xy[-1,1],opponent["cols"]["z"][-1])
    opponent["route"] = []
    opponent["route_gt_len"] = 0
    opponent["mark_as_expert"] = 1
    data["objects_of_interest"] = [ego_index, opponent_index]
    candidate_metrics = risk_metrics(data, ego_index, opponent_index)
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / "map.bin"
    write_bin(data, destination)
    actual = read_bin(destination)
    if any(actual[key] != value for key,value in original_sections.items()):
        raise RuntimeError("Map geometry, signals, objects or identity changed during task export")
    write_json(args.output / "task_report.json", dict(
        **task, base_metrics=baseline_metrics, candidate_metrics=candidate_metrics,
        candidate_sha256=file_hash(destination), training_ready=False,
        required_runtime="Opponent must use expert replay; ego must use learned policy.",
        limitations=["Candidate only; native runtime role assignment not validated.",
                     "Avoidability, offroad, rule compliance and realism not validated.",
                     "Risk measured against logged ego/background, not closed-loop ego."]))
    print("Candidate BIN saved; requires validation before training:", destination.resolve())


def audit_map(args):
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    data = load_native(args.bin)
    if not 0 <= args.frame < FRAME_COUNT:
        raise ValueError("Invalid audit frame")
    compatibility = json.loads((args.bin.parent / "vehicle_compatibility.json").read_text())
    origin = np.asarray(compatibility["vehicle_origin_xyz"], dtype=float)
    descriptor_path = Path(__file__).resolve().parent / "waymo_converter/proto/scenario.pb"
    descriptors = descriptor_pb2.FileDescriptorSet.FromString(descriptor_path.read_bytes())
    pool = descriptor_pool.DescriptorPool()
    for descriptor in descriptors.file:
        pool.Add(descriptor)
    scenario_type = message_factory.GetMessageClass(pool.FindMessageTypeByName("waymo.open_dataset.Scenario"))
    scenario = scenario_type.FromString(args.source_pb.read_bytes())
    scenario_id = data["scenario_id"].rstrip(b"\0").decode()
    if scenario.scenario_id != scenario_id or compatibility["scenario_id"] != scenario_id:
        raise ValueError("BIN, compatibility metadata and source Scenario must match")
    if len(scenario.timestamps_seconds) != FRAME_COUNT or origin.shape != (3,):
        raise ValueError("Unexpected source frame count or origin")
    rows = []
    for agent, (source_index, track_id) in zip(data["agents"], data["waymo_identity"]["tracks"]):
        track = scenario.tracks[source_index]
        if track.id != track_id or track.object_type != agent["type"]:
            raise ValueError(f"Identity/type mismatch at BIN index {agent['id']}")
        if len(track.states) != FRAME_COUNT:
            raise ValueError("Source track frame count mismatch")
        valid = np.asarray([state.valid for state in track.states], dtype=bool)
        if not np.array_equal(valid, np.asarray(agent["cols"]["valid"], dtype=bool)):
            raise ValueError(f"Validity mismatch at BIN index {agent['id']}")
        source_xyz = np.asarray([[s.center_x,s.center_y,s.center_z] for s in track.states], dtype=np.float32)
        expected_xyz = (source_xyz.astype(float)-origin).astype(np.float32)
        actual_xyz = np.column_stack([agent["cols"][key] for key in ("x","y","z")])
        max_error = float(np.max(np.abs(expected_xyz[valid]-actual_xyz[valid]))) if valid.any() else 0.
        source_h = np.asarray([s.heading for s in track.states])
        heading_delta = np.asarray(agent["cols"]["h"])-source_h
        heading_error = float(np.max(np.abs(np.arctan2(np.sin(heading_delta[valid]), np.cos(heading_delta[valid]))))) if valid.any() else 0.
        rows.append(dict(bin_index=agent["id"], track_id=int(track_id), source_track_index=source_index,
                         valid_at_frame=bool(valid[args.frame]), valid_frames=int(valid.sum()),
                         replay_only=bool(agent["mark_as_expert"]), position_error_m=max_error,
                         heading_error_rad=heading_error,
                         source_position_world=source_xyz[args.frame].astype(float).tolist(),
                         bin_position_local=actual_xyz[args.frame].tolist()))
    vehicles = [a for a in data["agents"] if a["type"] == 1 and a["cols"]["valid"][args.frame]]
    overlaps = []
    for first_index, first in enumerate(vehicles):
        for second in vehicles[first_index+1:]:
            first_box = [first["cols"][key][args.frame] for key in ("x","y","h","len","wid")]
            second_box = [second["cols"][key][args.frame] for key in ("x","y","h","len","wid")]
            if boxes_overlap(first_box, second_box):
                overlaps.append([first["id"],second["id"]])
    mismatches = [row["bin_index"] for row in rows
                  if not np.isfinite(row["position_error_m"]) or not np.isfinite(row["heading_error_rad"])
                  or row["position_error_m"] > 1e-3 or row["heading_error_rad"] > 1e-5]
    report = dict(scenario_id=scenario_id, selected_frame=args.frame,
                  visible_vehicles=len(vehicles), replay_only_visible_vehicles=sum(a["mark_as_expert"] != 0 for a in vehicles),
                  actor_source_match=not mismatches, mismatched_bin_indices=mismatches,
                  overlap_pairs_at_frame=overlaps, tracks=rows,
                  note="Checks actor identity/validity/position/heading. Does not establish road geometry correctness or duplicate-track identity.")
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps({key:value for key,value in report.items() if key != "tracks"}, indent=2))
    print("Audit report:", args.output.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--bin", type=Path, required=True)
    inspect.add_argument("--frame", type=int, default=0, help="One shared frame for all vehicles (0..90)")
    inspect.add_argument("--output", type=Path, required=True)
    select = commands.add_parser("prepare")
    select.add_argument("--bin", type=Path, required=True)
    select.add_argument("--compatibility", type=Path)
    select.add_argument("--md-scene", type=Path, required=True)
    select.add_argument("--opponent", type=int, required=True)
    select.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export")
    export.add_argument("--task", type=Path, required=True)
    export.add_argument("--preview", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("--bin", type=Path, required=True)
    audit.add_argument("--source-pb", type=Path, required=True)
    audit.add_argument("--frame", type=int, default=0)
    audit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "audit":
        audit_map(args)
    elif args.command == "inspect":
        inspect_map(args)
    elif args.command == "prepare":
        prepare(args)
    else:
        export_candidate(args)


if __name__ == "__main__":
    main()
