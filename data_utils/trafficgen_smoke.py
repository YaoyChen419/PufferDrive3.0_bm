"""Offline TrafficGen smoke bridge for native 91-frame WOMD scenarios.

Run prepare/export in the existing converter environment and generate in an
isolated TrafficGen environment. Never use generated smoke scenes as a final
training set without geometric, physical and risk validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

FRAMES = 91


def prepare(args):
    from tools.waymo_converter.source import read_scenario

    scene = read_scenario(args.input, args.record)
    if args.scenario_id and scene.scenario_id != args.scenario_id:
        raise ValueError(f"Expected {args.scenario_id}, got {scene.scenario_id}")
    if len(scene.timestamps_seconds) != FRAMES:
        raise ValueError("Expected a 91-frame scenario")
    with args.output.open("xb") as f:
        f.write(scene.SerializeToString())
    print(scene.scenario_id)


def generate(args):
    # Upstream trans20 is a preprocessing module, not its fixed-size CLI.
    root = args.trafficgen.resolve() / "trafficgen"
    sys.path.insert(0, str(root / "utils"))
    sys.path.insert(0, str(root.parent))
    import torch
    import random
    from torch.utils.data import default_collate
    from trafficgen.utils import config, trans20
    from trafficgen.traffic_generator.traffic_generator import TrafficGen
    from trafficgen.traffic_generator.utils.data_utils import process_data_to_internal_format
    from trafficgen.init.utils.init_dataset import WaymoAgent

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    scene = trans20.scenario_pb2.Scenario()
    scene.ParseFromString(args.input.read_bytes())
    if len(scene.timestamps_seconds) != FRAMES or len(scene.dynamic_map_states) != FRAMES:
        raise ValueError("Expected 91 aligned actor and signal frames")
    sdc = scene.tracks[scene.sdc_track_index]
    if not all(s.valid for s in sdc.states):
        raise ValueError("Smoke test requires an entirely valid logged SDC trajectory")
    trans20.BATCH_SIZE = FRAMES
    trans20.SAMPLE_NUM = 10
    lane, center = trans20.extract_map(scene.map_features)
    trans20.SAMPLE_NUM = 10**9
    raw_lane, _ = trans20.extract_map(scene.map_features)
    raw = dict(all_agent=trans20.extract_tracks(scene.tracks, scene.sdc_track_index),
               traffic_light=trans20.extract_dynamic(scene.dynamic_map_states),
               lane=lane, unsampled_lane=raw_lane, center_info=center)
    case = process_data_to_internal_format(raw)[0]
    cfg = config.load_config_init("local")
    cfg["device"] = args.device
    # Use upstream inference methods without the 190-frame file/GIF pipeline.
    from trafficgen.init.model.tg_init import initializer
    from trafficgen.act.model.tg_act import actuator
    tg = TrafficGen.__new__(TrafficGen)
    tg.cfg = cfg
    ckpt = root / "traffic_generator" / "ckpt"
    tg.init_model = initializer.load_from_checkpoint(str(ckpt / "init.ckpt"), map_location="cpu").to(args.device).eval()
    tg.act_model = actuator.load_from_checkpoint(str(ckpt / "act.ckpt"), map_location="cpu").to(args.device).eval()
    # Collate the numerical model inputs only; signal lists are variable-length.
    batch = default_collate([{k: v for k, v in case.items() if k != "other"}])
    with torch.no_grad():
        placed = tg.place_vehicles_for_single_scenario(batch, context_num=1)
        agents, mask = WaymoAgent.from_list_to_array(placed["agent"])
        other = case["other"]
        pred = tg.inference_control(dict(all_agent=agents, agent_mask=mask,
                                         lane=other["lane"], traf=other["traf"],
                                         gt_agent=other["gt_agent"]),
                                    ego_gt=True, length=FRAMES, per_time=20)
    if pred.shape[0] != FRAMES or pred.shape[1] < 2 or not np.isfinite(pred[..., :7]).all():
        raise ValueError("Invalid generated trajectory tensor")
    # Upstream coordinates are relative to source SDC at frame zero.
    origin = np.array([sdc.states[0].center_x, sdc.states[0].center_y])
    yaw = sdc.states[0].heading
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    pred[..., :2] = pred[..., :2] @ rot.T + origin
    pred[..., 2:4] = pred[..., 2:4] @ rot.T
    pred[..., 4] = (pred[..., 4] + yaw + np.pi) % (2 * np.pi) - np.pi
    expected = np.array([[s.center_x, s.center_y] for s in sdc.states])
    if not np.allclose(pred[:, 0, :2], expected, atol=0.05, rtol=0):
        raise ValueError("SDC round-trip coordinate mismatch")
    with args.output.open("xb") as f:
        np.savez_compressed(f, trajectories=pred, source_id=scene.scenario_id,
                            source_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                            seed=args.seed)
    print(f"{scene.scenario_id}: generated {pred.shape[1]-1} vehicles")


def export(args):
    from tools.waymo_converter.source import read_scenario
    from scipy.spatial import cKDTree

    scene = read_scenario(args.input, 0)
    with np.load(args.prediction, allow_pickle=False) as result:
        pred = result["trajectories"]
        seed = int(result["seed"])
        if str(result["source_id"]) != scene.scenario_id or str(result["source_sha256"]) != hashlib.sha256(args.input.read_bytes()).hexdigest():
            raise ValueError("Prediction and source scenario mismatch")
    if pred.ndim != 3 or pred.shape[0] != FRAMES or pred.shape[1] < 2 or pred.shape[2] < 7 or not np.isfinite(pred).all():
        raise ValueError("Unexpected prediction tensor")
    original_id = scene.scenario_id
    sdc = scene.tracks[scene.sdc_track_index]
    expected = np.array([[s.center_x, s.center_y] for s in sdc.states])
    if not np.allclose(pred[:, 0, :2], expected, atol=0.05, rtol=0):
        raise ValueError("SDC trajectory mismatch")
    # Preserve SDC, original non-vehicle actors and the complete original map.
    # Vehicle placement generation replaces the original non-SDC vehicle set.
    kept = [sdc] + [t for i, t in enumerate(scene.tracks) if i != scene.sdc_track_index and t.object_type != 1]
    copies = []
    for track in kept:
        copy = type(track)()
        copy.CopyFrom(track)
        copies.append(copy)
    used_ids = {t.id for t in scene.tracks}
    del scene.tracks[:]
    scene.tracks.extend(copies)
    scene.sdc_track_index = 0
    # References to replaced source vehicles are no longer valid.
    del scene.objects_of_interest[:]
    del scene.tracks_to_predict[:]
    target = scene.tracks_to_predict.add()
    target.track_index = 0
    # TrafficGen predicts planar states. Approximate height from the nearest
    # original lane point; this is only a visualization/bridge smoke test.
    lane_xyz = np.array([(p.x, p.y, p.z) for feat in scene.map_features
                         if feat.HasField("lane") for p in feat.lane.polyline])
    if not len(lane_xyz):
        raise ValueError("No lane geometry for elevation")
    tree = cKDTree(lane_xyz[:, :2])
    next_id = 1
    for j in range(1, pred.shape[1]):
        traj = pred[:, j, :]
        if np.any(traj[:, 5:7] <= 0):
            raise ValueError("Invalid generated vehicle dimensions")
        while next_id in used_ids:
            next_id += 1
        track = scene.tracks.add()
        track.id = next_id
        used_ids.add(next_id)
        track.object_type = 1
        _, nearest = tree.query(traj[:, :2])
        for row, idx in zip(traj, nearest):
            state = track.states.add()
            state.center_x, state.center_y = map(float, row[:2])
            state.center_z = float(lane_xyz[idx, 2] + 0.75)
            state.velocity_x, state.velocity_y = map(float, row[2:4])
            state.heading, state.length, state.width = map(float, row[4:7])
            state.height = 1.5
            state.valid = True
    scene.scenario_id = hashlib.sha256(f"trafficgen:{original_id}:{seed}".encode()).hexdigest()[:16]
    with args.output.open("xb") as f:
        f.write(scene.SerializeToString())
    print(json.dumps(dict(source_id=original_id, generated_id=scene.scenario_id,
                          seed=seed, generated_vehicles=pred.shape[1]-1,
                          smoke_only=True)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    for name, func in (("prepare", prepare), ("generate", generate), ("export", export)):
        p = sub.add_parser(name)
        p.add_argument("input", type=Path)
        p.add_argument("--output", type=Path, required=True)
        p.set_defaults(func=func)
        if name == "prepare":
            p.add_argument("--record", type=int, default=0)
            p.add_argument("--scenario-id")
        elif name == "generate":
            p.add_argument("--trafficgen", type=Path, required=True)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        else:
            p.add_argument("--prediction", type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
