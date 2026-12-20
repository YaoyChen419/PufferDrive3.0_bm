"""Extract verified human driving demonstrations in native Drive replay."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_utils.mirror_map_bin import read_bin, write_bin
from opengigaflow.ocean.drive.drive import Drive

# Drive constants.h: vehicle type and the first four metrics_array indices.
VEHICLE_TYPE = 1
SAFETY_METRICS = ("collision", "offroad", "red_light", "stop_sign")
COLLISION_IDX, OFFROAD_IDX, RED_LIGHT_IDX, STOP_SIGN_IDX = range(len(SAFETY_METRICS))
MIN_TRAJECTORY_METERS = 2.0


def logged_overlaps(data, agent_idx=0):
    # Compare the original oriented actor boxes before Drive's replay spawn cleanup.
    ordered = [data["agents"][agent_idx]] + data["agents"][:agent_idx] + data["agents"][agent_idx+1:]
    columns = [agent["cols"] for agent in ordered]
    x, y, z, heading, length, width, height, valid = [
        np.asarray([col[name] for col in columns]) for name in ("x", "y", "z", "h", "len", "wid", "hgt", "valid")]
    axes = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    transverse = np.stack([-axes[..., 1], axes[..., 0]], axis=-1)
    delta = np.stack([x[1:] - x[0], y[1:] - y[0]], axis=-1)
    overlap = (valid[1:] == 1) & (valid[0] == 1) & (np.abs(z[1:] - z[0]) < (height[1:] + height[0]) / 2)
    for axis in (axes[0], transverse[0], axes[1:], transverse[1:]):
        ego_radius = (np.abs((axes[0] * axis).sum(-1)) * length[0]
                      + np.abs((transverse[0] * axis).sum(-1)) * width[0]) / 2
        other_radius = (np.abs((axes[1:] * axis).sum(-1)) * length[1:]
                        + np.abs((transverse[1:] * axis).sum(-1)) * width[1:]) / 2
        overlap &= np.abs((delta * axis).sum(-1)) < ego_radius + other_radius
    return overlap.any(axis=0)


def compatible_maps(source, destination, native_reader, route_builder, stride, agents, paths=None):
    spec = importlib.util.spec_from_file_location("waymo_native_reader", native_reader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.append(str(route_builder.parent.parent))
    route_spec = importlib.util.spec_from_file_location("waymo_route_builder", route_builder)
    route_module = importlib.util.module_from_spec(route_spec)
    route_spec.loader.exec_module(route_module)
    for path in paths if paths is not None else sorted(source.glob("*/map.bin")) + sorted(source.glob("*.bin")):
        data = module.read_bin(path)
        routes = route_module.RoadRoutes(data)
        candidates = data["agents"] if agents == "all" else data["agents"][:1]
        for agent in candidates:
            if agent["type"] != VEHICLE_TYPE or not agent["cols"]["valid"][0]:
                continue
            route, _, _ = routes.route(agent["cols"], 0)
            agent["route"] = list(route)
            agent["route_gt_len"] = len(route)
        raw_overlaps = {index: logged_overlaps(data, index) for index, agent in enumerate(data["agents"])
                        if index == 0 or (agents == "all" and agent["route"])}
        if stride > 1:
            if data["objects"] or (data["log_length"] - 1) % stride:
                raise ValueError("Cannot uniformly resample this map")
            for agent in data["agents"]:
                columns = agent["cols"]
                original_valid = columns["valid"]
                for name, values in columns.items():
                    columns[name] = values[::stride]
                columns["valid"] = tuple(int(all(original_valid[max(0, index-stride+1):index+1]))
                                         for index in range(0, agent["T"], stride))
                agent["T"] = len(columns["valid"])
            for traffic in data["traffic"]:
                traffic["states"] = traffic["states"][::stride]
            data["log_length"] = (data["log_length"] - 1) // stride + 1
            data["log_dt"] = round(data["log_dt"] * stride, 3)
        scene = path.parent.name if path.name == "map.bin" else path.stem
        target = destination / scene / "map.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        # The current runtime supports all these fields except the appended WOMD identity section.
        # The source conversion's identity mapping stays alongside its original BIN.
        write_bin(data, target)
        for agent_idx, raw_overlap in raw_overlaps.items():
            overlapping_steps = [bool(raw_overlap[index:index + stride + 1].any())
                                 for index in range(0, len(raw_overlap) - 1, stride)]
            filename = f"logged_overlap_{agent_idx}.npy" if agent_idx else "logged_overlap.npy"
            np.save(target.with_name(filename), overlapping_steps)


def make_env(path, data, controller, goal_source):
    config = yaml.safe_load((ROOT / "opengigaflow/config/opengigaflow.yaml").read_text())["env"]
    config.update(simulation_mode="replay", map_dir=str(path), num_maps=1,
                  num_agents=1, min_agents_per_env=1, max_agents_per_env=1,
                  control_mode="control_sdc_only", sdc_controller=controller,
                  non_sdc_controller="replay", replay_expert_agents=0,
                  dt=data["log_dt"], scenario_length=data["log_length"] - 1,
                  init_step=0, goal_source=goal_source, reward_randomization=False,
                  conditioning_accel_scale=1.0, max_speed_mps=None,
                  reward_conditioning=True, speed_limit_random_prob=0.0,
                  pose_noise_xy_m=0.0, pose_noise_yaw_deg=0.0,
                  partner_blindness_prob=0.0, partner_blindness_prob_min=0.0, phantom_braking_prob=0.0,
                  collision_behavior="ignore", offroad_behavior="ignore",
                  traffic_light_behavior="ignore", stop_sign_behavior="ignore",
                  resample_frequency=0, termination_mode=False,
                  stagger_first_episode=False, scripted_pedestrian_ratio=0.0, use_map_cache=False, preload_map_cache=False)
    return Drive(**config)


def inverse_action(observation, speed, next_speed, heading_change, dt, wheelbase):
    # drive.h move_dynamics: trapezoidal speed and arc integration, then steer floor.
    old_long = float(observation[4]) * 5.0
    old_lat = float(observation[5]) * 4.0
    desired_long = np.clip(2 * (next_speed - speed) / dt - old_long, -5.0, 2.5)
    distance = 0.5 * (speed + next_speed) * dt
    curvature = heading_change / distance if abs(distance) > 1e-4 else 0.0
    old_steer = float(observation[3]) * 0.667
    steer = np.clip(np.arctan(curvature * wheelbase), old_steer - 0.6 * dt, old_steer + 0.6 * dt)
    steer = np.clip(steer, -0.55, 0.55)
    desired_lat = np.clip(np.tan(steer) / wheelbase * max(abs(next_speed), 1.0) ** 2, -4.0, 4.0)
    if old_long * desired_long < 0:
        desired_long = 0.0
    if old_lat * desired_lat < 0:
        desired_lat = 0.0
    jerk_long = (desired_long - old_long) / dt
    jerk_lat = (desired_lat - old_lat) / dt
    return np.clip([jerk_long / (15.0 if jerk_long < 0 else 4.0), jerk_lat / 4.0],
                   -0.999, 0.999).astype(np.float32)


def metrics(env):
    state = env.get_state()[0]
    agent = state["agents"][state["active_agent_indices"][0]]
    return np.asarray(agent["metrics_array"][:len(SAFETY_METRICS)], dtype=bool)


def position(env):
    state = env.get_global_agent_state()
    return np.array([state["x"][0], state["y"][0]])


def extract(path, episode_id, max_error, filters, goal_source):
    data = read_bin(path)
    if not data["agents"][0]["route"]:
        filters["missing_sdc_route"] += data["log_length"] - 1
        return [], [], False, False
    cols = data["agents"][0]["cols"]
    dt = data["log_dt"]
    xy = np.column_stack([cols["x"], cols["y"]])
    velocity = np.column_stack([cols["vx"], cols["vy"]])
    heading = np.asarray(cols["h"])
    speed = np.copysign(np.linalg.norm(velocity, axis=1),
                        velocity[:, 0] * np.cos(heading) + velocity[:, 1] * np.sin(heading))
    valid = np.asarray(cols["valid"]) == 1
    steps = data["log_length"] - 1
    if not valid[0] or len(xy[valid]) < 2 or np.linalg.norm(np.diff(xy[valid], axis=0), axis=1).sum() < MIN_TRAJECTORY_METERS:
        filters["stationary_or_invalid"] += steps
        return [], [], False, False
    log_bad = np.zeros((steps, len(SAFETY_METRICS)), dtype=bool)
    raw_overlap_path = path.with_name("logged_overlap.npy")
    raw_overlap = np.load(raw_overlap_path) if raw_overlap_path.exists() else None
    if raw_overlap is None:
        overlaps = logged_overlaps(data)
        raw_overlap = overlaps[:-1] | overlaps[1:]
    expert = make_env(path, data, "replay", goal_source)
    try:
        expert.reset(seed=42)
        for step in range(steps):
            expert.step(np.zeros((1, 2), dtype=np.float32))
            log_bad[step] = metrics(expert)
    finally:
        expert.close()
    env = make_env(path, data, "policy", goal_source)
    rows, errors = [], []
    collision = offroad = False
    try:
        obs = env.reset(seed=42)[0][0].copy()
        for step in range(steps):
            if not valid[step:step + 2].all():
                filters["invalid"] += steps - step
                break
            sim_state = env.get_global_agent_state()
            sim_heading = sim_state["heading"][0]
            sim_speed = float(obs[0]) * env.obs_norm_speed_mps
            delta_heading = np.arctan2(np.sin(heading[step + 1] - sim_heading),
                                       np.cos(heading[step + 1] - sim_heading))
            action = inverse_action(obs, sim_speed, speed[step + 1], delta_heading, dt, 0.6 * cols["len"][0])
            next_obs, reward, done, truncation, _ = env.step(action[None])
            next_obs = next_obs[0].copy()
            error = float(np.linalg.norm(position(env) - xy[step + 1]))
            errors.append(error)
            event = metrics(env)
            collision |= bool(event[COLLISION_IDX])
            offroad |= bool(event[OFFROAD_IDX])
            reason = None
            for index, name in enumerate(SAFETY_METRICS):
                filters["logged_" + name + "_events"] += int(log_bad[step, index])
                filters["dynamic_" + name + "_events"] += int(event[index])
            if log_bad[step, RED_LIGHT_IDX] or event[RED_LIGHT_IDX]:
                reason = "red_light"
            elif log_bad[step, STOP_SIGN_IDX] or event[STOP_SIGN_IDX]:
                reason = "stop_sign"
            elif log_bad[step].any() or raw_overlap[step]:
                reason = "logged_collision_or_offroad"
            elif error > max_error or not np.isfinite(error) or not np.isfinite(next_obs).all():
                reason = "tracking_error"
            elif event.any():
                reason = "dynamic_collision_or_offroad"
            if reason:
                filters[reason] += steps - step
                break
            rows.append((obs, action, float(reward[0]), next_obs, bool(done[0]),
                         bool(truncation[0]), episode_id, step))
            obs = next_obs
            if done[0] or truncation[0]:
                break
    finally:
        env.close()
    if rows:
        # A rejected successor ends the contiguous demonstration segment.
        last = rows[-1]
        rows[-1] = (*last[:5], not last[4], *last[6:])
    return rows, errors, collision, offroad


def verify(path, rows, goal_source):
    if not rows:
        return None
    data = read_bin(path)
    cols = data["agents"][0]["cols"]
    xy = np.column_stack([cols["x"], cols["y"]])
    env = make_env(path, data, "policy", goal_source)
    errors = []
    collision = offroad = red_light = stop_sign = False
    observation_error = reward_error = 0.0
    try:
        obs = env.reset(seed=42)[0][0].copy()
        for row in rows:
            expected_obs, action, expected_reward, expected_next, _, _, _, step = row
            observation_error = max(observation_error, float(np.max(np.abs(obs - expected_obs))))
            next_obs, reward, _, _, _ = env.step(action[None])
            obs = next_obs[0].copy()
            observation_error = max(observation_error, float(np.max(np.abs(obs - expected_next))))
            reward_error = max(reward_error, abs(float(reward[0]) - expected_reward))
            errors.append(float(np.linalg.norm(position(env) - xy[step + 1])))
            event = metrics(env)
            collision |= bool(event[COLLISION_IDX])
            offroad |= bool(event[OFFROAD_IDX])
            red_light |= bool(event[RED_LIGHT_IDX])
            stop_sign |= bool(event[STOP_SIGN_IDX])
    finally:
        env.close()
    return dict(steps=len(errors), ade_m=float(np.mean(errors)), fde_m=errors[-1],
                collision=collision, offroad=offroad, red_light=red_light, stop_sign=stop_sign, observation_max_error=observation_error,
                reward_max_error=reward_error)


def process_sdc_scene(job):
    path, episode_id, args = job
    torch.set_num_threads(1)
    output = args.output
    if isinstance(path, dict):
        return dict(scene_id=path["scenario"], scan_index=episode_id, transitions=0,
                    source_record=path, filters={"native_conversion_" + path["status"]: 1})
    scene = path.parent.name if path.name == "map.bin" else path.stem
    filters = Counter()
    with tempfile.TemporaryDirectory(dir=output) as directory:
        workspace = Path(directory)
        compatible_maps(args.native_source, workspace, args.native_reader,
                        args.route_builder, 3, "sdc", [path])
        converted = workspace / scene / "map.bin"
        record = dict(scene_id=scene, scan_index=episode_id, transitions=0, filters=dict(filters),
                      source_bin=str(path))
        try:
            rows, _, _, _ = extract(converted, episode_id, args.max_error_m, filters, "gt_map")
            replay = verify(converted, rows, "gt_map")
        except RuntimeError as error:
            if "Failed to build grid map" not in str(error):
                raise
            record["filters"] = {"incompatible_runtime_grid": 1}
            return record
        record["filters"] = dict(filters)
        if not replay:
            return record
        if any(replay[name] for name in SAFETY_METRICS):
            raise RuntimeError(f"Replay safety mismatch: {scene}")
        if len(rows[0][0]) != 824 or not all(np.isfinite(row[0]).all() and np.isfinite(row[1]).all()
                                              and np.isfinite(row[2]) and np.isfinite(row[3]).all() for row in rows):
            raise ValueError(f"Invalid demonstration: {scene}")
        map_path = args.maps / f"{scene}.bin"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(converted, map_path)
        shard = output / "episodes" / f"{episode_id:08d}.pt"
        temporary = workspace / "episode.pt"
        save_shard(rows, temporary, 0.3, "gt_map", {episode_id: scene})
        temporary.replace(shard)
        record.update(replay, transitions=len(rows), map_bin=os.path.relpath(map_path, output),
                      effective_seconds=len(rows) * 0.3, shard=str(shard.relative_to(output)))
        return record


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def build_nested_tiers(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    (output / "episodes").mkdir(exist_ok=True)
    journal = output / "progress.json"
    settings_path = output / "extraction_settings.json"
    settings = dict(agents="sdc", goal_source="gt_map", stride=3, max_error_m=args.max_error_m,
                    native_reader=str(args.native_reader.resolve()), route_builder=str(args.route_builder.resolve()))
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Extraction settings changed; use a new output directory")
    write_json(settings_path, settings)
    records = json.loads(journal.read_text()) if journal.exists() else []
    for record in records:
        if not record["transitions"]:
            continue
        previous = output / record["map_bin"]
        flat = args.maps / f"{record['scene_id']}.bin"
        if previous != flat:
            flat.parent.mkdir(parents=True, exist_ok=True)
            if previous.exists():
                previous.replace(flat)
                previous.parent.rmdir()
            elif not flat.exists():
                raise FileNotFoundError(previous)
            record["map_bin"] = os.path.relpath(flat, output)
    if records:
        write_json(journal, records)
    scanned = {record["scene_id"] for record in records}
    paths = sorted(args.native_source.rglob("map.bin")) + sorted(args.native_source.glob("*.bin"))
    candidates = []
    raw_sources = {}
    for path in paths:
        scene = path.parent.name if path.name == "map.bin" else path.stem
        if scene not in scanned:
            candidates.append(path)
            scanned.add(scene)
    if args.raw_conversion:
        conversion_manifest = args.raw_conversion / "conversion_manifest.json"
        if conversion_manifest.exists():
            raw_records = json.loads(conversion_manifest.read_text())["records"]
        else:
            raw_records = [json.loads(path.read_text()) for path in (args.raw_conversion / "status").glob("*/*.json")]
            raw_records.sort(key=lambda record: (record["shard"], record["record"]))
            # While conversion is running, only consume the settled contiguous prefix of the current shard.
            prefix = []
            for record in raw_records:
                if prefix and record["shard"] == prefix[-1]["shard"] and record["record"] != prefix[-1]["record"] + 1:
                    break
                prefix.append(record)
            raw_records = prefix
        for record in raw_records:
            scene = record.get("scenario")
            if scene:
                raw_sources[scene] = record
            if not scene or scene in scanned:
                continue
            scanned.add(scene)
            if record["status"] == "converted" and record["fixed_dt_eligible"]:
                candidates.append(args.raw_conversion / record["bin"])
            else:
                candidates.append(record)
    targets = {"10min": 2000, "30min": 6000, "3h": 36000}
    if args.max_hours and args.max_hours > 3:
        targets[f"{args.max_hours:g}h"] = round(args.max_hours * 12000)
    total = sum(record["transitions"] for record in records)
    jobs = ((path, index, args) for index, path in enumerate(candidates, start=len(records)))
    from itertools import islice
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        while total < max(targets.values()):
            if shutil.disk_usage(output).free < 5 * 1024**3:
                raise RuntimeError("Local disk has less than 5 GiB available")
            memory_available = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                                    if line.startswith("MemAvailable:"))
            if memory_available < 512 * 1024:
                raise RuntimeError("Local available memory below 512 MiB")
            batch = list(islice(jobs, args.workers))
            if not batch:
                break
            for record in pool.map(process_sdc_scene, batch):
                records.append(record)
                total += record["transitions"]
                write_json(journal, records)
            print(f"Scanned {len(records)} scenes, {total} transitions", flush=True)
    valid = [record for record in records if record["transitions"]]
    native_sources = {}
    for filename in sorted(output.glob("native_shard*_scene_ids.txt")):
        shard = filename.stem.split("_")[1]
        for scene in filename.read_text().splitlines():
            native_sources[scene] = f"/home2T/cyy/womd_native_1213/real/work/{shard}_neighbor_v3/scenes/train/{scene}/map.bin"
    for record in valid:
        record["tiers"] = []
        if "source_bin" not in record:
            record["source_bin"] = str(args.native_source / record["scene_id"] / "map.bin")
        if record["scene_id"] in native_sources:
            record["server_source"] = native_sources[record["scene_id"]]
        elif record["scene_id"] in raw_sources:
            source = raw_sources[record["scene_id"]]
            record["source_tfrecord"] = Path(source["source"]).name
            record["source_record_index"] = source["record"]
    write_json(journal, records)
    cumulative = np.cumsum([record["transitions"] for record in valid])
    summaries = {}
    for name, target in targets.items():
        if not len(cumulative) or cumulative[-1] < target * 0.99:
            continue
        end = int(np.argmin(abs(cumulative - target))) + 1
        if abs(cumulative[end - 1] - target) > target * 0.01:
            raise RuntimeError(f"Cannot meet tier tolerance: {name}")
        selected = valid[:end]
        directory = output / "tiers" / name
        directory.mkdir(parents=True, exist_ok=True)
        actions = []
        for record in selected:
            source = output / record["shard"]
            target_file = directory / source.name
            if not target_file.exists():
                os.link(source, target_file)
            actions.append(torch.load(source, weights_only=True)["actions"].numpy())
        actions = np.concatenate(actions)
        physical = actions.copy()
        physical[:, 0] *= np.where(actions[:, 0] < 0, 15, 4)
        physical[:, 1] *= 4
        count = int(cumulative[end - 1])
        scanned_count = selected[-1]["scan_index"] + 1
        stats = dict(target_hours=target / 12000, total_driving_hours=count / 12000,
                     scanned_scenes=scanned_count, valid_sdc_scenes=end, retention_rate=end / scanned_count,
                     transitions=count, ade_m=float(np.average([r["ade_m"] for r in selected],
                     weights=[r["transitions"] for r in selected])), fde_m=float(np.mean([r["fde_m"] for r in selected])),
                     disk_bytes=sum((output / r["shard"]).stat().st_size + (output / r["map_bin"]).stat().st_size for r in selected),
                     jerk_mps3=dict(min=physical.min(0).tolist(), max=physical.max(0).tolist(),
                                    mean=physical.mean(0).tolist(), std=physical.std(0).tolist(),
                                    saturation=(abs(actions) >= 0.999).mean(0).tolist()))
        stats.update({name + "_rate": float(np.mean([r[name] for r in selected])) for name in SAFETY_METRICS})
        stats["transition_retention_rate"] = count / (30 * scanned_count)
        stats["demo_bytes"] = sum((output / r["shard"]).stat().st_size for r in selected)
        stats["map_bytes"] = stats["disk_bytes"] - stats["demo_bytes"]
        summaries[name] = stats
        for record in selected:
            record["tiers"].append(name)
    all_filters = Counter()
    for record in records:
        all_filters.update(record["filters"])
    write_json(output / "manifest.json", dict(dt_seconds=0.3, agents="sdc", goal_source="gt_map", stride=3,
               summaries=summaries, scanned_scenes=len(records), filters=dict(all_filters), scenes=valid))
    write_tier_readme(output, summaries)
    print(json.dumps(summaries, indent=2), flush=True)
    if len(summaries) != len(targets):
        print(f"Insufficient input: {total} transitions; resume with additional native scenes", flush=True)


def write_tier_readme(output, summaries):
    lines = ["# Waymo SDC-only 驾驶数据（dt=0.3s）", "",
             "来源为 WOMD training。使用真实 native BIN 或从原始 TFRecord 本地转换；每个场景仅控制 SDC（BIN agent 0）。",
             "native 来源：`/home2T/cyy/womd_native_1213/real/work/shard{0,1}_neighbor_v3/scenes/train/`，对应发布数据的原始真实转换场景。TFRecord 来源：`/home2T/cyy/PufferDrive3.0_bm/opengigaflow/resources/waymo_training/`。具体文件及记录编号见 manifest。所有转换、提取和验证均在本地 WSL 执行。",
             "使用 `--agents sdc --goal-source gt_map --stride 3`，所有闭环动作均经过重新回放验证。",
             "保留连续且符合安全、跟踪误差和位移条件的 SDC 轨迹段。各档在完整保留轨迹段边界切分。",
             "每个 `.pt` 文件保存一条轨迹段，编号对应 `manifest.json` 的 `scan_index`。各档通过硬链接共享轨迹文件，按文件名排序即得到相同的严格前缀。",
             "", "## 数据统计", "",
             "| 档位 | 目标 h | 实际 h | 扫描场景 | 有效 SDC | 场景保留率 | transitions | ADE m | FDE m | 碰撞/出界/红灯/停牌率 | 数据+地图 MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for name, s in summaries.items():
        rates = "/".join(f"{s[m + '_rate']:.2%}" for m in SAFETY_METRICS)
        lines.append(f"| {name} | {s['target_hours']:.6f} | {s['total_driving_hours']:.6f} | {s['scanned_scenes']} | {s['valid_sdc_scenes']} | {s['retention_rate']:.2%} | {s['transitions']} | {s['ade_m']:.4f} | {s['fde_m']:.4f} | {rates} | {s['disk_bytes'] / 2**20:.2f} |")
    lines.extend(["", "ADE 按 transition 加权；FDE 和违规率按有效轨迹计算。场景保留率为有效 SDC 数除以扫描原始场景数，transition 保留率见 manifest。",
                  "", "## 动作分布（物理指令 jerk，m/s³）", "",
                  "| 档位 | 方向 | min | max | mean | std | 饱和率 |", "|---|---|---:|---:|---:|---:|---:|"])
    for name, s in summaries.items():
        for index, axis in enumerate(("纵向", "横向")):
            jerk = s["jerk_mps3"]
            values = " | ".join(f"{jerk[k][index]:.5f}" for k in ("min", "max", "mean", "std"))
            lines.append(f"| {name} | {axis} | {values} | {jerk['saturation'][index]:.2%} |")
    lines.extend(["", "饱和率按归一化动作绝对值 ≥ 0.999 计算。纵向负向/正向缩放为 15/4，横向缩放为 4。",
                  "", "## FastDSAC 与 HR-PPO 复用", "",
                  "FastDSAC 使用 `fastdsac.demo_replay.path=data/waymo_sdc_demos_dt03/tiers/<档位>`，dt=0.3，obs_dim=824，act_dim=2。",
                  "每个 shard 可通过 `torch.load(path, map_location='cpu', weights_only=True)` 读取。`observations` 为 [N,824]，`actions` 为 [N,2] 的归一化 jerk 指令。`next` 包含 `observations`、`rewards`、`dones`、`truncations`。`episode_id` 和 `step_ids` 标记轨迹边界和时间顺序。`metadata` 保存 dt、场景 ID 和有效驾驶时长。",
                  "HR-PPO BC 直接读取相同 `observations` 和 `actions`。将归一化 jerk 转成物理指令后，分别选取 `binding.JERK_LONG` 和 `binding.JERK_LAT` 中最近值，类别为 `long_idx * len(binding.JERK_LAT) + lat_idx`，用于离散交叉熵训练。该映射遵循 `opengigaflow/ocean/torch.py` 的动作表顺序。训练完成后冻结对应档位 BC 权重。",
                  "地图位置由 `manifest.json` 的 `map_bin` 字段给出，相对于本目录，地图步长为 0.3s。`maps_dt03/` 是 Drive 可直接加载的平铺 BIN 目录；按档位评估时筛选 `tiers` 字段，将单个 `map_bin` 路径作为 `env.map_dir`，使用 replay、SDC-only、gt_map 以及 30 步场景长度。",
                  "", "## 续跑", "", "`progress.json` 记录所有已扫描场景和结果，`extraction_settings.json` 固定提取参数。添加更多 native 场景或本地转换结果后，执行下列提取命令。既有档位仍按原场景顺序生成。",
                  "", "```bash", "source .venv/bin/activate",
                  "python scripts/extract_human_demos.py \\",
                  "  --native-source data/waymo_sdc_demos_dt03/native_input \\",
                  "  --raw-conversion data/waymo_sdc_demos_dt03/raw_conversion \\",
                  "  --native-reader ../PufferDrive3.0_waymo_native/data_utils/mirror_map_bin.py \\",
                  "  --route-builder ../PufferDrive3.0_waymo_audit/data_utils/build_womd_vehicle_routes.py \\",
                  "  --maps data/waymo_sdc_demos_dt03/maps_dt03 \\",
                  "  --output data/waymo_sdc_demos_dt03 --agents sdc --goal-source gt_map \\",
                  "  --stride 3 --workers 4 --nested-tiers --max-hours 30", "```"])
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_nested_tiers(output):
    from opengigaflow.fast_dsac import DemoReplayBuffer

    torch.set_num_threads(1)
    output = Path(output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    validation = {}
    previous = []
    for name, summary in manifest["summaries"].items():
        directory = output / "tiers" / name
        files = sorted(directory.glob("*.pt"))
        selected = [r for r in manifest["scenes"] if name in r["tiers"]]
        if len(files) != len(selected) or len(files) <= len(previous) or any(
                not old.samefile(new) for old, new in zip(previous, files)):
            raise ValueError(f"Tier prefix or scene count mismatch: {name}")
        buffer = DemoReplayBuffer(directory, n_obs=824, n_act=2, dt=0.3, n_steps=3, gamma=0.999,
                                  device="cpu", action_distribution="tanh_gaussian")
        expected = []
        for file, scene in zip(files, selected):
            data = torch.load(file, weights_only=True, map_location="cpu")
            count = scene["transitions"]
            if (not file.samefile(output / scene["shard"]) or not (output / scene["map_bin"]).is_file()
                    or not (data["episode_id"] == scene["scan_index"]).all()
                    or not torch.equal(data["step_ids"], torch.arange(count))
                    or (data["next"]["dones"][:-1] | data["next"]["truncations"][:-1]).any()
                    or not (data["next"]["dones"][-1] | data["next"]["truncations"][-1])):
                raise ValueError(f"Invalid trajectory boundary or scene mapping: {file}")
            expected.append(torch.arange(count, 0, -1).clamp_max(3))
        if (len(buffer.data) != summary["transitions"] or not torch.equal(
                buffer.data["next"]["effective_n_steps"], torch.cat(expected))):
            raise ValueError(f"DemoReplayBuffer transition or n-step mismatch: {name}")
        validation[name] = dict(status="passed", transitions=len(buffer.data), driving_hours=len(buffer.data) / 12000,
                                obs_dim=824, act_dim=2, dt=0.3, n_steps=3, prefix=True, finite=True)
        del buffer
        previous = files
    manifest["load_validation"] = validation
    write_json(manifest_path, manifest)
    write_tier_readme(output, manifest["summaries"])
    with (output / "README.md").open("a", encoding="utf-8") as report:
        report.write("\n## DemoReplayBuffer 加载校验\n\n")
        for name, result in validation.items():
            report.write(f"- {name}：通过 dt、维度、有限值、严格文件前缀、轨迹映射及 n_steps=3 边界校验；driving_hours={result['driving_hours']:.6f}。\n")
    return validation


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--maps", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--native-source", type=Path)
    cli.add_argument("--native-reader", type=Path)
    cli.add_argument("--route-builder", type=Path)
    cli.add_argument("--stride", type=int, choices=(1, 3), default=1)
    cli.add_argument("--agents", choices=("sdc", "all"), default="sdc")
    cli.add_argument("--goal-source", choices=("gt_map", "gt", "route"), default="gt_map")
    cli.add_argument("--shard-size", type=int)
    cli.add_argument("--max-hours", type=float)
    cli.add_argument("--max-error-m", type=float, default=1.0)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--nested-tiers", action="store_true")
    cli.add_argument("--raw-conversion", type=Path, help="Local waymo_batch output with completed conversion manifest")
    args = cli.parse_args()
    if args.nested_tiers:
        if (args.agents, args.goal_source, args.stride) != ("sdc", "gt_map", 3):
            cli.error("Nested tiers require --agents sdc --goal-source gt_map --stride 3")
        if args.workers < 1 or not args.native_source or not args.native_reader or not args.route_builder:
            cli.error("Nested tiers require positive workers and native conversion inputs")
        if args.max_hours is not None and (not np.isfinite(args.max_hours) or args.max_hours < 3):
            cli.error("Nested tiers support --max-hours of at least 3")
        build_nested_tiers(args)
        return
    if args.native_source:
        compatible_maps(args.native_source, args.maps, args.native_reader, args.route_builder, args.stride, args.agents)
    if args.shard_size is not None and args.shard_size <= 0:
        cli.error("--shard-size must be positive")
    if args.max_hours is not None and (not np.isfinite(args.max_hours) or args.max_hours <= 0):
        cli.error("--max-hours must be positive")
    filters = Counter()
    rows, report, verified = [], [], []
    paths = sorted(args.maps.rglob("map.bin"))
    dt = None
    episode_id = 0
    total_transitions = 0
    action_batches = []
    episode_scenes = {}
    observation_width = None
    shard_index = 0
    if args.shard_size:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.glob("*.pt")):
            cli.error("shard output directory must be empty")
    for path in paths:
        data = read_bin(path)
        if dt is None:
            dt = round(data["log_dt"], 6)
        elif not np.isclose(dt, data["log_dt"]):
            raise ValueError("All maps must have the same dt")
        limit = int(args.max_hours * 3600 / dt + 1e-8) if args.max_hours else None
        candidates = range(len(data["agents"])) if args.agents == "all" else (0,)
        for agent_idx in candidates:
            if limit is not None and total_transitions >= limit:
                break
            agent = data["agents"][agent_idx]
            if agent["type"] != VEHICLE_TYPE or not agent["route"]:
                continue
            with tempfile.TemporaryDirectory() as directory:
                selected_path = path
                if agent_idx:
                    selected = dict(data)
                    selected["agents"] = [dict(item, id=index) for index, item in enumerate(
                        [agent] + data["agents"][:agent_idx] + data["agents"][agent_idx+1:])]
                    selected_path = Path(directory) / "map.bin"
                    write_bin(selected, selected_path)
                    overlap_file = path.with_name(f"logged_overlap_{agent_idx}.npy")
                    if overlap_file.exists():
                        np.save(selected_path.with_name("logged_overlap.npy"), np.load(overlap_file))
                transitions, errors, collision, offroad = extract(
                    selected_path, episode_id, args.max_error_m, filters, args.goal_source)
                if limit is not None:
                    transitions = transitions[:limit-total_transitions]
                if transitions:
                    last = transitions[-1]
                    transitions[-1] = (*last[:5], not last[4], *last[6:])
                replay = verify(selected_path, transitions, args.goal_source)
            if transitions:
                episode_scenes[episode_id] = path.parent.name
                action_batches.append(np.asarray([row[1] for row in transitions]))
                observation_width = len(transitions[0][0])
            episode_id += 1
            if replay is not None:
                verified.append(dict(scene=path.parent.name, agent=agent_idx, **replay))
            report.append(dict(scene=path.parent.name, agent=agent_idx, transitions=len(transitions), evaluated_steps=len(errors),
                               ade_m=float(np.mean(errors)) if errors else None, fde_m=errors[-1] if errors else None,
                               collision=collision, offroad=offroad))
            total_transitions += len(transitions)
            if args.shard_size and rows and len(rows) + len(transitions) > args.shard_size:
                save_shard(rows, args.output / f"{shard_index:06d}.pt", dt, args.goal_source, episode_scenes)
                rows = []
                shard_index += 1
            rows.extend(transitions)
            if args.shard_size:
                while len(rows) >= args.shard_size:
                    save_shard(rows[:args.shard_size], args.output / f"{shard_index:06d}.pt", dt, args.goal_source, episode_scenes)
                    del rows[:args.shard_size]
                    shard_index += 1
        if limit is not None and total_transitions >= limit:
            break
    if not total_transitions:
        raise RuntimeError("No valid demonstrations")
    if rows:
        filename = args.output / f"{shard_index:06d}.pt" if args.shard_size else args.output
        save_shard(rows, filename, dt, args.goal_source, episode_scenes)
    actions = np.concatenate(action_batches)
    summary = dict(transitions=total_transitions, trajectories=len(verified),
                   observation_shape=[total_transitions, observation_width],
                   min=actions.min(0).tolist(), max=actions.max(0).tolist(),
                   mean=actions.mean(0).tolist(), std=actions.std(0).tolist(),
                   saturation=(np.abs(actions) >= 0.999).mean(0).tolist(),
                   total_driving_hours=total_transitions * dt / 3600, goal_source=args.goal_source,
                   ade_m=float(np.average([item["ade_m"] for item in verified], weights=[item["steps"] for item in verified])),
                   fde_m=float(np.mean([item["fde_m"] for item in verified])),
                   collision_rate=float(np.mean([item["collision"] for item in verified])),
                   offroad_rate=float(np.mean([item["offroad"] for item in verified])),
                   red_light_rate=float(np.mean([item["red_light"] for item in verified])),
                   stop_sign_rate=float(np.mean([item["stop_sign"] for item in verified])))
    result = dict(summary=summary, scenes=report, filters=dict(filters), verified=verified)
    report_path = args.output / "report.json" if args.shard_size else args.output.with_suffix(".json")
    report_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def save_shard(rows, output, dt, goal_source, episode_scenes):
    last = rows[-1]
    rows = [*rows[:-1], (*last[:5], not last[4], *last[6:])]
    obs, act, rew, nxt, done, trunc, episode, step = zip(*rows)
    dataset = {"observations": torch.tensor(np.asarray(obs), dtype=torch.float32),
               "actions": torch.tensor(np.asarray(act), dtype=torch.float32),
               "next": {"observations": torch.tensor(np.asarray(nxt), dtype=torch.float32),
                        "rewards": torch.tensor(rew, dtype=torch.float32),
                        "dones": torch.tensor(done, dtype=torch.bool),
                        "truncations": torch.tensor(trunc, dtype=torch.bool)},
               "episode_id": torch.tensor(episode, dtype=torch.int64),
               "step_ids": torch.tensor(step, dtype=torch.int64)}
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset["metadata"] = {"dt_seconds": dt, "goal_source": goal_source, "controller": "policy",
                           "total_driving_hours": len(rows) * dt / 3600,
                           "scenes": sorted({episode_scenes[index] for index in episode})}
    torch.save(dataset, output)

if __name__ == "__main__":
    main()






