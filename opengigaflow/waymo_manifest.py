"""Resolve a published native Waymo pool into Drive arguments."""

import json
import math
from pathlib import Path


def _limited_pool(entries, limit, synthetic_count):
    real = [entry for entry in entries if not entry.get("synthetic", False)]
    synthetic = [entry for entry in entries if entry.get("synthetic", False)]
    if limit is None:
        return real, synthetic
    real_count = limit - synthetic_count
    if len(real) < real_count or len(synthetic) < synthetic_count:
        raise ValueError(
            f"waymo_map_limit={limit} with the requested mixture needs "
            f"{real_count} real and {synthetic_count} synthetic maps; "
            f"the split contains {len(real)} real and {len(synthetic)} synthetic maps"
        )
    return real[:real_count], synthetic[:synthetic_count]


def _weighted_schedule(real, synthetic, fraction):
    if not 0.0 <= fraction <= 1.0 or not math.isfinite(fraction):
        raise ValueError("waymo_synthetic_fraction must be between 0 and 1")
    if fraction == 0.0:
        if not real:
            raise ValueError("No real maps are available for the requested Waymo split")
        return list(real)
    if fraction == 1.0:
        if not synthetic:
            raise ValueError("No synthetic maps are available for the requested Waymo split")
        return list(synthetic)
    if not real or not synthetic:
        raise ValueError("A mixed Waymo pool requires both real and synthetic maps")
    schedule_size = 1000
    synthetic_slots = round(fraction * schedule_size)
    real_slots = schedule_size - synthetic_slots
    if synthetic_slots == 0 or real_slots == 0:
        raise ValueError("The requested synthetic fraction is too small or too large for a 1000-slot schedule")
    schedule = []
    accumulator = 0
    real_index = 0
    synthetic_index = 0
    for _ in range(schedule_size):
        accumulator += synthetic_slots
        if accumulator >= schedule_size:
            schedule.append(synthetic[synthetic_index % len(synthetic)])
            synthetic_index += 1
            accumulator -= schedule_size
        else:
            schedule.append(real[real_index % len(real)])
            real_index += 1
    return schedule


def apply_waymo_manifest(args):
    path = args.get("waymo_manifest")
    if not path:
        return
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "opengigaflow.waymo.native.v1":
        raise ValueError("waymo_manifest requires a published native manifest from data_utils.waymo_batch")
    split = args["waymo_split"]
    group = manifest["splits"].get(split)
    if not group or group["map_dir"] != split or not group["maps"]:
        raise ValueError(f"No published native Waymo maps for split {split}")
    entries = group["maps"]
    if len({entry["file"] for entry in entries}) != len(entries):
        raise ValueError(f"Duplicate BIN names in Waymo split {split}")
    directory = path.parent / split
    if {entry["file"] for entry in entries} != {p.name for p in directory.glob("*.bin")}:
        raise ValueError(f"Native Waymo pool differs from the manifest: {directory}")
    timesteps = manifest["dt_s"]
    if not isinstance(timesteps, (float, int)) or not math.isfinite(timesteps) or timesteps <= 0:
        raise ValueError("Invalid timestep in the native Waymo manifest")
    if (args["env"]["control_mode"] != "multi_policy_train"
            or args["env"]["simulation_mode"] != "replay"
            or not args["env"]["reward_conditioning"] or args["policy"]["action_type"] != "continuous"):
        raise ValueError("Use +waymo=native_jerk or +waymo=fastdsac with the native manifest")

    fraction = args.get("waymo_synthetic_fraction", 0.0)
    if split != "train" and fraction != 0.0:
        raise ValueError("Synthetic Waymo sampling is only allowed in the training split")
    map_limit = args.get("waymo_map_limit")
    synthetic_count = round(map_limit * fraction) if map_limit is not None else 0
    if map_limit is not None and fraction > 0.0 and synthetic_count == 0:
        raise ValueError("waymo_map_limit is too small for the requested synthetic fraction")
    real, synthetic = _limited_pool(entries, map_limit, synthetic_count)
    schedule = _weighted_schedule(real, synthetic, fraction)
    args["env"]["map_files_override"] = [str(directory / entry["file"]) for entry in schedule]
    args["env"].update(map_dir=str(directory), num_maps=len(schedule), dt=timesteps)
