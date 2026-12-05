"""Resolve a published native Waymo pool into the regular Drive arguments."""

import json
import math
from pathlib import Path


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
    directory = path.parent / split
    names = [entry["file"] for entry in group["maps"]]
    if len(names) != len(set(names)) or set(names) != {p.name for p in directory.glob("*.bin")}:
        raise ValueError(f"Native Waymo pool differs from the manifest: {directory}")
    timesteps = manifest["dt_s"]
    if not isinstance(timesteps, (float, int)) or not math.isfinite(timesteps) or timesteps <= 0:
        raise ValueError("Invalid timestep in the native Waymo manifest")
    if (args["env"]["control_mode"] != "multi_policy_train"
            or args["env"]["simulation_mode"] != "replay"
            or not args["env"]["reward_conditioning"] or args["policy"]["action_type"] != "continuous"):
        raise ValueError("Use +waymo=native_jerk or +waymo=fastdsac with the native manifest")
    args["waymo_manifest"] = str(path)
    args["env"].update(map_dir=str(directory), num_maps=len(names), dt=timesteps)
