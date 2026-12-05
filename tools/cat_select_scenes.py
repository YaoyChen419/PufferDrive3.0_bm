"""Select numbered CAT-compatible scenarios from converted Waymo pickles."""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import shutil

import numpy as np


def rejection_reason(scene):
    metadata = scene["metadata"]
    tracks = scene["tracks"]
    if metadata["track_length"] != 91:
        return "not_91_frames"
    interest = metadata["objects_of_interest"]
    ego = metadata["sdc_id"]
    if len(interest) != 2 or ego not in interest or len(set(interest)) != 2:
        return "no_annotated_ego_opponent_pair"
    for name in interest:
        if name not in tracks or tracks[name]["type"] != "VEHICLE":
            return "pair_not_vehicles"
        state = tracks[name]["state"]
        valid = np.asarray(state["valid"]).reshape(-1)
        if len(valid) != 91 or not valid.all():
            return "pair_not_valid_all_91_frames"
        positions = np.asarray(state["position"])
        if positions.shape[0] != 91 or not np.isfinite(positions).all():
            return "invalid_positions"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    if args.count < 1 or not args.input.is_dir():
        parser.error("Require positive count and existing input directory")
    if args.output.exists():
        parser.error("Choose a new output directory")
    files = sorted(path for path in args.input.glob("*.pkl")
                   if not path.name.startswith("dataset_"))
    if not files:
        parser.error("No converted scene pickles found")
    args.output.mkdir(parents=True)
    counts = Counter()
    selected = []
    for path in files:
        with path.open("rb") as handle:
            scene = pickle.load(handle)
        reason = rejection_reason(scene)
        counts[reason or "selected"] += 1
        if reason:
            continue
        destination = args.output / f"{len(selected)}.pkl"
        shutil.copyfile(path, destination)
        selected.append(dict(index=len(selected), source=str(path.resolve()),
                             scenario_id=scene["metadata"]["scenario_id"],
                             objects_of_interest=scene["metadata"]["objects_of_interest"]))
        if len(selected) == args.count:
            break
    report = dict(selected=selected, examined_counts=dict(counts),
                  filter="91 frames, annotated ego/opponent vehicle pair, both valid throughout")
    (args.output / "selection_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(scene_count=len(selected), examined_counts=dict(counts)), indent=2))
    if not selected:
        raise SystemExit("No compatible annotated pairs. Standard training data may have no objects_of_interest; do not invent an opponent silently.")
    print("Use --dataset-count", len(selected))


if __name__ == "__main__":
    main()
