"""Stream WOMD shards, publish validated native Drive map pools, and check their manifest."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from data_utils.mirror_map_bin import read_bin
from tools.waymo_converter.validator import validate_bin

SPLITS = ("train", "validation", "test")
MANIFEST_SCHEMA = "opengigaflow.waymo.native.v1"
CONVERTER_VERSION = "structured-bin-v1/batch-v1"
NATIVE_DT_TOLERANCE = .0001


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def path_entries(values, root):
    for value in values:
        candidate = (root / value).resolve()
        if candidate.is_dir():
            files = sorted(p for p in candidate.iterdir() if p.is_file() and "tfrecord" in p.name)
            if not files:
                raise ValueError(f"No TFRecord shards under {candidate}")
            yield from files
        elif candidate.is_file():
            yield candidate
        else:
            raise ValueError(f"Input does not exist: {candidate}")


def sources(args):
    if args.dataset_manifest:
        doc = read_json(args.dataset_manifest)
        if not isinstance(doc, dict) or any(split not in SPLITS or not isinstance(paths, list)
                                            or not all(isinstance(path, str) for path in paths)
                                            for split, paths in doc.items()):
            raise ValueError("Input manifest must map train, validation or test to lists of paths")
        base = args.dataset_manifest.resolve().parent
    else:
        doc, base = {args.split: args.inputs}, Path.cwd()
    ordered = [(split, p) for split in SPLITS for p in path_entries(doc.get(split, []), base)]
    if not ordered:
        raise ValueError("At least one input shard is required")
    return list(dict.fromkeys(ordered))


def check_bundle(bin_path):
    raw = read_bin(bin_path)
    validate_bin(raw)
    scenario = raw["scenario_id"].split(b"\0", 1)[0].decode()
    prefix = "" if bin_path.stem == "map" else f"{bin_path.stem}."
    identity = read_json(bin_path.with_name(f"{prefix}vehicle_compatibility.json"))
    index = read_json(bin_path.with_name(f"{prefix}bin_index_mapping.json"))
    if identity["scenario_id"] != scenario or index["scenario_id"] != scenario:
        raise ValueError(f"Scenario identity mismatch: {bin_path}")
    actors = raw["agents"]
    if not actors or len(actors) != len(index["agents_by_index"]) or len(actors) != len(identity["vehicles"]):
        raise ValueError(f"Missing agent mapping: {bin_path}")
    ids = [int(track) for track in index["agents_by_index"]]
    if len(ids) != len(set(ids)) or any(
        row["track_id"] != ids[i] or row["bin_index"] != i for i, row in enumerate(identity["vehicles"])
    ):
        raise ValueError(f"Duplicate or inconsistent track mapping: {bin_path}")
    sdc = identity["bin_sdc_index"]
    marked = [row for row in identity["vehicles"] if row["is_sdc"]]
    if (not 0 <= sdc < len(actors) or len(marked) != 1 or marked[0]["bin_index"] != sdc
            or marked[0]["track_id"] != ids[sdc] or marked[0]["spiced_index"] != identity["original_sdc_index"]):
        raise ValueError(f"Invalid SDC mapping: {bin_path}")
    if index["graph_road_indices"] != list(raw["lane_graph"]["lane_ids"]):
        raise ValueError(f"LaneGraph index mapping mismatch: {bin_path}")
    n = raw["log_length"]
    dt = raw["log_dt"]
    if (n != 91 or identity["n_frames"] != n or not math.isfinite(dt) or dt <= 0
            or abs(identity["log_dt_s"] - dt) > 1e-8 or any(actor["T"] != n for actor in actors)
            or any(light["type"] == 1 and len(light["states"]) != n for light in raw["traffic"])):
        raise ValueError(f"Invalid replay timeline: {bin_path}")
    if any(i < 0 or i >= len(actors) for i in (*raw["tracks_to_predict"], *raw["objects_of_interest"])):
        raise ValueError(f"Invalid target track index: {bin_path}")
    if any(not all(np.isfinite(a["cols"][key])) for a in actors for key in ("x", "y", "z", "h", "vx", "vy")):
        raise ValueError(f"Nonfinite trajectory data: {bin_path}")
    return dict(scenario=scenario, dt_s=dt, sdc_track_id=ids[sdc])


def when_fixed_dt(actual, requested, tolerance):
    return abs(np.float32(actual) - np.float32(requested)) <= np.float32(tolerance)


def convert_batch(args):
    from data_utils.womd_to_opengigaflow3_map import convert
    from tools.waymo_converter.screening import DEFAULT_SCREENING, screen

    input_sources = sources(args)
    screening = DEFAULT_SCREENING | (read_json(args.screening) if args.screening else {})
    if (screening.keys() != DEFAULT_SCREENING.keys() or any(
        not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in screening.values()
    ) or type(screening["min_start_vehicles"]) is not int):
        raise ValueError("Invalid screening JSON")
    source_description = [(split, str(path), path.stat().st_size, path.stat().st_mtime_ns)
                          for split, path in input_sources]
    root = args.output.resolve()
    registry = root / "conversion_inputs.json"
    settings = dict(converter=CONVERTER_VERSION, screening=screening, fixed_dt=args.fixed_dt,
                    dt_tolerance=args.dt_tolerance, sources=source_description)
    if registry.exists() and read_json(registry) != json.loads(json.dumps(settings)):
        raise ValueError("Input shards or screening changed; use a new output directory")
    if not registry.exists():
        write_json(registry, settings)
    status_root = root / "status"
    seen = {}
    for status in sorted(status_root.glob("*/*.json")):
        old = read_json(status)
        if old.get("scenario") and old["status"] not in ("duplicate", "duplicate_across_splits", "file_error"):
            seen.setdefault(old["scenario"], (old["shard"], old["record"], old["split"]))

    sys.path.insert(0, str(args.spiced_root.resolve()))
    from tools.waymo_task_clustering import enhanced_bin, pipeline
    from scenariomax.raw_to_unified.datasets.waymo.extractor import convert_waymo_scenario
    from scenariomax.unified_to_gpudrive.converter.roadgraph import convert_map_features

    file_errors = []
    for shard, (split, path) in enumerate(input_sources):
        try:
            for index, offset, payload in pipeline.records(path):
                if args.limit_per_shard is not None and index >= args.limit_per_shard:
                    break
                journal = status_root / str(shard) / f"{index}.json"
                prior = read_json(journal) if journal.is_file() else None
                if prior and prior["status"] == "converted":
                    try:
                        check_bundle(root / prior["bin"])
                    except (OSError, ValueError, AssertionError, struct.error) as exc:
                        write_json(journal, prior | dict(status="failed", reason=f"Existing BIN: {exc}"))
                    continue
                if prior and prior["status"] != "failed":
                    continue
                row = dict(split=split, source=str(path), shard=shard, record=index, offset=offset,
                           converter=CONVERTER_VERSION)
                try:
                    proto = pipeline.scenario_pb2.Scenario.FromString(payload)
                    scenario = proto.scenario_id
                    if not re.fullmatch(r"[0-9a-fA-F]{1,16}", scenario):
                        raise ValueError("Invalid WOMD scenario ID")
                    row["scenario"] = scenario
                    original = seen.setdefault(scenario, (shard, index, split))
                    if original != (shard, index, split):
                        status = "duplicate" if original[2] == split else "duplicate_across_splits"
                        row.update(status=status, reason=f"Also present at shard {original[0]} record {original[1]} split {original[2]}")
                    else:
                        info, reason = screen(proto, screening, convert_waymo_scenario, convert_map_features, path.name)
                        row.update(info)
                        if reason:
                            row.update(status="filtered", reason=reason)
                        else:
                            destination = root / "scenes" / split / scenario
                            if not destination.exists():
                                options = SimpleNamespace(
                                    proto_revision="99a4cb3ff07e2fe06c2ce73da001f850f628e45a", split=split,
                                    max_connection_gap_m=2.0, geometry_tolerance_m=.02, objects_from=None,
                                )
                                convert(path, index, destination, options, (enhanced_bin, pipeline),
                                        proto=proto, keep_spiced=False)
                            report = read_json(destination / "conversion_report.json")
                            native = check_bundle(destination / "map.bin")
                            if (report["source_file"] != path.name or report["record_index"] != index
                                    or native["scenario"] != scenario or report["source_split"] != split):
                                raise ValueError(f"Existing BIN belongs to a different source: {destination}")
                            row.update(status="converted", bin=str((destination / "map.bin").relative_to(root)),
                                       fixed_dt_eligible=bool(when_fixed_dt(native["dt_s"], args.fixed_dt, args.dt_tolerance)))
                except Exception as exc:
                    row.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
                write_json(journal, row)
        except (OSError, ValueError) as exc:
            file_errors.append(dict(source=str(path), split=split, reason=str(exc)))
    records = [read_json(path) for path in status_root.glob("*/*.json")]
    records.sort(key=lambda row: (row["shard"], row["record"]))
    counts = dict(Counter(row["status"] for row in records))
    write_json(root / "conversion_manifest.json",
               dict(settings=settings, records=records, file_errors=file_errors, counts=counts,
                    fixed_dt_excluded=[r["scenario"] for r in records if r["status"] == "converted"
                                       and not r["fixed_dt_eligible"]]))
    print(counts)
    return 1 if file_errors or counts.get("failed") or counts.get("duplicate_across_splits") else 0


def publish(args):
    from opengigaflow.ocean.drive.drive import Drive
    from opengigaflow.rl import load_config

    root = args.output.resolve()
    inventory = read_json(root / "conversion_manifest.json")
    if inventory["file_errors"] or inventory["counts"].get("failed") or inventory["counts"].get("duplicate_across_splits"):
        raise ValueError("Resolve failed conversions or cross-split duplicate scenarios before publishing")
    destination = root / args.publish_dir
    if destination.exists():
        raise FileExistsError(f"Publication already exists: {destination}")
    config = load_config("opengigaflow", ["+waymo=native_jerk"])["env"]
    fixed_dt = inventory["settings"]["fixed_dt"]
    manifest = dict(schema=MANIFEST_SCHEMA, converter=CONVERTER_VERSION, dt_s=fixed_dt, splits={}, excluded=[])
    with TemporaryDirectory(prefix=".publish-", dir=root) as scratch:
        stage = Path(scratch) / "output"
        stage.mkdir()
        for row in inventory["records"]:
            if row["status"] != "converted":
                continue
            bin_path = root / row["bin"]
            if not row["fixed_dt_eligible"]:
                manifest["excluded"].append(dict(scenario=row["scenario"], reason="fixed_dt", dt_s=row["dt_s"]))
                continue
            native = check_bundle(bin_path)
            try:
                env = Drive(**(config | dict(map_dir=str(bin_path), num_maps=1, num_agents=1,
                                             num_policy_agents=1, dt=fixed_dt)), seed=42)
                try:
                    obs, _ = env.reset(seed=42)
                    ready = obs.shape == (1, 824) and np.isfinite(obs).all() and bool(env.masks[0])
                finally:
                    env.close()
            except (RuntimeError, ValueError) as exc:
                manifest["excluded"].append(dict(scenario=row["scenario"], reason="native_start",
                                                 detail=str(exc).replace(str(root), "<dataset>")))
                continue
            if not ready:
                manifest["excluded"].append(dict(scenario=row["scenario"], reason="native_initial_mask"))
                continue
            split = row["split"]
            target = stage / split
            target.mkdir(exist_ok=True)
            entry = manifest["splits"].setdefault(split, dict(map_dir=split, maps=[]))
            stem = native["scenario"]
            files = {}
            for suffix, source_name in ((".bin", "map.bin"), (".vehicle_compatibility.json", "vehicle_compatibility.json"),
                                        (".bin_index_mapping.json", "bin_index_mapping.json")):
                link = target / f"{stem}{suffix}"
                source_file = bin_path.with_name(source_name)
                link.symlink_to(os.path.relpath(source_file, link.parent))
                files[suffix] = link.name
            entry["maps"].append(dict(**native, file=files[".bin"], source_record=row["record"], shard=row["shard"]))
        if not manifest["splits"]:
            raise ValueError("No fixed-dt maps passed native Reset")
        # Link paths are computed for the published directory, not the staging depth.
        for link in stage.glob("*/*"):
            original = link.resolve(strict=True)
            published_parent = destination / link.parent.relative_to(stage)
            link.unlink()
            link.symlink_to(os.path.relpath(original, published_parent))
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    print(destination / "manifest.json")
    return 0


def check_manifest(args):
    manifest_path = args.manifest.resolve()
    doc = read_json(manifest_path)
    if doc["schema"] != MANIFEST_SCHEMA:
        raise ValueError("Expected a published native WOMD manifest")
    seen = set()
    for split, group in doc["splits"].items():
        directory = manifest_path.parent / group["map_dir"]
        files = sorted(directory.glob("*.bin"))
        if {p.name for p in files} != {entry["file"] for entry in group["maps"]}:
            raise ValueError(f"Map pool differs from the manifest: {split}")
        for path in files:
            native = check_bundle(path)
            if native["scenario"] in seen or path.stem != native["scenario"]:
                raise ValueError(f"Duplicate or inconsistent identity: {path}")
            if not when_fixed_dt(native["dt_s"], doc["dt_s"], NATIVE_DT_TOLERANCE):
                raise ValueError(f"BIN incompatible with the manifest timestep: {path}")
            seen.add(native["scenario"])
        print(f"{split}: {len(files)} native BIN and sidecars checked")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("convert")
    batch.add_argument("inputs", nargs="*")
    batch.add_argument("--dataset-manifest", type=Path)
    batch.add_argument("--split", choices=SPLITS)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--spiced-root", type=Path, required=True)
    batch.add_argument("--screening", type=Path)
    batch.add_argument("--fixed-dt", type=float, default=.1)
    batch.add_argument("--dt-tolerance", type=float, default=NATIVE_DT_TOLERANCE)
    batch.add_argument("--limit-per-shard", type=int)
    batch.set_defaults(handler=convert_batch)
    publish_parser = commands.add_parser("publish")
    publish_parser.add_argument("--output", type=Path, required=True)
    publish_parser.add_argument("--publish-dir", default="published")
    publish_parser.set_defaults(handler=publish)
    verify = commands.add_parser("check")
    verify.add_argument("manifest", type=Path)
    verify.set_defaults(handler=check_manifest)
    args = parser.parse_args()
    if args.command == "convert":
        if args.dataset_manifest and (args.inputs or args.split) or not args.dataset_manifest and not (args.inputs and args.split):
            parser.error("Use explicit paths and --split, or --dataset-manifest")
        if (not math.isfinite(args.fixed_dt) or args.fixed_dt <= 0 or not 0 < args.dt_tolerance <= NATIVE_DT_TOLERANCE
                or args.limit_per_shard is not None and args.limit_per_shard <= 0):
            parser.error("Invalid dt, tolerance or record limit")
    if args.command == "publish" and (not re.fullmatch(r"[a-zA-Z0-9_-]+", args.publish_dir)):
        parser.error("--publish-dir must be a single directory name")
    try:
        return args.handler(args)
    except (OSError, RuntimeError, ValueError, AssertionError, struct.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
