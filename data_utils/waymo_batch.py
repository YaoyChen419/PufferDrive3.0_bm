"""Stream WOMD shards, publish validated native Drive map pools, and check their manifest."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from shutil import copyfile
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from data_utils.mirror_map_bin import read_bin
from tools.waymo_converter.validator import validate_bin

SPLITS = ("train", "validation", "test")
CONVERSION_SPLITS = ("train", "validation")
MANIFEST_SCHEMA = "opengigaflow.waymo.native.v1"
CONVERTER_VERSION = "structured-bin-v5/batch-v5"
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
        if not isinstance(doc, dict) or any(split not in CONVERSION_SPLITS or not isinstance(paths, list)
                                            or not all(isinstance(path, str) for path in paths)
                                            for split, paths in doc.items()):
            raise ValueError("Input manifest must map train or validation to lists of paths")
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
    identity = raw.get("waymo_identity")
    if identity is None:
        raise ValueError(f"Missing WOMDID01 in {bin_path}; reconvert the original WOMD TFRecord")
    if not re.fullmatch(r"[0-9a-fA-F]{1,16}", scenario):
        raise ValueError(f"Invalid embedded WOMD Scenario ID: {bin_path}")
    actors = raw["agents"]
    n = raw["log_length"]
    dt = raw["log_dt"]
    if (n != 91 or not math.isfinite(dt) or dt <= 0 or any(actor["T"] != n for actor in actors)
            or any(light["type"] == 1 and len(light["states"]) != n for light in raw["traffic"])):
        raise ValueError(f"Invalid replay timeline: {bin_path}")
    if any(i < 0 or i >= len(actors) for i in (*raw["tracks_to_predict"], *raw["objects_of_interest"])):
        raise ValueError(f"Invalid target track index: {bin_path}")
    if any(not all(np.isfinite(a["cols"][key])) for a in actors for key in ("x", "y", "z", "h", "vx", "vy")):
        raise ValueError(f"Nonfinite trajectory data: {bin_path}")
    return dict(scenario=scenario, dt_s=dt, sdc_track_id=identity["tracks"][identity["sdc_agent_index"]][1])


def when_fixed_dt(actual, requested, tolerance):
    return abs(np.float32(actual) - np.float32(requested)) <= np.float32(tolerance)


def convert_batch(args):
    from data_utils.womd_to_opengigaflow3_map import convert
    from tools.waymo_converter.screening import DEFAULT_SCREENING, screen
    from tools.waymo_converter.source import parse_scenario, records as tfrecords

    input_sources = sources(args)
    screening = DEFAULT_SCREENING | (read_json(args.screening) if args.screening else {})
    if (screening.keys() != DEFAULT_SCREENING.keys() or any(
        not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 for x in screening.values()
    )):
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
        if root.exists() and any(root.iterdir()):
            raise ValueError(f"Conversion output has no input registry; use a new directory: {root}")
        write_json(registry, settings)
    status_root = root / "status"
    seen = {}
    for status in sorted(status_root.glob("*/*.json")):
        old = read_json(status)
        if old.get("scenario") and old["status"] not in ("duplicate", "duplicate_across_splits", "file_error"):
            seen.setdefault(old["scenario"], (old["shard"], old["record"], old["split"]))

    file_errors = []
    for shard, (split, path) in enumerate(input_sources):
        try:
            for index, offset, payload in tfrecords(path, limit=args.limit_per_shard):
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
                    proto = parse_scenario(payload)
                    scenario = proto.scenario_id
                    if not re.fullmatch(r"[0-9a-fA-F]{1,16}", scenario):
                        raise ValueError("Invalid WOMD scenario ID")
                    row["scenario"] = scenario
                    original = seen.setdefault(scenario, (shard, index, split))
                    if original != (shard, index, split):
                        status = "duplicate" if original[2] == split else "duplicate_across_splits"
                        row.update(status=status, reason=f"Also present at shard {original[0]} record {original[1]} split {original[2]}")
                    else:
                        info, reason = screen(proto, screening)
                        row.update(info)
                        if not reason and not when_fixed_dt(info["source_dt_s"], args.fixed_dt, args.dt_tolerance):
                            reason = "fixed_dt"
                        if reason:
                            row.update(status="filtered", reason=reason)
                        else:
                            destination = root / "scenes" / split / scenario
                            if not destination.exists():
                                options = SimpleNamespace(
                                    split=split,
                                    max_connection_gap_m=2.0, geometry_tolerance_m=.02, objects_from=None,
                                )
                                convert(path, index, destination, options, proto=proto)
                            report = read_json(destination / "conversion_report.json")
                            native = check_bundle(destination / "map.bin")
                            if (report["source_file"] != path.name or report["record_index"] != index
                                    or native["scenario"] != scenario or report["source_split"] != split):
                                raise ValueError(f"Existing BIN belongs to a different source: {destination}")
                            row.update({key: report[key] for key in ("agent_records", "bin_sdc_index", "road_records",
                                        "traffic_records", "filtered_features", "signal_omissions")})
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
    for status in ("converted", "filtered", "failed"):
        counts.setdefault(status, 0)
    write_json(root / "conversion_manifest.json",
               dict(settings=settings, records=records, file_errors=file_errors, counts=counts,
                    fixed_dt_excluded=[r["scenario"] for r in records if r.get("reason") == "fixed_dt"
                                       or (r["status"] == "converted" and not r["fixed_dt_eligible"])]))
    print(counts)
    return 1 if file_errors or counts.get("failed") or counts.get("duplicate_across_splits") else 0


def publish(args):
    from opengigaflow.ocean.drive.drive import Drive
    from opengigaflow.rl import load_config

    root = args.output.resolve()
    inventory = read_json(root / "conversion_manifest.json")
    if inventory["file_errors"] or inventory["counts"].get("failed") or inventory["counts"].get("duplicate_across_splits"):
        raise ValueError("Resolve failed conversions or cross-split duplicate scenarios before publishing")
    destination = args.destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Publication already exists: {destination}")
    config = load_config("opengigaflow", ["+waymo=native_jerk"])["env"]
    fixed_dt = inventory["settings"]["fixed_dt"]
    converter = inventory["settings"].get("converter")
    if converter not in (
        CONVERTER_VERSION, "structured-bin-v4/batch-v4", "structured-bin-v3/batch-v3", "structured-bin-v2/batch-v2",
    ):
        raise ValueError(f"Unsupported conversion inventory version: {converter}")
    exclusions = [dict(scenario=row["scenario"], reason="fixed_dt", dt_s=row["source_dt_s"])
                  for row in inventory["records"] if row["status"] == "filtered" and row.get("reason") == "fixed_dt"]
    manifest = dict(schema=MANIFEST_SCHEMA, converter=converter, dt_s=fixed_dt, splits={}, excluded=exclusions)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".waymo-", dir=destination.parent) as scratch:
        stage = Path(scratch) / "output"
        stage.mkdir()
        seen = set()
        for row in inventory["records"]:
            if row["status"] != "converted":
                continue
            bin_path = root / row["bin"]
            if not row["fixed_dt_eligible"]:
                manifest["excluded"].append(dict(scenario=row["scenario"], reason="fixed_dt", dt_s=row["dt_s"]))
                continue
            native = check_bundle(bin_path)
            if native["scenario"] != row["scenario"] or native["scenario"] in seen:
                raise ValueError(f"Duplicate or inconsistent WOMD Scenario ID: {bin_path}")
            seen.add(native["scenario"])
            if not when_fixed_dt(native["dt_s"], fixed_dt, NATIVE_DT_TOLERANCE):
                raise ValueError(f"BIN incompatible with the publication timestep: {bin_path}")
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
            filename = f'{native["scenario"]}.bin'
            copyfile(bin_path, target / filename)
            metadata_dir = Path("metadata") / split / native["scenario"]
            metadata_source = bin_path.parent
            metadata_files = (
                "canonical_map.json",
                "scenario.json",
                "bin_index_mapping.json",
                "lane_width_quality.json",
                "vehicle_compatibility.json",
                "conversion_report.json",
            )
            for metadata_name in metadata_files:
                source_metadata = metadata_source / metadata_name
                if not source_metadata.is_file():
                    raise FileNotFoundError(
                        f"Missing conversion metadata {source_metadata}; reconvert this scenario"
                    )
                metadata_target = stage / metadata_dir / metadata_name
                metadata_target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source_metadata, metadata_target)
            entry["maps"].append(dict(
                **native,
                file=filename,
                source_split=split,
                source_file=Path(row["source"]).name,
                source_record=row["record"],
                source_shard=row["shard"],
                synthetic=False,
                parent_scenario_id=native["scenario"],
                metadata_dir=metadata_dir.as_posix(),
                metadata_files=list(metadata_files),
            ))
        if not manifest["splits"]:
            raise ValueError("No fixed-dt maps passed native Reset")
        write_json(stage / "manifest.json", manifest)
        stage.rename(destination)
    print(destination / "manifest.json")
    return 0


def check_dataset(args):
    path = args.path.resolve()
    fixed_dt = args.dt
    if path.is_dir():
        directories = [path / split for split in SPLITS if (path / split).is_dir()]
        groups = [(directory, None) for directory in directories or [path]]
    else:
        doc = read_json(path)
        if doc["schema"] != MANIFEST_SCHEMA:
            raise ValueError("Expected a native WOMD manifest or a BIN directory")
        fixed_dt = doc["dt_s"]
        groups = []
        for split, group in doc["splits"].items():
            if split not in SPLITS or group["map_dir"] != split:
                raise ValueError(f"Invalid manifest split: {split}")
            entries = {entry["file"]: entry for entry in group["maps"]}
            if len(entries) != len(group["maps"]):
                raise ValueError(f"Duplicate BIN names in manifest: {split}")
            groups.append((path.parent / split, entries))
    if not math.isfinite(fixed_dt) or fixed_dt <= 0 or not groups:
        raise ValueError("Invalid dataset timestep or empty dataset")
    seen = set()
    for directory, entries in groups:
        files = sorted(directory.glob("*.bin"))
        if not files or (entries is not None and {f.name for f in files} != entries.keys()):
            raise ValueError(f"Empty BIN pool or pool differs from the manifest: {directory}")
        for binary in files:
            if binary.is_symlink() or not binary.is_file():
                raise ValueError(f"Expected an actual BIN file: {binary}")
            native = check_bundle(binary)
            if native["scenario"] in seen:
                raise ValueError(f"Duplicate embedded WOMD Scenario ID: {binary}")
            if entries is not None:
                entry = entries[binary.name]
                if any(entry.get(k) != native[k] for k in native):
                    raise ValueError(f"BIN identity differs from the manifest: {binary}")
                metadata_dir = entry.get("metadata_dir")
                metadata_files = entry.get("metadata_files")
                if not isinstance(metadata_dir, str) or not isinstance(metadata_files, list) or not metadata_files:
                    raise ValueError(f"Missing conversion metadata index: {binary}")
                metadata_path = path.parent / metadata_dir
                for metadata_name in metadata_files:
                    if (not isinstance(metadata_name, str) or Path(metadata_name).name != metadata_name
                            or not (metadata_path / metadata_name).is_file()):
                        raise ValueError(f"Missing or unsafe conversion metadata for {binary}: {metadata_name}")
            if not when_fixed_dt(native["dt_s"], fixed_dt, NATIVE_DT_TOLERANCE):
                raise ValueError(f"BIN incompatible with the dataset timestep: {binary}")
            seen.add(native["scenario"])
        print(f"{directory}: {len(files)} self-contained native BIN files checked")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser("convert")
    batch.add_argument("inputs", nargs="*")
    batch.add_argument("--dataset-manifest", type=Path)
    batch.add_argument("--split", choices=CONVERSION_SPLITS)
    batch.add_argument("--output", type=Path, required=True)
    batch.add_argument("--screening", type=Path)
    batch.add_argument("--fixed-dt", type=float, default=.1)
    batch.add_argument("--dt-tolerance", type=float, default=NATIVE_DT_TOLERANCE)
    batch.add_argument("--limit-per-shard", type=int)
    batch.set_defaults(handler=convert_batch)
    publish_parser = commands.add_parser("publish")
    publish_parser.add_argument("--output", type=Path, required=True)
    publish_parser.add_argument("--destination", type=Path, default=Path("opengigaflow/resources/waymo"))
    publish_parser.set_defaults(handler=publish)
    verify = commands.add_parser("check")
    verify.add_argument("path", type=Path, help="Flat BIN directory, split root or optional manifest")
    verify.add_argument("--dt", type=float, default=.1)
    verify.set_defaults(handler=check_dataset)
    args = parser.parse_args()
    if args.command == "convert":
        if args.dataset_manifest and (args.inputs or args.split) or not args.dataset_manifest and not (args.inputs and args.split):
            parser.error("Use explicit paths and --split, or --dataset-manifest")
        if (not math.isfinite(args.fixed_dt) or args.fixed_dt <= 0 or not 0 < args.dt_tolerance <= NATIVE_DT_TOLERANCE
                or args.limit_per_shard is not None and args.limit_per_shard <= 0):
            parser.error("Invalid dt, tolerance or record limit")
    try:
        return args.handler(args)
    except (OSError, RuntimeError, ValueError, AssertionError, struct.error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
