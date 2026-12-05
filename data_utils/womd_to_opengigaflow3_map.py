"""Combine the original SPICED vehicle export with a native 3.0 map and replay BIN."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from data_utils.mirror_map_bin import AGENT_FLOAT_COLUMNS, read_bin, write_bin
from tools.waymo_converter.bin_adapter import build_bin_projection
from tools.waymo_converter.parser import build_canonical
from tools.waymo_converter.validator import conversion_report, validate_bin
from waymo.canonical_schema import json_codec

OBJECT_TYPES = {"vehicle": 1, "pedestrian": 2, "cyclist": 3}
RAW_DIMS = ("length", "width", "height")
MAX_TIMING_DRIFT_S = 0.001


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _scenario(path, record, pipeline):
    payload = path.read_bytes() if path.suffix == ".pb" and record == 0 else None
    if payload is None and path.suffix != ".pb":
        payload = next((data for i, _, data in pipeline.records(path) if i == record), None)
    if payload is None:
        raise ValueError(f"No WOMD record {record} in {path}")
    return pipeline.scenario_pb2.Scenario.FromString(payload)


def _pack_agents(proto, converted, origin, projection):
    times = np.asarray(proto.timestamps_seconds)
    intervals = np.diff(times)
    if len(times) < 2 or not np.isfinite(times).all() or np.any(intervals <= 0):
        raise ValueError("No positive replay timebase")
    dt = float((times[-1] - times[0]) / (len(times) - 1))
    drift = float(np.max(np.abs(times - times[0] - np.arange(len(times)) * dt)))
    if drift > MAX_TIMING_DRIFT_S:
        raise ValueError("Native BIN cannot encode a variable timebase")
    count = len(times)
    if proto.dynamic_map_states and len(proto.dynamic_map_states) != count:
        raise ValueError("Dynamic traffic and vehicle timestamps differ")
    sdc = proto.sdc_track_index if proto.HasField("sdc_track_index") else -1
    if not 0 <= sdc < len(proto.tracks):
        raise ValueError("WOMD SDC index is missing or invalid")
    order = [sdc, *(i for i in range(len(proto.tracks)) if i != sdc)]
    by_index = {source_idx: target_idx for target_idx, source_idx in enumerate(order)}
    source_ids = []
    expected = []
    for target, index in enumerate(order):
        obj, track = converted["objects"][index], proto.tracks[index]
        valid = tuple(map(int, obj["valid"]))
        if obj["id"] != track.id or len(track.states) != count or valid != tuple(int(x.valid) for x in track.states):
            raise ValueError(f"SPICED and raw track do not match at index {index}")
        source_ids.append(track.id)
        expected.append(dict(track_id=track.id, spiced_index=index, bin_index=target, is_sdc=index == sdc,
                             spiced_expert=bool(obj["mark_as_expert"]), valid_steps=sum(valid)))
        cols = {}
        for axis, offset in zip("xyz", origin):
            cols[axis] = [float(point[axis]) - offset if active else float(point[axis])
                          for point, active in zip(obj["position"], valid, strict=True)]
        cols["h"] = list(obj["heading"])
        for axis in "xy":
            cols["v" + axis] = [point[axis] for point in obj["velocity"]]
        for column, name in zip(("len", "wid", "hgt"), RAW_DIMS):
            cols[column] = [getattr(state, name) if state.HasField(name) else obj[name] for state in track.states]
        cols["valid"] = valid
        if any(len(cols[key]) != count or not np.isfinite(cols[key]).all() for key in AGENT_FLOAT_COLUMNS):
            raise ValueError(f"Invalid 3.0 float columns for track {track.id}")
        goal = tuple(float(obj["goalPosition"][axis]) - offset for axis, offset in zip("xyz", origin))
        projection["agents"].append(dict(id=target, type=OBJECT_TYPES[obj["type"]], T=count, cols=cols, route=[],
                                         route_gt_len=0, goal=goal, mark_as_expert=int(obj["mark_as_expert"])))
    id_to_index = {track: i for i, track in enumerate(source_ids)}
    if any(i not in id_to_index for i in proto.objects_of_interest) or any(
            not item.HasField("track_index") or item.track_index not in by_index for item in proto.tracks_to_predict):
        raise ValueError("Invalid track metadata reference")
    projection.update(log_length=count, log_dt=dt,
                      objects_of_interest=[id_to_index[x] for x in proto.objects_of_interest],
                      tracks_to_predict=[by_index[p.track_index] for p in proto.tracks_to_predict])
    projection["waymo_identity"] = dict(sdc_agent_index=by_index[sdc], sdc_track_index=sdc,
                                        tracks=tuple(zip(order, source_ids, strict=True)))
    return tuple(source_ids), expected, drift


def _verify_round_trip(actual, expected):
    if actual["waymo_identity"] != expected["waymo_identity"]:
        raise ValueError("BIN round trip changed Waymo identity")
    for section in ("roads", "traffic", "agents", "objects"):
        if len(actual[section]) != len(expected[section]):
            raise ValueError(f"BIN round trip changed {section} count")
    for before, after in zip(expected["agents"], actual["agents"], strict=True):
        for key in ("id", "type", "T", "mark_as_expert"):
            if before[key] != after[key]:
                raise ValueError(f"BIN round trip changed agent {key}")
        for key, values in before["cols"].items():
            dtype = np.int32 if key == "valid" else np.float32
            if not np.array_equal(np.asarray(values, dtype=dtype), after["cols"][key]):
                raise ValueError(f"BIN round trip changed {key} at agent {before['id']}")
        if not np.array_equal(np.asarray(before["goal"], dtype=np.float32), after["goal"]):
            raise ValueError(f"BIN round trip changed agent goal {before['id']}")
    for b, a in zip(expected["traffic"], actual["traffic"], strict=True):
        if list(a["states"]) != b["states"]:
            raise ValueError("BIN round trip changed signal timeline")
    for b, a in zip(expected["roads"], actual["roads"], strict=True):
        if "widths" in b and not np.array_equal(np.asarray(b["widths"], dtype=np.float32), a["widths"]):
            raise ValueError("BIN round trip changed lane widths")
    if actual["objects"] != expected["objects"]:
        raise ValueError("BIN round trip changed legacy Objects")


def _preserve_objects(args, canonical, projection):
    if args.objects_from is None:
        return
    source = read_bin(args.objects_from)
    source_frame = json_codec.load(args.objects_frame, type(canonical)).metadata
    if (source["scenario_id"].rstrip(b"\0") != projection["scenario_id"].rstrip(b"\0")
            or source_frame.source.scenario_id != canonical.metadata.source.scenario_id
            or source_frame.frame != canonical.metadata.frame):
        raise ValueError("Existing Objects require matching Scenario and canonical coordinate frame")
    if source["log_length"] != projection["log_length"] or not math.isclose(source["log_dt"], projection["log_dt"], rel_tol=1e-7):
        raise ValueError("Existing Objects require the same replay timebase")
    projection["objects"] = source["objects"]


def convert(input_path, record, directory, args, spiced, *, proto=None, keep_spiced=True):
    from tools.waymo_converter.structured_geometry import apply_signals, apply_widths

    enhanced, pipeline = spiced
    if directory.exists():
        raise FileExistsError(directory)
    if proto is None:
        proto = _scenario(input_path, record, pipeline)
    canonical, scenario, unsupported = build_canonical(proto, input_path, record, args.proto_revision, None, args.split)
    projection, index, notes = build_bin_projection(canonical, f"{canonical.metadata.map_id}:drive-structured-v1",
                                                   args.max_connection_gap_m, args.geometry_tolerance_m,
                                                   allow_one_sided=True)
    notes["filtered_features"] += unsupported
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".structured-", dir=directory.parent) as work:
        stage = Path(work) / "output"
        stage.mkdir()
        spiced_path = stage / "spiced" / "map_000.bin"
        converted = enhanced.write(proto, input_path.name, spiced_path)
        raw, _ = enhanced.read(spiced_path)
        if raw != proto:
            raise ValueError("SPICED output changed the original Scenario")
        if not keep_spiced:
            spiced_path.unlink()
            spiced_path.parent.rmdir()
        ids, actors, drift = _pack_agents(proto, converted, canonical.metadata.frame.source_origin, projection)
        _preserve_objects(args, canonical, projection)
        boundaries, widths = apply_widths(canonical, projection["roads"], index)
        signals, skipped = apply_signals(canonical, scenario, projection, index, boundaries)
        projection.update(has_phase_section=True, has_width_section=True)
        index = replace(index, agents_by_index=ids,
                        traffic_by_index=index.traffic_by_index + tuple(row["feature_id"] for row in signals))
        binary = stage / "map.bin"
        write_bin(projection, binary)
        actual = read_bin(binary)
        validate_bin(actual)
        _verify_round_trip(actual, projection)
        for name, model in (("canonical_map", canonical), ("scenario", scenario), ("bin_index_mapping", index)):
            json_codec.dump(model, stage / f"{name}.json")
        _json(stage / "lane_width_quality.json", widths)
        _json(stage / "vehicle_compatibility.json", dict(
            scenario_id=proto.scenario_id, original_sdc_index=proto.sdc_track_index, bin_sdc_index=projection["waymo_identity"]["sdc_agent_index"],
            n_frames=projection["log_length"], log_dt_s=projection["log_dt"],
            vehicle_origin_xyz=canonical.metadata.frame.source_origin, vehicles=actors,
            max_log_timing_drift_s=drift, original_scenario_roundtrip=True, native_tracks_roundtrip=True))
        report = conversion_report(canonical, projection, index, notes, binary.stat().st_size)
        report.update(scenario_id=proto.scenario_id, agent_records=len(ids), object_records=len(actual["objects"]),
                      log_frames=projection["log_length"], log_dt_s=projection["log_dt"],
                      source_file=input_path.name, record_index=record, source_split=args.split,
                      endpoint_gap_threshold_m=args.max_connection_gap_m,
                      geometry_simplify_tolerance_m=args.geometry_tolerance_m,
                      signal_records=signals, signal_omissions=skipped, optional_bin_sections=["TLPHASE1", "LANEWID1", "WOMDID01"],
                      width_side_samples=dict(Counter(side["kind"] for points in widths.values()
                                                      for point in points for side in point)))
        _json(stage / "conversion_report.json", report)
        if directory.exists():
            raise FileExistsError(directory)
        stage.rename(directory)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="+", help="Uncompressed TFRecord or a serialized Scenario .pb")
    cli.add_argument("--records", nargs="+", type=int, default=[0])
    cli.add_argument("--output", type=Path, required=True, help="New directory for one record or root for selected batch")
    cli.add_argument("--spiced-root", type=Path, required=True)
    cli.add_argument("--split", default="training")
    cli.add_argument("--proto-revision", default="99a4cb3ff07e2fe06c2ce73da001f850f628e45a")
    cli.add_argument("--geometry-tolerance-m", type=float, default=0.02)
    cli.add_argument("--max-connection-gap-m", type=float, default=2.0)
    cli.add_argument("--objects-from", type=Path)
    cli.add_argument("--objects-frame", type=Path, help="Canonical Map JSON recording the existing Objects frame")
    args = cli.parse_args()
    if (min(args.records) < 0 or len(set(args.records)) != len(args.records)
            or not math.isfinite(args.geometry_tolerance_m) or args.geometry_tolerance_m < 0
            or not math.isfinite(args.max_connection_gap_m) or args.max_connection_gap_m <= 0):
        cli.error("Records must be unique nonnegative indices; invalid geometry tolerance or connection distance")
    single = len(args.input) == len(args.records) == 1
    if bool(args.objects_from) != bool(args.objects_frame) or (args.objects_from and not single):
        cli.error("Use --objects-from and --objects-frame together on one record")
    if not (args.spiced_root / "tools/waymo_task_clustering/enhanced_bin.py").is_file():
        cli.error("--spiced-root must contain the original WOMD converter")
    sys.path.insert(0, str(args.spiced_root.resolve()))
    from tools.waymo_task_clustering import enhanced_bin, pipeline

    for serial, path in enumerate(args.input):
        for record in args.records:
            directory = args.output if single else args.output / f"{serial:03d}-{record:06d}"
            try:
                report = convert(path, record, directory, args, (enhanced_bin, pipeline))
            except (OSError, ValueError, RuntimeError) as exc:
                cli.exit(1, f"{path.name} record {record}: {exc}\n")
            print(f"{directory}: {report['scenario_id']} | {report['agent_records']} agents | "
                  f"{report['exported_lanes']} lanes | {report['exported_traffic_controls']} traffic controls")


if __name__ == "__main__":
    main()
