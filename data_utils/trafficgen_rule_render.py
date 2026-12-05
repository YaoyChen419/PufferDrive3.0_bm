"""Render a native WOMD BIN using only OpenGigaFlow IDM or PDM (no checkpoint)."""
import argparse
from pathlib import Path
import json

import numpy as np


def rollout(path, controller, seed):
    from opengigaflow.ocean.drive.drive import Drive
    from opengigaflow.ocean.drive import binding
    from data_utils.mirror_map_bin import read_bin

    data = read_bin(path)
    if "waymo_identity" not in data or data["log_length"] != 91:
        raise ValueError("Expected a 91-frame WOMD native BIN")
    count = len(data["agents"])
    env = Drive(map_dir=str(path.resolve()), num_maps=1,
                num_agents=max(256, count), max_agents_per_env=max(150, count),
                simulation_mode="replay", control_mode="multi_policy_train",
                num_policy_agents=min(8, count), goal_source="gt_map",
                sdc_controller=controller, non_sdc_controller=controller,
                non_vehicle_controller="replay", replay_expert_agents=0,
                dt=0.1, scenario_length=90, resample_frequency=90,
                eval_mode=1, num_eval_scenarios=1, seed=seed,
                termination_mode=False, stagger_first_episode=False,
                collision_behavior="stop", offroad_behavior="stop",
                traffic_light_behavior="stop", stop_sign_behavior="stop",
                traffic_lights_enabled=True, stop_signs_enabled=True,
                capture_replay=True)
    try:
        env.reset(seed=seed)
        if env.num_envs != 1:
            raise RuntimeError("Expected exactly one scene")
        capture = env._replay_captures[0]
        actions = np.zeros_like(env.actions)
        controller_frames = []
        for _ in range(90):
            agents = env.get_state()[0]["agents"]
            if any("controller" not in agent for agent in agents):
                raise RuntimeError("Native controller diagnostics missing; rebuild C extension from latest branch.")
            controller_frames.append([agent["controller"] for agent in agents])
            env.step(actions)
        if len(capture["frames"]["agent_f32"]) != 90:
            raise RuntimeError("Incomplete native rollout")
        frames = {k: np.stack(v) for k, v in capture["frames"].items()}
        ints = frames["agent_i32"]
        visible = ints[..., 2].astype(bool)
        vehicles = visible & (ints[..., 1] == 1)
        expected = binding.CONTROLLER_IDM if controller == "idm" else binding.CONTROLLER_PDM
        actual = np.asarray(controller_frames, dtype=np.int32)
        if actual.shape != visible.shape:
            raise RuntimeError(f"Controller/frame shape mismatch: {actual.shape} vs {visible.shape}")
        wrong = vehicles & (actual != expected)
        if not vehicles.any() or wrong.any():
            found, counts = np.unique(actual[vehicles], return_counts=True)
            first = np.argwhere(wrong)[:10].tolist()
            raise RuntimeError(f"Expected controller {expected}; actual counts {dict(zip(found.tolist(), counts.tolist()))}; first mismatches (frame, agent index): {first}")
        frames["controller_i32"] = actual
        print("Verified controller for all visible vehicle frames:", controller)
        return data, capture["scenario"], frames
    finally:
        env.close()


def render(data, scenario, frames, output, controller):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon

    flt, ints, traffic = (frames[k] for k in ("agent_f32", "agent_i32", "traffic_i16"))
    sdc = data["waymo_identity"]["sdc_agent_index"]
    n = len(flt)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_aspect("equal")
    ax.set_facecolor("#eeeeee")
    for road in data["roads"]:
        xy = np.column_stack((road["x"], road["y"]))
        if len(xy) >= 2:
            lane = 0 <= road["type"] <= 9
            ax.plot(*xy.T, color="#a3a3a3" if lane else "#434343",
                    lw=0.65 if lane else 1.0, ls="--" if lane else "-", alpha=.8)
    ax.autoscale_view()
    ax.margins(.035)
    ax.set_autoscale_on(False)
    def color(i, t):
        if i == sdc:
            return "#169b52"
        return "#2563eb" if t == 1 else "#cf8521"
    for j in range(flt.shape[1]):
        valid = ints[:, j, 2].astype(bool)
        if not valid.any():
            continue
        i, typ = ints[np.flatnonzero(valid)[0], j, :2]
        xy = flt[:, j, :2].copy()
        xy[~valid] = np.nan
        ax.plot(*xy.T, color=color(i, typ), lw=1.0, alpha=.65)
    cars = []
    for j in range(flt.shape[1]):
        patch = Polygon(np.zeros((4, 2)), closed=True, zorder=5)
        ax.add_patch(patch)
        cars.append(patch)
    lines = LineCollection([], linewidths=2.5, zorder=6)
    ax.add_collection(lines)
    controls = scenario["traffic_elements"] or []
    def update(t):
        for j, patch in enumerate(cars):
            valid = bool(ints[t, j, 2])
            patch.set_visible(valid)
            if not valid:
                continue
            i, typ = ints[t, j, :2]
            x, y, _, h, l, w = flt[t, j, :6]
            corners = np.array([[l,w],[l,-w],[-l,-w],[-l,w]]) / 2
            rot = np.array([[np.cos(h),-np.sin(h)],[np.sin(h),np.cos(h)]])
            patch.set_xy(corners @ rot.T + [x,y])
            patch.set_facecolor(color(i, typ))
        segments, colors = [], []
        for j, control in enumerate(controls):
            if not traffic[t, j, 0]:
                continue
            segments.append(np.asarray(control["stop_line"]).reshape(2,3)[:, :2])
            colors.append({1:"#dc2626",2:"#eab308",3:"#16a34a"}.get(int(traffic[t,j,2]),"#888888"))
        lines.set_segments(segments)
        if colors:
            lines.set_color(colors)
        ax.set_title(f"TrafficGen initialization + OpenGigaFlow {controller.upper()} | {t*.1:.1f} s")
        return cars + [lines]
    update(0)
    fig.savefig(output / "trajectories.png", dpi=180)
    animation = FuncAnimation(fig, update, frames=n, interval=100)
    animation.save(output / "rollout.gif", writer=PillowWriter(fps=10), dpi=90)
    plt.close(fig)
    np.savez_compressed(output / "native_frames.npz", **frames)
    report = dict(controller=controller, frames=n, dt_s=0.1,
                  vehicle_frames=int(((ints[...,1]==1)&(ints[...,2]!=0)).sum()),
                  traffic_controls=len(controls),
                  note="All visible vehicles verified as native rule controller; logged endpoints retained as goal references. Expert replay override disabled for this diagnostic only.")
    motion = []
    for j in range(flt.shape[1]):
        valid = (ints[:, j, 2] != 0) & (ints[:, j, 1] == 1)
        if not valid.any():
            continue
        consecutive = valid[1:] & valid[:-1]
        distance = float(np.linalg.norm(np.diff(flt[:, j, :2], axis=0)[consecutive], axis=1).sum())
        motion.append(dict(agent=int(ints[np.flatnonzero(valid)[0], j, 0]), distance_m=distance))
    report["vehicle_motion"] = motion
    report["moving_vehicles"] = sum(a["distance_m"] > 0.5 for a in motion)
    report["visible_vehicles"] = len(motion)
    print("Moving vehicles (>0.5 m):", report["moving_vehicles"], "/", len(motion))
    (output / "report.json").write_text(json.dumps(report, indent=2))
    print(output.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("map", type=Path)
    p.add_argument("--controller", choices=("idm", "pdm"), default="idm")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory")
    from data_utils.trafficgen_rule_routes import add_rule_routes
    args.output.mkdir(parents=True)
    routed = args.output / "routed.bin"
    add_rule_routes(args.map, routed, args.output / "route_report.json")
    render(*rollout(routed, args.controller, args.seed), args.output, args.controller)


if __name__ == "__main__":
    main()
