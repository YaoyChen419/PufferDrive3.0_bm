"""Preview CAT with replay ego; run from the CAT repository in its own environment."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import numpy as np


def capture_agents(env, names):
    objects = env.engine.get_objects(names)
    rows = {}
    for name, obj in objects.items():
        rows[str(name)] = [float(obj.position[0]), float(obj.position[1]),
                           float(obj.heading_theta), float(obj.top_down_length),
                           float(obj.top_down_width)]
    if "default_agent" not in rows:
        raise RuntimeError("Replay ego missing from captured simulation objects")
    return rows


def simulate(env, generator, names, max_steps, adversarial):
    frames = [capture_agents(env, names)]
    crashed = False
    done = False
    for _ in range(max_steps):
        if not adversarial:
            generator.log_AV_history()
        _, _, done, _ = env.step([1.0, 0.0])
        frames.append(capture_agents(env, names))
        crashed = bool(env.vehicle.ego_crash_flag)
        if done or (adversarial and crashed):
            break
    generator.after_episode()
    return frames, dict(crashed=crashed, steps=len(frames)-1,
                        ended=bool(done), step_limit_reached=not done and not (adversarial and crashed))


def export_media(scenario, frames, adversary_id, bounds, destination, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(8, 8))
    for feature in scenario["map_features"].values():
        points = feature.get("polyline", feature.get("polygon"))
        if points is None:
            continue
        points = np.asarray(points)
        if points.ndim != 2 or len(points) < 2:
            continue
        lane = str(feature["type"]).startswith("LANE")
        ax.plot(points[:, 0], points[:, 1], color="#bbbbbb" if lane else "#666666",
                lw=.5 if lane else .8, ls="--" if lane else "-")
    ax.set_aspect("equal")
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_xlabel("World x (m)")
    ax.set_ylabel("World y (m)")
    names = sorted({name for frame in frames for name in frame})

    def color(name):
        if name == "default_agent":
            return "#169b52"
        return "#dc2626" if name == str(adversary_id) else "#2563eb"

    patches = {}
    for name in names:
        xy = np.array([frame.get(name, [np.nan, np.nan])[:2] for frame in frames])
        ax.plot(xy[:, 0], xy[:, 1], color=color(name), lw=.7, alpha=.55)
        patch = Polygon(np.zeros((4, 2)), closed=True, color=color(name), zorder=4)
        ax.add_patch(patch)
        patches[name] = patch

    def update(step):
        for name, patch in patches.items():
            state = frames[step].get(name)
            patch.set_visible(state is not None)
            if state is None:
                continue
            x, y, heading, length, width = state
            corners = np.array([[length, width], [length, -width],
                                [-length, -width], [-length, width]]) / 2
            rotation = np.array([[np.cos(heading), -np.sin(heading)],
                                 [np.sin(heading), np.cos(heading)]])
            patch.set_xy(corners @ rotation.T + [x, y])
        ax.set_title(f"{title} | step {step} | ego green, opponent red")
        return list(patches.values())

    update(0)
    fig.tight_layout()
    fig.savefig(destination.with_suffix(".png"), dpi=160)
    animation = FuncAnimation(fig, update, frames=len(frames), interval=100)
    animation.save(destination.with_suffix(".gif"), writer=PillowWriter(fps=10), dpi=90)
    plt.close(fig)
    destination.with_suffix(".json").write_text(json.dumps(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat-root", type=str, default=str(Path.cwd()))
    parser.add_argument("--preview-data", type=str, default="raw_scenes_500")
    parser.add_argument("--preview-output", type=str, required=True)
    parser.add_argument("--preview-start", type=int, default=0)
    parser.add_argument("--preview-count", type=int, default=3)
    parser.add_argument("--dataset-count", type=int, default=500)
    parser.add_argument("--preview-max-steps", type=int, default=90)
    parser.add_argument("--OV_traj_num", type=int, default=32)
    parser.add_argument("--AV_traj_num", type=int, default=1)
    preliminary, _ = parser.parse_known_args()
    root = Path(preliminary.cat_root).resolve()
    if Path.cwd().resolve() != root:
        parser.error("Run with the CAT repository as the working directory")
    if preliminary.preview_count < 1 or preliminary.preview_start < 0:
        parser.error("Invalid preview range")
    if preliminary.preview_start + preliminary.preview_count > preliminary.dataset_count:
        parser.error("Preview range exceeds dataset-count")
    if preliminary.preview_max_steps < 1:
        parser.error("preview-max-steps must be positive")
    if Path(preliminary.preview_output).exists():
        parser.error("Choose a new output directory")
    for path in [root / "advgen/pretrained/densetnt.bin", Path(preliminary.preview_data)]:
        if not path.exists():
            parser.error(f"Missing asset: {path}")
    sys.path.insert(0, str(root))

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    from metadrive.envs.real_data_envs.waymo_env import WaymoEnv
    from metadrive.policy.replay_policy import ReplayEgoCarPolicy
    from advgen.adv_generator import AdvGenerator

    generator = AdvGenerator(parser)
    args = parser.parse_args()
    args.preview_data = Path(args.preview_data)
    args.preview_output = Path(args.preview_output)
    args.preview_output.mkdir(parents=True)
    env = WaymoEnv(dict(agent_policy=ReplayEgoCarPolicy, reactive_traffic=False,
                       use_render=False, data_directory=str(args.preview_data.resolve()),
                       num_scenarios=args.dataset_count, force_reuse_object_name=True,
                       sequential_seed=True,
                       vehicle_config=dict(show_navi_mark=False, show_dest_mark=False)))
    reports = []
    try:
        for scene_idx in range(args.preview_start, args.preview_start + args.preview_count):
            env.reset(force_seed=scene_idx)
            scenario = copy.deepcopy(env.engine.data_manager._scenario[env.current_seed])
            ego_id = scenario["metadata"]["sdc_id"]
            interest = scenario["metadata"]["objects_of_interest"]
            if len(interest) != 2 or ego_id not in interest:
                raise ValueError(f"Scene {scene_idx}: expected ego and one opponent in objects_of_interest")
            opponent_id = next(name for name in interest if name != ego_id)
            if scenario["tracks"][opponent_id]["type"] != "VEHICLE":
                raise ValueError(f"Scene {scene_idx}: opponent is not a vehicle")
            names = ["default_agent"] + [name for name in scenario["tracks"] if name != ego_id]
            generator.before_episode(env)
            raw, raw_report = simulate(env, generator, names, args.preview_max_steps, False)
            env.reset(force_seed=scene_idx)
            env.vehicle.ego_crash_flag = False
            generator.before_episode(env)
            started = time.perf_counter()
            _, trajectory, _, predicted_collision = generator.generate()
            generation_seconds = time.perf_counter() - started
            env.engine.traffic_manager.set_adv_info(generator.adv_agent, generator.adv_traj)
            generated, generated_report = simulate(env, generator, names, args.preview_max_steps, True)
            if not any(str(opponent_id) in frame for frame in generated):
                raise RuntimeError("Opponent not found by source ID; cannot verify capture identity")
            directory = args.preview_output / f"scene_{scene_idx:03d}"
            directory.mkdir()
            np.save(directory / "opponent_trajectory.npy", np.asarray(trajectory))
            xy = np.array([state[:2] for frames in (raw, generated)
                           for frame in frames for state in frame.values()])
            lower, upper = xy.min(axis=0)-20, xy.max(axis=0)+20
            bounds = [lower[0], upper[0], lower[1], upper[1]]
            export_media(scenario, raw, opponent_id, bounds, directory / "original", "Original replay")
            export_media(scenario, generated, opponent_id, bounds, directory / "cat", "CAT + replay ego")
            report = dict(scene_idx=scene_idx, opponent_id=str(opponent_id),
                          generation_seconds=generation_seconds,
                          predicted_collision=bool(predicted_collision), original=raw_report,
                          generated=generated_report, ego_controller="ReplayEgoCarPolicy",
                          background_controller="log replay", playback_fps=10,
                          note="Diagnostic only: no realism, avoidability or background collision filtering applied.")
            (directory / "report.json").write_text(json.dumps(report, indent=2))
            reports.append(report)
            (args.preview_output / "summary.json").write_text(json.dumps(reports, indent=2))
            print(f"Saved {directory.resolve()}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
