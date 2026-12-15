"""Co-sim ObsReplayCapture: its frame call must track Drive.get_obs_html_frame and the replay must render."""

import os
import subprocess
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
import yaml

from opengigaflow import viz
from opengigaflow.ocean.cosim.arch import checkpoint_config_path, load_checkpoint_config, load_cosim_policy
from opengigaflow.ocean.cosim.obs_replay import ObsReplayCapture
from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import Drive

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MAP_DIR = os.path.join(REPO_ROOT, "opengigaflow", "resources", "sdc_replay_test")
NUM_GOALS = 3
STEP_COUNT = 5


@pytest.fixture(params=["ppo_discrete", "ppo_continuous", "fastdsac"])
def checkpoint_case(request):
    from opengigaflow.fast_dsac import BaseArgs
    from opengigaflow.ocean import torch as drive_torch

    cfg_path = os.path.join(REPO_ROOT, "opengigaflow", "config", "opengigaflow.yaml")
    with open(cfg_path) as config_file:
        cfg = yaml.safe_load(config_file)
    policy_cfg = cfg["policy"]
    for key in policy_cfg:
        if key.endswith("_input_size") or key.endswith("_hidden_size"):
            policy_cfg[key] = 16
    policy_cfg.update(backbone_num_layers=1, fused_slot_encoder=False)
    policy_cfg["action_type"] = "discrete" if request.param == "ppo_discrete" else "continuous"
    if request.param == "ppo_continuous":
        policy_cfg.update(continuous_std_min=0.05, continuous_std_max=0.5)
    env = _fixture_env()
    cfg["env"].update(
        num_goals=env.num_goals,
        reward_conditioning=bool(env.num_reward_coefs),
        obs_traffic_light_yellow_remaining=env.obs_traffic_light_yellow_remaining,
    )
    try:
        if request.param == "fastdsac":
            learner_args = BaseArgs(num_envs=1, actor_hidden_dim=16, action_distribution="tanh_mean_gaussian")
            actor = drive_torch.build_fastdsac_actor(env, policy_cfg, learner_args, "cpu")
            checkpoint = {"fastdsac_args": asdict(learner_args), "actor": actor.state_dict(), "config": cfg}
        else:
            actor = drive_torch.Drive(env, **policy_cfg)
            checkpoint = actor.state_dict()
        yield request.param, env, cfg, checkpoint, actor
    finally:
        env.close()


def test_loaded_policy_capture_renders_all_action_types(tmp_path, checkpoint_case):
    from opengigaflow.ocean.cosim.carla.shadow_ego import ShadowEgo
    from opengigaflow.pytorch import ACTION_SELECT_MEAN, clip_continuous_actions, sample_logits

    model_name, env, cfg, checkpoint, original = checkpoint_case
    checkpoint_path = tmp_path / "model.pt"
    torch.save(checkpoint, checkpoint_path)
    # CPU loading must override a saved CUDA encoder setting without changing the saved config.
    cfg["policy"]["fused_slot_encoder"] = True
    policy = load_cosim_policy(env, cfg, torch.load(checkpoint_path, weights_only=True), "cpu")
    assert cfg["policy"]["fused_slot_encoder"] is True
    assert not policy.training
    obs, _ = env.reset()
    capture = ObsReplayCapture(env, policy, tmp_path / model_name, max_steps=STEP_COUNT)
    shadow = ShadowEgo.__new__(ShadowEgo)
    shadow.env, shadow.policy, shadow.device, shadow._obs_html = env, policy, "cpu", capture
    for _ in range(STEP_COUNT):
        obs_tensor = torch.from_numpy(obs)
        with torch.no_grad():
            logits, value = policy.forward_eval(obs_tensor)
            original_logits, original_value = original.forward_eval(obs_tensor)
            if policy.is_continuous:
                torch.testing.assert_close(logits.loc, original_logits.loc)
                torch.testing.assert_close(logits.scale, original_logits.scale)
            else:
                torch.testing.assert_close(logits, original_logits)
            if value is not None:
                torch.testing.assert_close(value, original_value)
            action, _, entropy, continuous_action = sample_logits(
                logits, action_selection=ACTION_SELECT_MEAN, env_continuous=True, policy=policy
            )
        env_action = continuous_action if continuous_action is not None else action
        actions = clip_continuous_actions(env_action.float().numpy().reshape(len(obs), -1), env.single_action_space)
        assert np.isfinite(actions).all()
        assert np.all(np.abs(actions) <= 1.0)
        cosim_actions, aux = shadow._policy_actions(obs)
        np.testing.assert_allclose(cosim_actions, actions)
        capture.capture(obs, cosim_actions, aux, aux["action_index"])
        obs, *_ = env.step(actions)
    html_path = capture.write(render_html=True)
    assert os.path.getsize(html_path) > 0
    header, chunks = viz.read_replay_zlib(tmp_path / f"{model_name}.replay.zlib")
    assert header["action_type"] == ("continuous" if policy.is_continuous else "discrete")
    assert ("value" in chunks) is (model_name != "fastdsac")
    assert ("policy_probs" in chunks) is (model_name == "ppo_discrete")
    if policy.is_continuous:
        assert chunks["policy_mean"].shape == (STEP_COUNT, 1, 2)
        assert np.all(chunks["policy_std"] > 0)
    if model_name == "ppo_continuous":
        assert np.all(chunks["policy_std"] >= 0.05)
        assert np.all(chunks["policy_std"] <= 0.5)


def test_checkpoint_config_sources(tmp_path):
    embedded = {"policy": {"action_type": "continuous"}, "env": {"num_goals": 3}}
    checkpoint = tmp_path / "fastdsac_model.pt"
    torch.save({"fastdsac_args": {}, "config": embedded}, checkpoint)
    assert load_checkpoint_config(checkpoint_config_path(checkpoint)) == embedded
    yaml_config = {"policy": {"action_type": "discrete"}, "env": {"num_goals": 2}}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(yaml_config))
    assert load_checkpoint_config(checkpoint_config_path(checkpoint)) == yaml_config
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    assert checkpoint_config_path(models_dir / "model_1.pt") == config_path
    config_path.unlink()
    torch.save({}, checkpoint)
    with pytest.raises(ValueError, match="no config.yaml.*expected FastDSAC config"):
        load_checkpoint_config(checkpoint_config_path(checkpoint))


def test_native_selfplay_fast_checkpoint_and_replay(tmp_path, checkpoint_case):
    model_name, _, cfg, checkpoint, _ = checkpoint_case
    checkpoint_path = tmp_path / ("fastdsac_model.pt" if model_name == "fastdsac" else "final_model.pt")
    torch.save(checkpoint, checkpoint_path)
    if model_name != "fastdsac":
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    command = [
        sys.executable, "-m", "opengigaflow.rl", "eval", "selfplay_fast",
        f"load_model_path={checkpoint_path}", "train.device=cpu", "train.compile=false",
        "policy.fused_slot_encoder=false", "vec.num_envs=1", "vec.num_workers=1",
        "eval.num_agents=4", "eval.num_scenarios=1", "env.num_maps=1",
        "env.max_agents_per_env=4", "env.min_agents_per_env=1",
        "eval.render_scenarios=true", "eval.capture_observations=true",
        "eval.keep_zlib_replays=true", "eval.observation_replay_writer_count=1",
        "eval.output_subdir=check", "wandb=false", "tb=false",
    ]
    result = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    output_dir = tmp_path / "eval" / "selfplay_fast" / "check"
    assert (output_dir / "episode_metrics.csv").is_file()
    replay_paths = list(output_dir.rglob("*.replay.zlib"))
    assert len(replay_paths) == 1
    header, chunks = viz.read_replay_zlib(replay_paths[0])
    assert header["frames"] == 500
    assert ("value" in chunks) is (model_name != "fastdsac")
    assert ("policy_probs" in chunks) is (model_name == "ppo_discrete")
    if model_name != "ppo_discrete":
        assert {"policy_mean", "policy_std"} <= chunks.keys()
    assert any(page.name != "index.html" for page in output_dir.rglob("*.html"))


def _fixture_env():
    return Drive(
        num_agents=1,
        min_agents_per_env=1,
        max_agents_per_env=1,
        num_maps=1,
        map_dir=MAP_DIR,
        simulation_mode="replay",
        goal_source="gt",
        control_mode="control_sdc_only",
        sdc_controller="replay",
        non_sdc_controller="replay",
        scenario_length=400,
        resample_frequency=1_000_000,
        termination_mode=False,
        num_goals=NUM_GOALS,
        goal_radius=2.0,
    )


def test_capture_writes_goal_reward_coef_chunks(tmp_path):
    env = _fixture_env()
    obs, _ = env.reset()
    capture = ObsReplayCapture(env, None, tmp_path / "route", max_steps=STEP_COUNT)
    for _ in range(STEP_COUNT):
        actions = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
        capture.capture(obs, actions, {}, None)
        obs, *_ = env.step(actions)
    sdc_idx = env.get_state()[0]["active_agent_indices"][0]
    html_path = capture.write(render_html=True)
    env.close()

    assert len(capture) == STEP_COUNT
    assert os.path.getsize(html_path) > 0
    _, chunks = viz.read_replay_zlib(str(tmp_path / "route.replay.zlib"))
    agent_cap = capture.agent_cap
    assert chunks["goals_f32"].shape == (STEP_COUNT, agent_cap, NUM_GOALS * binding.GOAL_XY_FIELDS)
    assert chunks["rewards_f32"].shape == (STEP_COUNT, agent_cap, binding.REWARD_F32_FIELDS)
    assert chunks["coefs_f32"].shape == (STEP_COUNT, agent_cap, binding.NUM_REWARD_COEFS)
    assert np.any(chunks["goals_f32"][0, sdc_idx] != 0.0)
    assert np.any(chunks["coefs_f32"][0, sdc_idx] != 0.0)
