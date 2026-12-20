from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from opengigaflow import APIUsageError, rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.fast_dsac import Actor, BaseArgs
from opengigaflow.ocean.torch import FastDSACDriveActor


@pytest.mark.parametrize("overrides", [
    {"rollout_noise_scale_min": -0.1},
    {"rollout_noise_scale_min": 1.1},
    {"rollout_noise_scale_max": 0.0},
    {"rollout_noise_scale_max": float("inf")},
    {"rollout_noise_scale_min": float("nan")},
    {"rollout_noise_scale_min": 0.0},
    {"rollout_noise_schedule": "invalid"},
])
def test_invalid_settings(overrides):
    with pytest.raises(ValueError, match="rollout_noise"):
        replace(BaseArgs(), **overrides)
    config = rl.load_config(rl.ENV_NAME, ["fastdsac.enabled=true"])
    config["fastdsac"].update(overrides)
    with pytest.raises(APIUsageError, match="rollout_noise"):
        validate_opengigaflow_config(config, "test")


def test_config_and_legacy_checkpoint():
    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.enabled=true", "fastdsac.rollout_noise_scale_min=0.0",
        "fastdsac.rollout_noise_scale_max=1.5", "fastdsac.rollout_noise_schedule=linear",
    ])
    validate_opengigaflow_config(config, "test")
    base = BaseArgs()
    args = replace(base, **rl.resolve_fastdsac_settings(config["fastdsac"], base))
    assert (args.rollout_noise_scale_min, args.rollout_noise_scale_max, args.rollout_noise_schedule) == (0.0, 1.5, "linear")
    legacy = {key: value for key, value in asdict(base).items() if not key.startswith("rollout_noise_")}
    restored = BaseArgs.from_checkpoint(legacy)
    assert restored.rollout_noise_scale_min is None
    assert rl.build_fastdsac_rollout_noise(12, 3, restored, "cpu") is None


@pytest.mark.parametrize("schedule, minimum, expected", [
    ("linear", 0.0, [0.0, 0.5, 1.0]),
    ("geometric", 0.01, [0.01, 0.1, 1.0]),
])
def test_worker_scales(schedule, minimum, expected):
    args = BaseArgs(rollout_noise_scale_min=minimum, rollout_noise_schedule=schedule)
    scales = rl.build_fastdsac_rollout_noise(12, 3, args, "cpu")
    assert scales.shape == (12, 1)
    assert scales.dtype == torch.float32
    torch.testing.assert_close(scales.reshape(3, 4), torch.tensor(expected)[:, None].expand(3, 4))
    torch.testing.assert_close(rl.build_fastdsac_rollout_noise(4, 1, args, "cpu"), torch.full((4, 1), minimum))
    equal = replace(args, rollout_noise_scale_min=1.0)
    torch.testing.assert_close(rl.build_fastdsac_rollout_noise(12, 3, equal, "cpu"), torch.ones(12, 1))


@pytest.mark.parametrize("distribution", ["gaussian", "tanh_mean_gaussian", "tanh_gaussian"])
@pytest.mark.parametrize("drive", [False, True])
@pytest.mark.parametrize("return_log_prob", [False, True])
def test_actor_rollout_noise(distribution, drive, return_log_prob):
    head = Actor(3, 2, 4, 16, device="cpu", action_distribution=distribution)
    actor = FastDSACDriveActor(torch.nn.Identity(), head, True) if drive else head
    observations = torch.ones(4, 3)
    mean, _ = actor.get_actions(observations, is_deterministic=True)
    torch.manual_seed(12)
    original, _ = actor.get_actions(observations, return_log_prob=return_log_prob)
    torch.manual_seed(12)
    unchanged, _ = actor.get_actions(observations, return_log_prob=return_log_prob, noise_scale=None)
    assert torch.equal(original, unchanged)
    torch.manual_seed(12)
    scaled, log_prob = actor.get_actions(observations, return_log_prob=return_log_prob,
                                         noise_scale=torch.tensor([[0.0], [0.5], [1.0], [2.0]]))
    assert torch.equal(scaled[0], mean[0])
    assert torch.equal(scaled[2], original[2])
    assert not torch.equal(scaled[1], original[1])
    if return_log_prob:
        assert torch.isfinite(log_prob).all()
    deterministic, _ = actor.get_actions(observations, is_deterministic=True, noise_scale=torch.ones(4, 1))
    assert torch.equal(deterministic, mean)


def test_collection_uses_current_worker_block():
    scales = torch.arange(12, dtype=torch.float32).reshape(-1, 1)
    observations = torch.zeros(4, 3)
    def policy(obs, *, return_log_prob, noise_scale):
        assert not return_log_prob
        assert torch.equal(noise_scale, scales[4:8])
        return noise_scale, None
    collector = SimpleNamespace(rollout_noise=scales, agent_ids=np.arange(4, 8), send=lambda actions: None)
    learner = SimpleNamespace(amp_device_type="cpu", amp_dtype=torch.bfloat16, amp_enabled=False,
                              normalize_obs=lambda obs: obs, policy=policy)
    rl.send_fastdsac_actions(collector, learner, observations)


@pytest.mark.parametrize("distribution", ["gaussian", "tanh_mean_gaussian", "tanh_gaussian"])
def test_compiled_rollout_noise(distribution):
    head = Actor(3, 2, 4, 16, device="cpu", action_distribution=distribution)
    actor = FastDSACDriveActor(torch.nn.Identity(), head, True)
    policy = torch.compile(actor.get_actions, backend="eager", fullgraph=True)
    observations = torch.ones(4, 3)
    mean, _ = actor.get_actions(observations, is_deterministic=True)
    actions, _ = policy(observations, return_log_prob=False, noise_scale=torch.zeros(4, 1))
    assert torch.equal(actions, mean)
