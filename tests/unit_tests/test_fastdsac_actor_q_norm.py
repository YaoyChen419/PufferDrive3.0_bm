from dataclasses import asdict, replace

import pytest
import torch

from opengigaflow import rl
from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, actor_q_scale, build_fastdsac
from tensordict import TensorDict


@pytest.mark.parametrize("mode, expected", [("abs_mean", 5.0), ("std", 3.0)])
@pytest.mark.parametrize("min_scale", [1.0, 10.0])
def test_total_q_scale(mode, expected, min_scale):
    q_ev = torch.tensor([1.0, 2.0], requires_grad=True)
    q_dn = torch.tensor([1.0, 6.0], requires_grad=True)
    total_q = q_ev + q_dn
    scale = actor_q_scale(total_q, mode, min_scale)
    assert scale.ndim == 0
    assert scale.dtype == torch.float32
    assert not scale.requires_grad
    assert scale.item() == max(expected, min_scale)
    (-total_q / scale).mean().backward()
    expected_grad = torch.full_like(q_ev, -0.5 / scale)
    torch.testing.assert_close(q_ev.grad, expected_grad, rtol=0, atol=0)
    torch.testing.assert_close(q_dn.grad, q_ev.grad, rtol=0, atol=0)


def test_single_sample_std():
    assert actor_q_scale(torch.tensor([4.0]), "std", 1.0).item() == 1.0


@pytest.mark.parametrize("mode", [None, "none", "abs_mean", "std"])
def test_config_and_actor_update(mode):
    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.enabled=true",
        f"fastdsac.actor_q_norm_mode={mode if mode is not None else 'null'}",
        "fastdsac.actor_q_norm_min_scale=10.0",
    ])
    base = BaseArgs()
    args = replace(base, **rl.resolve_fastdsac_settings(config["fastdsac"], base))
    assert args.actor_q_norm_mode == mode
    assert args.actor_q_norm_min_scale == 10.0

    def update(norm_mode):
        torch.manual_seed(17)
        settings = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                            actor_q_norm_mode=norm_mode, actor_q_norm_min_scale=10.0,
                            demo_bc_weight=0.5, demo_bc_q_filter=True)
        learner = build_fastdsac(
            settings, 3, 2, "cpu",
            actor_factory=lambda: Actor(3, 2, 1, 8),
            critic_factory=lambda: Critic(3, 2, 8, settings.v_min, settings.v_max),
        )
        batch = TensorDict({
            "observations": torch.randn(16, 3),
            "actions": torch.randn(16, 2),
            "is_demo": torch.arange(16) % 2 == 0,
            "next": {
                "observations": torch.randn(16, 3),
                "rewards": torch.randn(16),
                "dones": torch.zeros(16, dtype=torch.long),
                "truncations": torch.zeros(16, dtype=torch.long),
            },
        }, [16])
        logs = learner.update(batch, 128, 0, log_actor=True, schedule=(True, True, False))
        return logs, learner

    legacy, legacy_learner = update(None)
    logs, learner = update(mode)
    for key in ("alpha_loss", "demo/bc_loss", "demo/q_filter_rate", "entropy"):
        torch.testing.assert_close(logs[key], legacy[key], rtol=0, atol=0)
    if mode in (None, "none"):
        assert logs["actor_q_scale"].item() == 1.0
        torch.testing.assert_close(logs["actor_loss"], legacy["actor_loss"], rtol=0, atol=0)
        for parameter, old_parameter in zip(learner.actor.parameters(), legacy_learner.actor.parameters()):
            torch.testing.assert_close(parameter, old_parameter, rtol=0, atol=0)
    else:
        assert logs["actor_q_scale"].item() >= 10.0
        entropy_term = -base.initial_alpha * legacy["entropy"]
        bc_term = 0.5 * legacy["demo/bc_loss"]
        expected = (legacy["actor_loss"] - entropy_term - bc_term) / logs["actor_q_scale"] + entropy_term + bc_term
        torch.testing.assert_close(logs["actor_loss"], expected)


@pytest.mark.parametrize("mode", ["invalid", "", "ABS_MEAN", 1])
def test_invalid_mode(mode):
    with pytest.raises(ValueError, match="actor_q_norm_mode"):
        BaseArgs(actor_q_norm_mode=mode)


@pytest.mark.parametrize("scale", [0, -1, float("nan"), float("inf"), None])
def test_invalid_scale(scale):
    with pytest.raises(ValueError, match="actor_q_norm_min_scale"):
        BaseArgs(actor_q_norm_min_scale=scale)


def test_legacy_checkpoint_defaults():
    settings = asdict(BaseArgs())
    del settings["actor_q_norm_mode"]
    del settings["actor_q_norm_min_scale"]
    assert BaseArgs.from_checkpoint(settings) == BaseArgs()
