from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from opengigaflow import rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, FastDSACReplay, actor_target_kl, build_fastdsac
from opengigaflow.ocean.torch import FastDSACDriveActor


def build(args, device="cpu", drive=False):
    def actor_factory():
        head = Actor(3, 2, 1, 16, device=device, action_distribution=args.action_distribution)
        if drive:
            backbone = torch.nn.Linear(3, 3, device=device)
            return FastDSACDriveActor(backbone, head, fp32_heads=True)
        return head

    return build_fastdsac(
        args, 3, 2, device, actor_factory=actor_factory,
        critic_factory=lambda: Critic(3, 2, 16, args.v_min, args.v_max, device),
    )


def make_batch(device="cpu"):
    return TensorDict({
        "observations": torch.randn(16, 3, device=device),
        "actions": torch.randn(16, 2, device=device),
        "next": {
            "observations": torch.randn(16, 3, device=device),
            "rewards": torch.randn(16, device=device),
            "dones": torch.zeros(16, dtype=torch.long, device=device),
            "truncations": torch.zeros(16, dtype=torch.long, device=device),
        },
    }, [16])


@pytest.mark.parametrize("distribution", ["gaussian", "tanh_mean_gaussian", "tanh_gaussian"])
@pytest.mark.parametrize("target_tau", [None, 0.25])
def test_actor_target_ema(distribution, target_tau):
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    action_distribution=distribution, actor_learning_rate=0.002,
                    actor_kl_coef=0.5, actor_target_tau=target_tau, tau=0.1)
    torch.manual_seed(73)
    learner = build(args, drive=True)
    batch = make_batch()
    initial = [param.clone() for param in learner.actor_target.parameters()]
    for online, target in zip(learner.actor.parameters(), learner.actor_target.parameters()):
        assert target.data_ptr() != online.data_ptr()
        assert not target.requires_grad
        torch.testing.assert_close(target, online, rtol=0, atol=0)
    logs = learner.update(batch.clone(), 128, 0, log_actor=True, schedule=(True, True, True))
    assert logs["actor_target_kl"].item() == 0.0
    assert logs["actor_target_kl_loss"].item() == 0.0

    tau = args.tau if target_tau is None else target_tau
    for before, online, target in zip(initial, learner.actor.parameters(), learner.actor_target.parameters()):
        torch.testing.assert_close(target, (1 - tau) * before + tau * online)
        assert target.grad is None

    # A critic-only step must not advance the EMA policy.
    target_before = [param.clone() for param in learner.actor_target.parameters()]
    learner.update(batch.clone(), 129, 0, schedule=(False, False, True))
    for before, target in zip(target_before, learner.actor_target.parameters()):
        torch.testing.assert_close(target, before, rtol=0, atol=0)

    logs = learner.update(batch.clone(), 130, 0, log_actor=True, schedule=(True, True, False))
    assert logs["actor_target_kl"].item() > 0.0
    torch.testing.assert_close(logs["actor_target_kl_loss"], args.actor_kl_coef * logs["actor_target_kl"])
    for before, online, target in zip(target_before, learner.actor.parameters(), learner.actor_target.parameters()):
        torch.testing.assert_close(target, (1 - tau) * before + tau * online)
        assert target.grad is None

    # Exercise a KL-only backward pass on the actual policy distributions.
    learner.actor.zero_grad(set_to_none=True)
    _, _, online_dist = learner.actor(batch["observations"], return_distribution=True)
    target_mean, target_std = learner.actor_target.distribution_parameters(batch["observations"])
    kl = actor_target_kl(online_dist, target_mean, target_std)
    kl.backward()
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in learner.actor.parameters())
    assert all(param.grad is None for param in learner.actor_target.parameters())



def test_disabled_and_initial_kl_update_match():
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    action_distribution="tanh_mean_gaussian")
    def run(coef):
        torch.manual_seed(29)
        learner = build(replace(args, actor_kl_coef=coef))
        logs = learner.update(make_batch(), 128, 0, log_actor=True, schedule=(True, True, True))
        return learner, logs

    legacy, legacy_logs = run(0.0)
    enabled, logs = run(1.0)
    assert legacy.actor_target is None
    assert logs["actor_target_kl"].item() == 0.0
    for key in ("actor_loss", "alpha_loss", "entropy"):
        torch.testing.assert_close(logs[key], legacy_logs[key], rtol=0, atol=0)
    for online, previous in zip(enabled.actor.parameters(), legacy.actor.parameters()):
        torch.testing.assert_close(online, previous, rtol=0, atol=0)


@pytest.mark.parametrize("format", ["weights", "full"])
def test_checkpoint_target_policy(format, tmp_path):
    args = BaseArgs(cuda=False, amp=False, compile=False, obs_normalization=False,
                    actor_kl_coef=0.2, actor_target_tau=0.05)
    learner = build(args)
    learner.update(make_batch(), 128, 0, schedule=(True, True, True))
    replay = FastDSACReplay(1, 8, 3, 2, "cpu")
    config = {"env": {}, "vec": {}, "policy": {}, "train": {
        "data_dir": str(tmp_path), "rollout_dtype": "float32", "normalize_rewards": False},
        "fastdsac": {"checkpoint_format": format, "per": {"enabled": False}}}
    stats = {"losses": {}, "agent_steps": 16, "updates": 1}
    monitor = SimpleNamespace(last_stats={"score": 0.0}, best_score=-float("inf"))
    path = rl.save_fastdsac_checkpoint(config, learner, replay, 1, stats, monitor)
    model = torch.load(path, weights_only=True)
    restored = build(args)
    if format == "full":
        state = torch.load(tmp_path / "trainer_state.pt", weights_only=False)
        rl.restore_fastdsac_checkpoint(state, restored, replay, config)
    else:
        rl.load_fastdsac_weights(restored, model)
    for original, loaded in zip(learner.actor_target.parameters(), restored.actor_target.parameters()):
        torch.testing.assert_close(original, loaded, rtol=0, atol=0)

    del model["actor_target"]
    rl.load_fastdsac_weights(restored, model)
    for online, target in zip(restored.actor.parameters(), restored.actor_target.parameters()):
        torch.testing.assert_close(online, target, rtol=0, atol=0)
    disabled = build(replace(args, actor_kl_coef=0.0))
    rl.load_fastdsac_weights(disabled, model)
    assert disabled.actor_target is None


@pytest.mark.parametrize("key, value", [
    ("actor_kl_coef", -0.1), ("actor_kl_coef", float("inf")), ("actor_kl_coef", float("nan")),
    ("actor_target_tau", 0.0), ("actor_target_tau", -0.1), ("actor_target_tau", 1.01),
    ("actor_target_tau", float("inf")), ("actor_target_tau", float("nan")),
])
def test_invalid_settings(key, value):
    with pytest.raises(ValueError, match=key):
        BaseArgs(**{key: value})


@pytest.mark.parametrize("tau", ["null", "0.25"])
def test_config(tau):
    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.enabled=true", "fastdsac.actor_kl_coef=0.2", f"fastdsac.actor_target_tau={tau}",
    ])
    validate_opengigaflow_config(config, "test")
    args = replace(BaseArgs(), **rl.resolve_fastdsac_settings(config["fastdsac"], BaseArgs()))
    assert args.actor_kl_coef == 0.2
    assert args.actor_target_tau == (None if tau == "null" else 0.25)
    old = asdict(BaseArgs())
    del old["actor_kl_coef"]
    del old["actor_target_tau"]
    assert BaseArgs.from_checkpoint(old) == BaseArgs()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for bf16 and reduce-overhead")
def test_compiled_bf16_fp32_heads():
    args = BaseArgs(cuda=True, amp=True, amp_dtype="bf16", compile=True, compile_mode="reduce-overhead",
                    obs_normalization=False, action_distribution="tanh_mean_gaussian",
                    actor_kl_coef=0.5, actor_target_tau=0.1)
    learner = build(args, device="cuda", drive=True)
    batch = make_batch("cuda")
    for step in range(3):
        torch.compiler.cudagraph_mark_step_begin()
        logs = learner.update(batch.clone(), 128 + step, 0, schedule=(True, True, True))
        assert torch.isfinite(logs["actor_loss"])
    torch.compiler.cudagraph_mark_step_begin()
    logs = learner.update(batch.clone(), 131, 0, log_actor=True, schedule=(True, True, True))
    assert logs["actor_target_kl"].dtype == torch.float32
    assert torch.isfinite(logs["actor_target_kl"])
    assert logs["actor_target_kl"].item() > 0.0
    assert all(param.grad is None for param in learner.actor_target.parameters())
