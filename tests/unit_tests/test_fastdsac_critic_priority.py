from dataclasses import asdict, replace

import pytest
import torch
from tensordict import TensorDict

from opengigaflow import APIUsageError, rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.fast_dsac import (
    Actor,
    BaseArgs,
    Critic,
    build_fastdsac,
    compute_critic_priority_weights,
)


def _make_batch(batch_size: int = 16, n_obs: int = 3, n_act: int = 2, device: str = "cpu", seed: int = 0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    obs = torch.randn(batch_size, n_obs, generator=gen).to(device)
    next_obs = torch.randn(batch_size, n_obs, generator=gen).to(device)
    actions = torch.randn(batch_size, n_act, generator=gen).clamp(-1.0, 1.0).to(device)
    rewards = torch.zeros(batch_size, device=device)
    dones = torch.zeros(batch_size, dtype=torch.long, device=device)
    truncations = torch.zeros(batch_size, dtype=torch.long, device=device)
    return TensorDict(
        {
            "observations": obs,
            "actions": actions,
            "next": {
                "observations": next_obs,
                "rewards": rewards,
                "dones": dones,
                "truncations": truncations,
            },
        },
        batch_size=[batch_size],
    )


def _make_learner(args: BaseArgs, device: str = "cpu", seed: int = 123):
    torch.manual_seed(seed)
    return build_fastdsac(
        args,
        3,
        2,
        device,
        actor_factory=lambda: Actor(3, 2, 1, 8, device=device),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, device),
    )


def test_config_hydra_validation_and_checkpoint_roundtrip():
    default_cfg = rl.load_config(rl.ENV_NAME, ["fastdsac.enabled=true"])
    validate_opengigaflow_config(default_cfg, "test")
    base = BaseArgs()
    resolved_default = replace(base, **rl.resolve_fastdsac_settings(default_cfg["fastdsac"], base))
    assert resolved_default.critic_pal_enabled is True
    assert resolved_default.critic_pal_alpha == 0.25
    assert resolved_default.critic_pal_min_td == 1.0
    assert resolved_default.critic_pal_max_weight == 3.0
    assert resolved_default.critic_td_filter_enabled is False
    assert resolved_default.critic_td_filter_drop_fraction == 0.5
    assert resolved_default.critic_td_filter_leak_fraction == 0.05
    assert resolved_default.critic_td_filter_keep_events is True
    assert resolved_default.critic_td_filter_event_reward_threshold == 0.05

    override_cfg = rl.load_config(
        rl.ENV_NAME,
        [
            "fastdsac.enabled=true",
            "fastdsac.critic_pal_enabled=true",
            "fastdsac.critic_pal_alpha=0.7",
            "fastdsac.critic_pal_min_td=0.5",
            "fastdsac.critic_pal_max_weight=4.0",
            "fastdsac.critic_td_filter_enabled=true",
            "fastdsac.critic_td_filter_drop_fraction=0.6",
            "fastdsac.critic_td_filter_keep_events=false",
            "fastdsac.critic_td_filter_event_reward_threshold=0.1",
        ],
    )
    validate_opengigaflow_config(override_cfg, "test")
    resolved = replace(base, **rl.resolve_fastdsac_settings(override_cfg["fastdsac"], base))
    assert resolved.critic_pal_enabled is True
    assert resolved.critic_pal_alpha == pytest.approx(0.7)
    assert resolved.critic_pal_min_td == pytest.approx(0.5)
    assert resolved.critic_pal_max_weight == pytest.approx(4.0)
    assert resolved.critic_td_filter_enabled is True
    assert resolved.critic_td_filter_drop_fraction == pytest.approx(0.6)
    assert resolved.critic_td_filter_keep_events is False
    assert resolved.critic_td_filter_event_reward_threshold == pytest.approx(0.1)

    restored = BaseArgs.from_checkpoint(asdict(resolved))
    assert restored == resolved

    # Legacy checkpoints without the new keys must restore with defaults (both disabled).
    legacy = asdict(base)
    for key in (
        "critic_pal_enabled",
        "critic_pal_alpha",
        "critic_pal_min_td",
        "critic_pal_max_weight",
        "critic_td_filter_enabled",
        "critic_td_filter_drop_fraction",
        "critic_td_filter_keep_events",
        "critic_td_filter_event_reward_threshold",
    ):
        legacy.pop(key)
    restored_legacy = BaseArgs.from_checkpoint(legacy)
    assert restored_legacy.critic_pal_enabled is False
    assert restored_legacy.critic_td_filter_enabled is False


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("critic_pal_alpha", "-0.1"),
        ("critic_pal_min_td", "0.0"),
        ("critic_pal_max_weight", "0.0"),
        ("critic_td_filter_drop_fraction", "-0.1"),
        ("critic_td_filter_drop_fraction", "0.96"),
        ("critic_td_filter_event_reward_threshold", "-0.01"),
    ],
)
def test_invalid_critic_priority_config_rejected(setting, value):
    cfg = rl.load_config(rl.ENV_NAME, ["fastdsac.enabled=true", f"fastdsac.{setting}={value}"])
    with pytest.raises(APIUsageError, match="fastdsac"):
        validate_opengigaflow_config(cfg, "test")


def test_weights_both_disabled_exact_noop():
    args = BaseArgs(critic_pal_enabled=False, critic_td_filter_enabled=False, bias=0.1)
    td1 = torch.tensor([0.0, 1.0, 2.0, 4.0])
    td2 = torch.tensor([0.0, 1.0, 2.0, 4.0])
    s1 = torch.full((4,), 0.9)
    s2 = torch.full((4,), 0.9)
    bootstrap = torch.ones(4)
    raw_rewards = torch.zeros(4)

    norm_w, metrics = compute_critic_priority_weights(td1, td2, s1, s2, bootstrap, raw_rewards, args)
    assert norm_w is None
    assert metrics == {}


def test_weights_pal_only_clamping_normalization_and_monotonicity():
    args = BaseArgs(
        critic_pal_enabled=True,
        critic_pal_alpha=0.5,
        critic_pal_min_td=1.0,
        critic_pal_max_weight=3.0,
        critic_td_filter_enabled=False,
        bias=0.1,
    )
    # mean_std + bias = 1.0 -> z equals td
    z_vals = torch.tensor([0.0, 0.5, 1.0, 4.0, 9.0, 100.0])
    s = torch.full_like(z_vals, 0.9)
    bootstrap = torch.ones_like(z_vals)
    raw_rewards = torch.zeros_like(z_vals)

    norm_w, metrics = compute_critic_priority_weights(z_vals, z_vals, s, s, bootstrap, raw_rewards, args)
    assert norm_w is not None
    expected_pal = torch.tensor([1.0, 1.0, 1.0, 2.0, 3.0, 3.0])
    expected_norm = expected_pal / expected_pal.mean()
    torch.testing.assert_close(norm_w, expected_norm)
    assert norm_w.mean().item() == pytest.approx(1.0)
    # Lower clamp prevents collapse; upper clamp caps extreme outlier.
    assert norm_w[0].item() == pytest.approx(norm_w[2].item())
    assert norm_w[3].item() > norm_w[2].item()
    assert norm_w[4].item() > norm_w[3].item()
    assert norm_w[5].item() == pytest.approx(norm_w[4].item())
    assert metrics["critic_filter_kept_fraction"].item() == pytest.approx(1.0)
    torch.testing.assert_close(metrics["critic_pal_weight_max"], expected_norm.max())


def test_weights_td_filter_only_and_event_preservation():
    z_vals = torch.tensor([0.1, 0.2, 0.3, 0.4, 1.0, 2.0, 3.0, 4.0])
    s = torch.full_like(z_vals, 0.9)
    bootstrap = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # idx 0 is terminal
    raw_rewards = torch.tensor([0.0, -0.2, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0])  # idx 1 is high-|r| event
    qf_terms = torch.linspace(1.0, 8.0, 8)

    # keep_events=False: strictly drops bottom 50% (indices 0..3)
    args_no_events = BaseArgs(
        critic_pal_enabled=False,
        critic_td_filter_enabled=True,
        critic_td_filter_drop_fraction=0.5,
        critic_td_filter_keep_events=False,
        bias=0.1,
    )
    norm_w, metrics = compute_critic_priority_weights(
        z_vals, z_vals, s, s, bootstrap, raw_rewards, args_no_events
    )
    assert torch.all(norm_w[:4] == 0.0)
    assert torch.all(norm_w[4:] == 2.0)
    assert norm_w.mean().item() == pytest.approx(1.0)
    assert metrics["critic_filter_kept_fraction"].item() == pytest.approx(0.5)
    # Boundary consistency: (qf_terms * norm_w).mean() == qf_terms[keep_mask].mean()
    torch.testing.assert_close((qf_terms * norm_w).mean(), qf_terms[4:].mean())

    # keep_events=True: preserves idx 0 (bootstrap < 0.5) and idx 1 (|r| > 0.05); drops idx 2, 3
    args_events = replace(args_no_events, critic_td_filter_keep_events=True, critic_td_filter_event_reward_threshold=0.05)
    norm_w_ev, metrics_ev = compute_critic_priority_weights(
        z_vals, z_vals, s, s, bootstrap, raw_rewards, args_events
    )
    expected_mask = torch.tensor([True, True, False, False, True, True, True, True])
    assert torch.all(norm_w_ev[~expected_mask] == 0.0)
    assert torch.all(norm_w_ev[expected_mask] > 0.0)
    assert norm_w_ev.mean().item() == pytest.approx(1.0)
    assert metrics_ev["critic_filter_kept_fraction"].item() == pytest.approx(6 / 8)
    torch.testing.assert_close((qf_terms * norm_w_ev).mean(), qf_terms[expected_mask].mean())


def test_weights_pal_and_filter_combined_and_per_compat():
    z_vals = torch.tensor([0.1, 0.2, 0.3, 0.4, 1.0, 4.0, 9.0, 100.0])
    s = torch.full_like(z_vals, 0.9)
    bootstrap = torch.ones_like(z_vals)
    raw_rewards = torch.zeros_like(z_vals)
    args = BaseArgs(
        critic_pal_enabled=True,
        critic_pal_alpha=0.5,
        critic_pal_min_td=1.0,
        critic_pal_max_weight=5.0,
        critic_td_filter_enabled=True,
        critic_td_filter_drop_fraction=0.5,
        critic_td_filter_keep_events=False,
        bias=0.1,
    )
    norm_w, metrics = compute_critic_priority_weights(z_vals, z_vals, s, s, bootstrap, raw_rewards, args)
    assert torch.all(norm_w[:4] == 0.0)
    kept_pal = torch.tensor([1.0, 2.0, 3.0, 5.0])
    expected = torch.cat([torch.zeros(4), kept_pal])
    expected = expected / expected.mean()
    torch.testing.assert_close(norm_w, expected)
    assert norm_w.mean().item() == pytest.approx(1.0)
    assert metrics["critic_filter_kept_fraction"].item() == pytest.approx(0.5)
    torch.testing.assert_close(metrics["critic_pal_weight_max"], expected.max())

    # With PER weights, they multiply cleanly before normalization.
    per_w = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 0.5])
    norm_w_per, _ = compute_critic_priority_weights(
        z_vals, z_vals, s, s, bootstrap, raw_rewards, args, per_weights=per_w
    )
    expected_per = torch.cat([torch.zeros(4), kept_pal * per_w[4:]])
    expected_per = expected_per / expected_per.mean()
    torch.testing.assert_close(norm_w_per, expected_per)
    assert norm_w_per.mean().item() == pytest.approx(1.0)


def test_update_pol_unaffected_by_critic_priority_and_raw_rewards_preserved():
    # Set critic_learning_rate=0 so qnet parameters stay identical across runs,
    # isolating whether update_pol sees the exact same full uniform batch.
    common = dict(
        compile=False,
        cuda=False,
        obs_normalization=False,
        critic_learning_rate=0.0,
        actor_learning_rate=1e-3,
        actor_update_interval=1,
        alpha_update_interval=1,
        reward_scale=0.001,  # tiny scale must NOT shrink raw_rewards below event threshold
    )
    learner_base = _make_learner(BaseArgs(**common, critic_pal_enabled=False, critic_td_filter_enabled=False))
    learner_both = _make_learner(
        BaseArgs(
            **common,
            critic_pal_enabled=True,
            critic_td_filter_enabled=True,
            critic_td_filter_drop_fraction=0.5,
            critic_td_filter_keep_events=True,
            critic_td_filter_event_reward_threshold=0.05,
        )
    )

    batch_base = _make_batch(16, seed=7)
    batch_base["next"]["rewards"][:] = 0.2  # > 0.05 raw, but 0.0002 after reward_scale
    batch_both = batch_base.clone()

    torch.manual_seed(99)
    logs_base = learner_base.update(batch_base, 128, 0, critic_step=1)
    torch.manual_seed(99)
    logs_both = learner_both.update(batch_both, 128, 0, critic_step=1)

    # All 16 samples had raw_rewards=0.2 > 0.05 despite reward_scale=0.001, so all 16 are kept!
    assert logs_both["critic_filter_kept_fraction"].item() == pytest.approx(1.0)
    # update_pol must be bit-for-bit identical (runs on full uniform batch).
    torch.testing.assert_close(logs_both["actor_loss"], logs_base["actor_loss"])
    torch.testing.assert_close(logs_both["alpha_loss"], logs_base["alpha_loss"])
    torch.testing.assert_close(logs_both["entropy"], logs_base["entropy"])
    for p_base, p_both in zip(learner_base.actor.parameters(), learner_both.actor.parameters()):
        torch.testing.assert_close(p_both, p_base)


@pytest.mark.parametrize(
    ("pal", "td_filter"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_update_main_torch_compile_all_combinations(pal, td_filter):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = BaseArgs(
        compile=True,
        compile_mode="default",
        cuda=device == "cuda",
        amp=device == "cuda",
        obs_normalization=False,
        critic_pal_enabled=pal,
        critic_td_filter_enabled=td_filter,
        actor_update_interval=1,
        alpha_update_interval=1,
    )
    learner = _make_learner(args, device=device, seed=17)
    for step in range(2):
        batch = _make_batch(32, device=device, seed=10 + step)
        logs = learner.update(batch, 128 + step, 0, critic_step=step + 1)
        for key in (
            "qf_loss",
        ):
            assert key in logs
            assert torch.isfinite(logs[key]).all()
