from dataclasses import replace

import pytest
import torch

from opengigaflow import APIUsageError, rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.fast_dsac import (
    Actor, BaseArgs, Critic, GaussDistribution, SquashedGaussDistribution, build_fastdsac,
)


@pytest.mark.parametrize(("new_transitions", "utd", "updates"), [
    (32768, 2.0, 2),
    (131072, 0.5, 2),
    (131072, 1.0, 4),
    (131072, 2.0, 8),
    (131072, 4.0, 16),
])
def test_critic_budget(new_transitions, utd, updates):
    assert replace(BaseArgs(), utd=utd).critic_budget(new_transitions, 0.0) == (updates, 0.0)


def test_fractional_credit():
    args = replace(BaseArgs(), utd=0.1)
    credit = 0.0
    total = 0
    for _ in range(100):
        updates, credit = args.critic_budget(32768, credit)
        total += updates
    assert (total, credit) == (10, 0.0)
    assert BaseArgs().critic_budget(0, 0.0) == (2, 0.0)


def test_hydra_settings_and_update_intervals():
    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.enabled=true", "fastdsac.utd=2", "fastdsac.batch_size=4096",
        "fastdsac.actor_lr=0.0002", "fastdsac.critic_lr=0.0004", "fastdsac.alpha_lr=0.0006",
        "fastdsac.actor_lr_end=0.0001", "fastdsac.weight_decay=0.025", "fastdsac.alpha_weight_decay=0",
        "fastdsac.critic_beta1=0.8",
        "fastdsac.actor_update_interval=2", "fastdsac.alpha_update_interval=3", "fastdsac.target_update_interval=4",
        "fastdsac.n_step=3", "fastdsac.qf_min=-5", "fastdsac.qf_max=10", "fastdsac.per_alpha=0.6",
        "fastdsac.log_std_min_by_action=[-4,-3]", "fastdsac.log_std_max_by_action=[0.1,0.2]",
        "fastdsac.log_std_init_by_action=[-1,-2]", "fastdsac.target_entropy=-1.5",
    ])
    validate_opengigaflow_config(config, "test")
    base = BaseArgs(compile=False, cuda=False, obs_normalization=False)
    args = replace(base, **rl.resolve_fastdsac_settings(config["fastdsac"], base))
    learner = build_fastdsac(
        args, 3, 2, "cpu",
        actor_factory=lambda: Actor(
            3, 2, 1, 8, std_min=args.std_min, std_max=args.std_max, log_std_init=args.log_std_init
        ),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, "cpu"),
    )
    assert args.critic_budget(16384, 0.0) == (8, 0.0)
    assert (args.num_steps, args.v_min, args.v_max) == (3, -5, 10)
    assert config["fastdsac"]["per"]["alpha"] == 0.6
    assert learner.target_entropy == -1.5
    torch.testing.assert_close(learner.actor.std_min, torch.tensor([-4., -3.]))
    torch.testing.assert_close(learner.actor.fc_log[-1].bias, torch.tensor([-1., -2.]))
    for optimizer, rate in ((learner.actor_optimizer, 0.0002), (learner.q_optimizer, 0.0004),
                            (learner.alpha_optimizer, 0.0006)):
        assert optimizer.param_groups[0]["lr"].item() == pytest.approx(rate)
    assert learner.q_optimizer.param_groups[0]["betas"] == (0.8, 0.999)
    assert learner.actor_optimizer.param_groups[0]["weight_decay"] == 0.025
    assert learner.q_optimizer.param_groups[0]["weight_decay"] == 0.025
    assert learner.alpha_optimizer.param_groups[0]["weight_decay"] == 0
    assert learner.actor_scheduler.eta_min.item() == pytest.approx(0.0001)
    schedules = [learner.update_schedule(128, i % 5, i) for i in range(1, 13)]
    assert tuple(map(sum, zip(*schedules))) == (6, 4, 3)


def test_conflicting_utd_and_fixed_update_budget():
    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.enabled=true", "fastdsac.utd=2", "fastdsac.num_updates=2",
    ])
    with pytest.raises(APIUsageError, match="cannot be combined with fastdsac.num_updates"):
        validate_opengigaflow_config(config, "test")


def test_legacy_and_explicit_defaults():
    config = rl.load_config(rl.ENV_NAME, ["fastdsac.enabled=true"])
    validate_opengigaflow_config(config, "test")
    base = BaseArgs()
    args = replace(base, **rl.resolve_fastdsac_settings(config["fastdsac"], base))
    assert (args.batch_size, args.num_updates, args.learning_starts) == (16384, 2, 16)
    assert (args.tau, args.gamma, args.num_steps) == (0.008, 0.999, 3)
    assert args.utd == 2.0 and args.auto_alpha
    assert (args.initial_alpha, args.actor_learning_rate, args.critic_learning_rate, args.alpha_lr) == (
        0.001, 0.0003, 0.0004, 0.0002
    )
    assert (args.action_distribution, args.critic_clip_actions, args.critic_obs_embed_dim) == (
        "tanh_mean_gaussian", True, 512
    )
    assert (args.critic_td_filter_enabled, args.critic_td_filter_drop_fraction, args.critic_td_filter_leak_fraction) == (
        False, 0.5, 0.05
    )


@pytest.mark.parametrize(("setting", "value"), [
    ("target_tau", "0"), ("sigma_ema_decay", "1.01"), ("alpha_beta2", "1"),
    ("weight_decay", "-0.1"), ("critic_weight_decay", "-0.1"), ("actor_max_grad_norm", "-1"),
    ("qf_max", "-300"), ("log_std_min_by_action", "[-5]"),
])
def test_invalid_fastdsac_values(setting, value):
    config = rl.load_config(rl.ENV_NAME, ["fastdsac.enabled=true", f"fastdsac.{setting}={value}"])
    with pytest.raises(APIUsageError, match="fastdsac"):
        validate_opengigaflow_config(config, "test")


def test_fixed_temperature_and_old_checkpoint_defaults():
    from dataclasses import asdict

    from tensordict import TensorDict

    legacy_settings = asdict(BaseArgs())
    legacy_settings.pop("initial_alpha")
    legacy_settings.pop("action_distribution")
    legacy_settings["target_entropy"] = 0.0
    restored = BaseArgs.from_checkpoint(legacy_settings)
    assert restored.target_entropy is None
    assert restored.action_distribution == "gaussian"
    args = BaseArgs(
        compile=False, cuda=False, obs_normalization=False, auto_alpha=False,
        initial_alpha=0.01, actor_update_interval=1, alpha_update_interval=1,
    )
    learner = build_fastdsac(
        args, 3, 2, "cpu", actor_factory=lambda: Actor(3, 2, 1, 8),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, "cpu"),
    )
    batch = TensorDict({
        "observations": torch.ones(4, 3),
        "actions": torch.zeros(4, 2),
        "next": {
            "observations": torch.ones(4, 3), "rewards": torch.ones(4),
            "dones": torch.zeros(4), "truncations": torch.zeros(4),
        },
    }, batch_size=[4])
    before = learner.log_alpha.detach().clone()
    logs = learner.update(batch, 128, 0, critic_step=1)
    assert "actor_loss" in logs and "alpha_loss" not in logs
    assert len(learner.alpha_optimizer.state) == 0
    torch.testing.assert_close(learner.log_alpha, before)

@pytest.mark.parametrize("sampler", ["sample", "rsample"])
def test_tanh_gaussian_distribution_uses_action_space(sampler):
    mean = torch.tensor([[2.0, -2.0]], dtype=torch.float64)
    std = torch.full_like(mean, 0.15)
    gaussian = GaussDistribution(mean, std, mean.device)
    squashed = SquashedGaussDistribution(mean, std, mean.device)
    reference = torch.distributions.TransformedDistribution(
        gaussian.gauss_distribution, torch.distributions.TanhTransform()
    )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        latent, latent_log_prob = getattr(gaussian, sampler)()
        torch.manual_seed(7)
        action, log_prob = getattr(squashed, sampler)()
        torch.manual_seed(7)
        expected_entropy = -reference.log_prob(reference.rsample())
        torch.manual_seed(7)
        entropy = squashed.entropy()

    assert (latent.abs() > 1).all()
    torch.testing.assert_close(action, latent.tanh())
    torch.testing.assert_close(log_prob, reference.log_prob(action))
    torch.testing.assert_close(squashed.log_prob(action), log_prob)
    torch.testing.assert_close(squashed.mode(), mean.tanh())
    torch.testing.assert_close(gaussian.log_prob(latent), latent_log_prob)
    # The entropy estimator integrates the base Gaussian term analytically.
    torch.testing.assert_close(entropy, expected_entropy + gaussian.entropy() + latent_log_prob)
    assert torch.isneginf(squashed.log_prob(torch.tensor([[1.0, 0.0], [2.0, 0.0]]))).all()
    torch.testing.assert_close(squashed.kl_divergence(squashed), torch.zeros(1, dtype=mean.dtype))
    for left, right in ((gaussian, squashed), (squashed, gaussian)):
        with pytest.raises(NotImplementedError):
            left.kl_divergence(right)


@pytest.mark.parametrize("mode", ["tanh_gaussian", "gaussian"])
def test_fastdsac_deterministic_action_and_log_prob_follow_configured_mode(mode):
    config = rl.load_config(rl.ENV_NAME, [f"fastdsac.action_distribution={mode}"])
    args = replace(BaseArgs(), **rl.resolve_fastdsac_settings(config["fastdsac"], BaseArgs()))
    actor = Actor(3, 2, 1, 8, log_std_init=-2.0, action_distribution=args.action_distribution)
    with torch.no_grad():
        actor.fc_mu[-1].weight.zero_()
        actor.fc_mu[-1].bias.copy_(torch.tensor([12.0, -12.0]))
        obs = torch.zeros(1, 3)
        mean, std = actor.distribution_parameters(obs)
        action, log_prob = actor(obs, is_deterministic=True)
        deterministic_action, _ = actor.get_actions(obs, is_deterministic=True)
    torch.testing.assert_close(action, deterministic_action)
    expected = GaussDistribution(mean, std, mean.device).log_prob(mean)
    if mode == "tanh_gaussian":
        expected -= torch.distributions.TanhTransform().log_abs_det_jacobian(mean, action).sum(-1)
        torch.testing.assert_close(action, mean.tanh())
    else:
        torch.testing.assert_close(action, torch.tensor([[1.0, -1.0]]))
    torch.testing.assert_close(log_prob, expected)
    assert torch.isfinite(log_prob).all()


@pytest.mark.parametrize(("mode", "prefixes"), [
    ("shared", ("head.qnet1", "head.qnet2")),
    ("independent", ("qnet1.head", "qnet2.head")),
])
def test_fastdsac_critic_backbone_cli_and_checkpoint(mode, prefixes):
    config = rl.load_config(rl.ENV_NAME, [f"fastdsac.critic_backbone={mode}"])
    defaults = BaseArgs()
    assert rl.resolve_fastdsac_settings(config["fastdsac"], defaults)["critic_backbone"] == mode
    legacy = {"total_rounds": 4, "actor_hidden_dim": 32}
    weights = {"critic": {f"{prefix}.net.0.weight": torch.empty(64, 8) for prefix in prefixes}}
    restored = BaseArgs.from_checkpoint(legacy, model=weights)
    assert (restored.critic_backbone, restored.critic_hidden_dim) == (mode, 64)

    conflicting = "independent" if mode == "shared" else "shared"
    with pytest.raises(ValueError, match="critic_backbone does not match"):
        BaseArgs.from_checkpoint({**legacy, "critic_backbone": conflicting}, model=weights)
