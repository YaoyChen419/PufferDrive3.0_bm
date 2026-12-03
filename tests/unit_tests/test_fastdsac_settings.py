from dataclasses import replace

import pytest
import torch

from opengigaflow import APIUsageError, rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, build_fastdsac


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
        "fastdsac.actor_lr_end=0.0001", "fastdsac.alpha_weight_decay=0", "fastdsac.critic_beta1=0.8",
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
    assert (args.batch_size, args.num_updates, args.learning_starts) == (32768, 2, 126)
    assert (args.tau, args.gamma, args.num_steps) == (0.1, 0.999, 1)
    assert args.utd is None and args.auto_alpha
    assert (args.initial_alpha, args.actor_learning_rate, args.critic_learning_rate, args.alpha_lr) == (
        0.0001, 0.0003, 0.0003, 0.0003
    )


@pytest.mark.parametrize(("setting", "value"), [
    ("target_tau", "0"), ("sigma_ema_decay", "1.01"), ("alpha_beta2", "1"),
    ("critic_weight_decay", "-0.1"), ("actor_max_grad_norm", "-1"),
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
    legacy_settings["target_entropy"] = 0.0
    assert BaseArgs.from_checkpoint(legacy_settings).target_entropy is None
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
