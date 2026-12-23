import io
from dataclasses import asdict, replace

import pytest
import torch

from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, FastDSACReplay, GaussianQNetwork, build_fastdsac
from tensordict import TensorDict


def _make_batch():
    return TensorDict({
        "observations": torch.randn(16, 3),
        "actions": torch.randn(16, 2),
        "next": {
            "observations": torch.randn(16, 3),
            "rewards": torch.zeros(16),
            "dones": torch.zeros(16, dtype=torch.long),
            "truncations": torch.zeros(16, dtype=torch.long),
        },
    }, [16])


@pytest.mark.parametrize("n_steps", [1, 3])
def test_route_rewards(n_steps):
    replay = FastDSACReplay(1, 8, 3, 2, "cpu", n_steps=n_steps, gamma=0.5,
                            two_scale_critic_enabled=True)
    replay.rewards[0, :3] = torch.tensor([0.125, -1.0, 0.0625])
    replay.dones[0, 2] = 1
    if n_steps > 1:
        replay.step_ids[0, :3] = torch.arange(3)
    batch = replay._gather(torch.tensor([0]), torch.tensor([[0]]))["next"]
    assert torch.equal(batch["rewards_ev"] + batch["rewards_dn"], batch["rewards"])
    expected = -0.5 + 0.0625 * 0.25 if n_steps == 3 else 0.0
    torch.testing.assert_close(batch["rewards_ev"], torch.tensor([expected]))
    torch.testing.assert_close(batch["rewards_dn"], torch.tensor([0.125]))


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("layer_norm", [False, True])
def test_heads(compact, layer_norm):
    network = GaussianQNetwork(3, 2, 16, -10, 10, compact_head=compact,
                               head_layer_norm=layer_norm, two_scale_critic_enabled=True)
    observations, actions = torch.randn(8, 3), torch.randn(8, 2, requires_grad=True)
    event_mean, event_std, dense_mean, dense_std = network(observations, actions)
    total_mean, _ = network(observations, actions, mean_only=True)
    torch.testing.assert_close(total_mean, event_mean + dense_mean)
    (event_mean + event_std + dense_mean + dense_std).mean().backward()
    assert all(parameter.grad is not None for parameter in network.parameters())
    assert actions.grad is not None


def test_update_and_weights():
    args = BaseArgs(cuda=False, compile=False, two_scale_critic_enabled=True, critic_pal_enabled=True)

    def build():
        return build_fastdsac(
            args, 3, 2, "cpu",
            actor_factory=lambda: Actor(3, 2, 1, 8),
            critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max,
                                           two_scale_critic_enabled=True),
        )

    learner = build()
    batch = _make_batch()
    batch["next", "rewards_ev"] = torch.ones(16)
    batch["next", "rewards_dn"] = torch.full((16,), 0.001)
    batch["next", "rewards"] = batch["next", "rewards_ev"] + batch["next", "rewards_dn"]
    logs = learner.update(batch.clone(), 128, 0)
    for route in ("ev", "dn"):
        for prefix in ("qf_loss_", "td_norm_"):
            assert torch.isfinite(logs[prefix + route])
    state = io.BytesIO()
    torch.save(learner.qnet.state_dict(), state)
    state.seek(0)
    restored = build()
    restored.qnet.load_state_dict(torch.load(state, weights_only=True))
    for first, second in zip(learner.qnet.parameters(), restored.qnet.parameters()):
        torch.testing.assert_close(first, second)
    assert BaseArgs.from_checkpoint(asdict(args)) == args


def test_legacy_arguments():
    old = asdict(BaseArgs())
    for key in list(old):
        if key.startswith("two_scale_"):
            del old[key]
    assert BaseArgs.from_checkpoint(old) == BaseArgs()
    assert len(GaussianQNetwork(3, 2, 16, -10, 10)(torch.randn(4, 3), torch.randn(4, 2))) == 2


@pytest.mark.parametrize("backbone", ["shared", "independent"])
@pytest.mark.parametrize("checkpoint_format", ["weights", "full"])
def test_drive_checkpoint(backbone, checkpoint_format, tmp_path):
    from types import SimpleNamespace

    from opengigaflow import rl
    from opengigaflow.ocean.torch import FastDSACDriveCritic, FastDSACIndependentCritic

    args = BaseArgs(cuda=False, compile=False, critic_hidden_dim=8, actor_hidden_dim=8,
                    critic_backbone=backbone, two_scale_critic_enabled=True)

    def critic_factory():
        if backbone == "shared":
            return FastDSACDriveCritic(torch.nn.Identity(), Critic(
                3, 2, 8, args.v_min, args.v_max, two_scale_critic_enabled=True), True)
        branches = [FastDSACDriveCritic(torch.nn.Identity(), GaussianQNetwork(
            3, 2, 8, args.v_min, args.v_max, two_scale_critic_enabled=True), True) for _ in range(2)]
        return FastDSACIndependentCritic(*branches)

    def build(learner_args=args):
        return build_fastdsac(
            learner_args, 3, 2, "cpu", actor_factory=lambda: Actor(3, 2, 1, 8),
            critic_factory=critic_factory,
        )

    learner = build()
    observation, action = torch.randn(16, 3), torch.randn(16, 2)
    q_values = learner.qnet(observation, action)
    policy_values = learner.qnet.policy_values(observation, action)
    for (mean_ev, _, mean_dn, _), (mean_total, _) in zip(q_values, policy_values):
        torch.testing.assert_close(mean_ev + mean_dn, mean_total)
    replay = FastDSACReplay(1, 8, 3, 2, "cpu", two_scale_critic_enabled=True)
    batch = _make_batch()
    batch["next", "rewards_ev"] = torch.ones(16)
    batch["next", "rewards_dn"] = torch.full((16,), 0.001)
    batch["next", "rewards"] = batch["next", "rewards_ev"] + batch["next", "rewards_dn"]
    learner.update(batch.clone(), 128, 0)
    config = {"env": {}, "vec": {}, "policy": {}, "train": {
        "data_dir": str(tmp_path), "rollout_dtype": "float32", "normalize_rewards": False},
        "fastdsac": {"checkpoint_format": checkpoint_format, "per": {"enabled": False}}}
    monitor = SimpleNamespace(last_stats={"score": 0.0}, best_score=-float("inf"))
    stats = {"losses": {}, "agent_steps": 16, "updates": 1}
    path = rl.save_fastdsac_checkpoint(config, learner, replay, 1, stats, monitor)
    restored = build(replace(args, weights_warm_start=True) if checkpoint_format == "weights" else args)
    model = torch.load(path, weights_only=True)
    assert BaseArgs.from_checkpoint(model["fastdsac_args"], model=model) == args
    if checkpoint_format == "full":
        state = torch.load(tmp_path / "trainer_state.pt", weights_only=False)
        rl.restore_fastdsac_checkpoint(state, restored, replay, config)
        for key in learner.meanstd.keys():
            torch.testing.assert_close(restored.meanstd[key], learner.meanstd[key])
    else:
        rl.load_fastdsac_weights(restored, model)
    for first, second in zip(learner.qnet.parameters(), restored.qnet.parameters()):
        torch.testing.assert_close(first, second)
    restored.update(batch.clone(), 129, 0)


def test_dense_bias_amplifies_small_local_std_gradient():
    from opengigaflow.fast_dsac import two_scale_gaussian_terms

    gradients = []
    for bias in (0.1, 0.001):
        mean = torch.zeros(1, requires_grad=True)
        std = torch.tensor([0.01], requires_grad=True)
        td = torch.tensor([0.001])
        two_scale_gaussian_terms(mean, std, td, td, torch.tensor(0.1), bias).mean().backward()
        gradients.append(mean.grad.abs().item())
    assert gradients[1] > gradients[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for reduce-overhead")
@pytest.mark.parametrize("backbone", ["shared", "independent"])
def test_compiled_two_scale_update(backbone):
    from opengigaflow.ocean.torch import FastDSACDriveCritic, FastDSACIndependentCritic

    args = BaseArgs(cuda=True, compile=True, compile_mode="reduce-overhead",
                    obs_normalization=False, two_scale_critic_enabled=True, critic_backbone=backbone)

    def critic_factory():
        if backbone == "shared":
            return FastDSACDriveCritic(torch.nn.Identity(), Critic(
                3, 2, 8, args.v_min, args.v_max, "cuda", two_scale_critic_enabled=True), True)
        branches = [FastDSACDriveCritic(torch.nn.Identity(), GaussianQNetwork(
            3, 2, 8, args.v_min, args.v_max, "cuda", two_scale_critic_enabled=True), True) for _ in range(2)]
        return FastDSACIndependentCritic(*branches)

    learner = build_fastdsac(
        args, 3, 2, "cuda",
        actor_factory=lambda: Actor(3, 2, 1, 8, device="cuda"),
        critic_factory=critic_factory,
    )
    batch = _make_batch().to("cuda")
    batch["next", "rewards_ev"] = torch.ones(16, device="cuda")
    batch["next", "rewards_dn"] = torch.full((16,), 0.001, device="cuda")
    batch["next", "rewards"] = batch["next", "rewards_ev"] + batch["next", "rewards_dn"]
    for step in (128, 130, 132, 134, 136, 138):
        torch.compiler.cudagraph_mark_step_begin()
        record = step in (132, 138)
        logs = learner.update(batch.clone(), step, 0, collect_metrics=record)
        if not record:
            assert logs is None
            continue
        assert torch.isfinite(logs["qf_loss_ev"])
        assert torch.isfinite(logs["qf_loss_dn"])


def test_raw_threshold_and_replay_storage():
    def transform(reward):
        return reward * 10.0

    legacy = FastDSACReplay(1, 8, 3, 2, "cpu", reward_transform=transform)
    replay = FastDSACReplay(1, 8, 3, 2, "cpu", reward_transform=transform,
                            two_scale_critic_enabled=True)
    assert legacy.checkpoint_state().keys() == replay.checkpoint_state().keys()
    for key, tensor in replay.checkpoint_state().items():
        assert tensor.numel() == legacy.checkpoint_state()[key].numel()
    replay.rewards[0, :4] = torch.tensor([0.05, -0.25, 0.01, -1.0])
    replay.dones[0, 2] = 1
    batch = replay._gather(torch.tensor([0]), torch.arange(4).unsqueeze(0))["next"]
    torch.testing.assert_close(batch["rewards_ev"], torch.tensor([0.0, -2.5, 0.1, -10.0]))
    assert torch.equal(batch["rewards_ev"] + batch["rewards_dn"], batch["rewards"])


def test_two_scale_config():
    from opengigaflow import rl
    from opengigaflow.config_schema import validate_opengigaflow_config

    config = rl.load_config(rl.ENV_NAME, [
        "fastdsac.two_scale_critic_enabled=true",
        "fastdsac.two_scale_event_threshold=0.4",
        "fastdsac.two_scale_dense_bias=0.002",
        "fastdsac.two_scale_dense_loss_weight=1.5",
    ])
    validate_opengigaflow_config(config, "test")
    args = replace(BaseArgs(), **rl.resolve_fastdsac_settings(config["fastdsac"], BaseArgs()))
    assert args.two_scale_critic_enabled
    assert args.two_scale_event_threshold == 0.4
    assert args.two_scale_dense_bias == 0.002
    assert args.two_scale_dense_loss_weight == 1.5
    for key in ("two_scale_event_threshold", "two_scale_dense_bias", "two_scale_dense_loss_weight"):
        with pytest.raises(ValueError):
            replace(args, **{key: float("nan")})


@pytest.mark.parametrize("replay_kind", ["cached", "per"])
def test_two_scale_priority_feedback(replay_kind):
    from opengigaflow.fast_dsac import (
        CachedTDFastDSACReplay, PrioritizedFastDSACReplay, PRESCREEN_UNVISITED_SCORE,
    )

    args = BaseArgs(cuda=False, compile=False, two_scale_critic_enabled=True,
                    critic_pal_enabled=True, replay_prescreen_enabled=replay_kind == "cached")
    replay_options = {"two_scale_critic_enabled": True}
    if replay_kind == "cached":
        replay = CachedTDFastDSACReplay(1, 8, 3, 2, "cpu", prescreen_args=args, **replay_options)
    else:
        replay = PrioritizedFastDSACReplay(1, 8, 3, 2, "cpu",
                                          per={"alpha": 0.6, "epsilon": 1e-6}, **replay_options)
    for position in range(8):
        transition = _make_batch()[position:position + 1]
        transition["next", "rewards"] = torch.tensor([-1.0 if position % 2 else 0.001])
        replay.extend([0], transition)

    learner = build_fastdsac(
        args, 3, 2, "cpu",
        actor_factory=lambda: Actor(3, 2, 1, 8),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, two_scale_critic_enabled=True),
    )
    if replay_kind == "cached":
        batch, coordinates, actor_obs, _ = replay.sample_prescreened(8, need_actor_batch=True)
        logs = learner.update(
            batch, 128, 0, actor_observations=actor_obs,
            td_feedback=lambda scores: replay.update_cached_z(*coordinates, scores),
        )
        assert torch.all(replay.cached_z[coordinates] < PRESCREEN_UNVISITED_SCORE)
    else:
        batch = replay.sample(8, beta=0.4)
        logs = learner.update(batch, 128, 0, priority_feedback=replay.update_priorities)
        assert torch.any(replay.priority_mass != 1.0)
    assert torch.isfinite(logs["td_norm_ev"])
    assert torch.isfinite(logs["td_norm_dn"])


@pytest.mark.parametrize("pal", [False, True])
def test_silent_update_preserves_training(pal):
    args = BaseArgs(cuda=False, compile=False, obs_normalization=False,
                    two_scale_critic_enabled=True, critic_pal_enabled=pal)
    batch = _make_batch()
    batch["next", "rewards_ev"] = torch.randn(16)
    batch["next", "rewards_dn"] = torch.randn(16) * 0.01

    def run(record):
        torch.manual_seed(42)
        learner = build_fastdsac(
            args, 3, 2, "cpu", actor_factory=lambda: Actor(3, 2, 1, 8),
            critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, two_scale_critic_enabled=True),
        )
        feedback = []
        for step in range(4):
            logs = learner.update(batch.clone(), step, 0, collect_metrics=record or step == 3,
                                  td_feedback=feedback.append if step == 2 else None,
                                  schedule=(True, True, True))
        return (learner.actor.state_dict(), learner.qnet.state_dict(), learner.qnet_target.state_dict(),
                learner.log_alpha, learner.meanstd.to_dict(), learner.q_optimizer.state_dict(),
                learner.actor_optimizer.state_dict(), learner.alpha_optimizer.state_dict(),
                feedback, logs.to_dict(), torch.get_rng_state())

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
