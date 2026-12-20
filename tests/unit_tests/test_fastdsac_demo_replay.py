from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

from opengigaflow.fast_dsac import (
    DemoReplayBuffer, PrioritizedFastDSACReplay,
    current_demo_ratio, sample_mixed_replay, update_mixed_priorities, demo_bc_loss,
)
from opengigaflow.rl import load_config
from opengigaflow.config_schema import validate_opengigaflow_config


SAMPLE = Path("data/waymo_demo_sample/demos_dt03.pt")


def load_demo(path=SAMPLE, **kwargs):
    return DemoReplayBuffer(path, n_obs=824, n_act=2, dt=0.3, gamma=0.9,
                            n_steps=3, device="cpu",
                            action_distribution="tanh_mean_gaussian", **kwargs)


@pytest.mark.parametrize("override", [
    "demo_ratio=0", "demo_ratio=1", "demo_ratio_end=0.2",
    "demo_ratio_anneal_steps=5", "bc_weight=-1", "bc_loss_type=bad",
    "enabled=true", "max_transitions=0", "storage_device=bad",
])
def test_schema_invalid(override):
    with pytest.raises(Exception):
        config = load_config("opengigaflow", ["fastdsac.demo_replay." + override])
        validate_opengigaflow_config(config, "test")


def test_schema_valid():
    config = load_config("opengigaflow", [
        "fastdsac.demo_replay.enabled=true", f"fastdsac.demo_replay.path={SAMPLE}",
        "fastdsac.demo_replay.demo_ratio_end=0", "fastdsac.demo_replay.demo_ratio_anneal_steps=10",
    ])["fastdsac"]["demo_replay"]
    assert current_demo_ratio(config, 0) == 0.5
    assert current_demo_ratio(config, 5) == 0.25
    assert current_demo_ratio(config, 20) == 0


def test_sample_and_shards(tmp_path):
    demo = load_demo()
    assert len(demo.data) == 58
    source = torch.load(SAMPLE, weights_only=True)
    for start in range(len(demo.data)):
        end = start
        reward = source["next"]["rewards"][start].item()
        for offset in range(1, 3):
            candidate = start + offset
            if candidate >= len(demo.data) or source["next"]["dones"][end] or source["next"]["truncations"][end]:
                break
            if source["episode_id"][candidate] != source["episode_id"][start] or source["step_ids"][candidate] != source["step_ids"][start] + offset:
                break
            end = candidate
            reward += 0.9 ** offset * source["next"]["rewards"][end].item()
        assert demo.data["next", "effective_n_steps"][start] == end - start + 1
        assert demo.data["next", "rewards"][start].item() == pytest.approx(reward, abs=1e-6)
        torch.testing.assert_close(demo.data["next", "observations"][start], source["next"]["observations"][end])
    torch.save(source, tmp_path / "a.pt")
    torch.save(source, tmp_path / "b.pt")
    assert len(load_demo(tmp_path).data) == 116
    assert len(load_demo(tmp_path, max_transitions=60).data) == 60
    assert load_demo(tmp_path, max_transitions=60).data["next", "effective_n_steps"][-1] == 1


def test_per_isolation_and_disabled_sampling():
    source = torch.load(SAMPLE, weights_only=True)
    replay = PrioritizedFastDSACReplay(1, 8, 824, 2, "cpu", n_steps=1, gamma=0.9,
                                      per={"alpha": 0.4, "beta0": 0.4, "epsilon": 1e-6})
    for index in range(4):
        transition = TensorDict({
            "observations": source["observations"][index:index+1],
            "actions": source["actions"][index:index+1],
            "next": {k: v[index:index+1] for k, v in source["next"].items()},
        }, batch_size=[1])
        replay.extend(torch.tensor([0]), transition)
    demo = DemoReplayBuffer(SAMPLE, n_obs=824, n_act=2, dt=.3, n_steps=1, gamma=.9,
                            device="cpu", action_distribution="tanh_mean_gaussian")
    torch.manual_seed(4)
    original = replay.sample(8, .4)
    torch.manual_seed(4)
    online = sample_mixed_replay(replay, demo, 8, 0, .4)
    for key in original.keys(True, True):
        torch.testing.assert_close(online[key], original[key])
    mixed = sample_mixed_replay(replay, demo, 8, .5, .4)
    mask = mixed["is_demo"]
    assert mask.sum() == 4
    assert torch.all(mixed["per_weights"][mask] == 1)
    before = replay.priority_mass.clone()
    errors = torch.where(mask, 10000., 2.)
    update_mixed_priorities(replay, mixed, errors)
    untouched = torch.ones(before.numel(), dtype=torch.bool)
    untouched[mixed["per_indices"][~mask]] = False
    torch.testing.assert_close(replay.priority_mass.flatten()[untouched], before.flatten()[untouched])
    assert replay.priority_mass.max() < 3


@pytest.mark.parametrize("loss_type", ["mse", "nll"])
def test_bc_gradients(loss_type):
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def get_actions(self, observations, is_deterministic=False):
            return observations * self.weight, None

        def forward_eval(self, observations):
            return torch.distributions.Normal(observations * self.weight, 1), None

    actor = Actor()
    observations = torch.tensor([[1.], [2.], [100.]])
    actions = torch.ones_like(observations)
    demo = torch.tensor([True, True, False])
    gate = demo & (torch.tensor([2., -1., 2.]) > 0)
    loss = demo_bc_loss(actor, observations, actions, demo, gate, loss_type)
    (0.0 * loss).backward(retain_graph=True)
    assert actor.weight.grad == 0
    actor.weight.grad = None
    (0.5 * loss).backward()
    expected = -0.5 if loss_type == "mse" else -0.25
    assert actor.weight.grad.item() == pytest.approx(expected)
    actor.weight.grad = None
    demo_bc_loss(actor, observations, actions, demo, torch.zeros_like(gate), loss_type).backward()
    assert actor.weight.grad == 0

@pytest.mark.parametrize("override, match", [
    ({"dt": .1}, "dt mismatch"),
    ({"n_obs": 825}, "obs_dim mismatch"),
    ({"n_act": 3}, "action_dim mismatch"),
    ({"action_distribution": "categorical"}, "action_distribution"),
])
def test_environment_mismatch(override, match):
    settings = dict(n_obs=824, n_act=2, dt=.3, gamma=.9, n_steps=3,
                    device="cpu", action_distribution="tanh_mean_gaussian")
    with pytest.raises(ValueError, match=match):
        DemoReplayBuffer(SAMPLE, **(settings | override))


def test_explicit_truncation_boundary(tmp_path):
    shard = torch.load(SAMPLE, weights_only=True)
    shard["next"]["truncations"][0] = True
    file = tmp_path / "truncation.pt"
    torch.save(shard, file)
    demo = load_demo(file)
    assert demo.data["next", "effective_n_steps"][0] == 1
    assert demo.data["next", "truncations"][0] == 1
    torch.testing.assert_close(demo.data["next", "observations"][0], shard["next"]["observations"][0])
@pytest.mark.parametrize("storage_device", ["cpu", "auto"])
def test_cpu_storage(storage_device):
    demo = load_demo(storage_device=storage_device)
    assert demo.storage_device.type == "cpu"
    assert demo.sample(8)["observations"].device.type == "cpu"


def test_cuda_storage_requires_cuda_learner():
    with pytest.raises(ValueError, match="CUDA learner"):
        load_demo(storage_device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("storage_device", ["cpu", "cuda", "auto"])
def test_cuda_storage(storage_device):
    demo = DemoReplayBuffer(SAMPLE, n_obs=824, n_act=2, dt=.3, n_steps=3,
                            gamma=.9, device="cuda", action_distribution="tanh_mean_gaussian",
                            storage_device=storage_device)
    assert demo.storage_device.type == ("cpu" if storage_device == "cpu" else "cuda")
    assert demo.sample(8)["observations"].is_cuda


@pytest.mark.parametrize("loss_type", ["mse", "nll"])
def test_static_bc_compiles(loss_type):
    from opengigaflow.fast_dsac import GaussDistribution

    def loss(mean, actions, mask, gate):
        distribution = GaussDistribution(mean, torch.ones_like(mean), mean.device)
        return demo_bc_loss(None, None, actions, mask, gate, loss_type, distribution)

    compiled = torch.compile(loss, backend="eager", fullgraph=True)
    mean = torch.zeros(4, 2, requires_grad=True)
    actions = torch.full_like(mean, 0.5)
    for mask in (torch.tensor([True, False, True, False]), torch.zeros(4, dtype=torch.bool)):
        expected = loss(mean, actions, mask, mask)
        actual = compiled(mean, actions, mask, mask)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, mean)[0], torch.autograd.grad(expected, mean)[0])

@pytest.mark.parametrize("bc_weight,q_filter,log_actor,extra_q", [
    (0.0, True, False, 0),
    (0.0, True, True, 1),
    (0.1, False, False, 0),
    (0.1, True, False, 1),
])
def test_policy_demo_forward_counts(bc_weight, q_filter, log_actor, extra_q):
    from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, build_fastdsac

    args = BaseArgs(compile=False, cuda=False, amp=False, obs_normalization=False,
                    actor_update_interval=1, alpha_update_interval=1,
                    demo_bc_weight=bc_weight, demo_bc_q_filter=q_filter)
    learner = build_fastdsac(
        args, 3, 2, "cpu",
        actor_factory=lambda: Actor(3, 2, 1, 8, device="cpu"),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, "cpu"),
    )
    batch = TensorDict({
        "observations": torch.randn(8, 3),
        "actions": torch.zeros(8, 2),
        "next": {"observations": torch.randn(8, 3), "rewards": torch.zeros(8),
                 "dones": torch.zeros(8), "truncations": torch.zeros(8)},
    }, batch_size=[8])
    actor_calls = []
    critic_calls = []
    learner.actor.register_forward_pre_hook(lambda *args: actor_calls.append(1))
    learner.qnet.register_forward_pre_hook(lambda *args: critic_calls.append(1))
    learner.update(batch.clone(), 128, 0, critic_step=1, log_actor=log_actor)
    online_actor_calls = len(actor_calls)
    online_calls = len(critic_calls)
    actor_calls.clear()
    critic_calls.clear()
    batch["is_demo"] = torch.arange(8) < 4
    logs = learner.update(batch, 129, 0, critic_step=2, log_actor=log_actor)
    assert len(actor_calls) == online_actor_calls
    assert len(critic_calls) == online_calls + extra_q
    assert torch.isfinite(logs["actor_loss"])

@pytest.mark.parametrize("loss_type", ["mse", "nll"])
def test_compiled_bc_policy_dispatch(monkeypatch, loss_type):
    from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, build_fastdsac

    actual_compile = torch.compile
    policy_calls = []

    def compile_with_eager_backend(function, **kwargs):
        compiled = actual_compile(function, backend="eager")
        if function.__name__ != "update_pol":
            return compiled

        def policy(*args, **kwargs):
            policy_calls.append(kwargs["log_actor"])
            return compiled(*args, **kwargs)

        return policy

    monkeypatch.setattr(torch, "compile", compile_with_eager_backend)
    args = BaseArgs(compile=True, cuda=False, amp=False, obs_normalization=False,
                    actor_update_interval=1, alpha_update_interval=1,
                    demo_bc_weight=0.1, demo_bc_loss_type=loss_type)
    learner = build_fastdsac(
        args, 3, 2, "cpu",
        actor_factory=lambda: Actor(3, 2, 1, 8, device="cpu"),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, "cpu"),
    )
    batch = TensorDict({
        "observations": torch.randn(8, 3), "actions": torch.zeros(8, 2),
        "is_demo": torch.arange(8) < 4,
        "next": {"observations": torch.randn(8, 3), "rewards": torch.zeros(8),
                 "dones": torch.zeros(8), "truncations": torch.zeros(8)},
    }, batch_size=[8])
    logs = learner.update(batch, 128, 0, critic_step=1, log_actor=False)
    assert policy_calls == [False]
    assert torch.isfinite(logs["actor_loss"])

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_compiled_bc_update():
    from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, build_fastdsac

    device = "cuda"
    args = BaseArgs(compile=True, compile_mode="default", cuda=True, amp=False,
                    obs_normalization=False, actor_update_interval=1, alpha_update_interval=1,
                    demo_bc_weight=0.1, demo_bc_q_filter=True)
    learner = build_fastdsac(
        args, 3, 2, device,
        actor_factory=lambda: Actor(3, 2, 1, 8, device=device),
        critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, device),
    )
    batch = TensorDict({
        "observations": torch.randn(8, 3, device=device),
        "actions": torch.zeros(8, 2, device=device),
        "is_demo": torch.arange(8, device=device) < 4,
        "next": {"observations": torch.randn(8, 3, device=device),
                 "rewards": torch.zeros(8, device=device),
                 "dones": torch.zeros(8, device=device), "truncations": torch.zeros(8, device=device)},
    }, batch_size=[8])
    logs = learner.update(batch, 128, 0, critic_step=1, log_actor=False)
    assert torch.isfinite(logs["actor_loss"])
