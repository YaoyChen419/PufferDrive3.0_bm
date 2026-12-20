import math

import pytest
import torch

from opengigaflow import rl
from opengigaflow.fast_dsac import Actor, BaseArgs, Critic, build_fastdsac


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA unavailable"
    )),
])
@pytest.mark.parametrize(("keep_steps", "saved_rounds"), [
    ("1", 25), ("1", 50), ("1", 100), ("1", 125), ("1", 0), (None, 50),
])
def test_weights_warm_start_scheduler(monkeypatch, device, keep_steps, saved_rounds):
    if keep_steps is None:
        monkeypatch.delenv("FASTDSAC_WARM_START_KEEP_STEPS", raising=False)
    else:
        monkeypatch.setenv("FASTDSAC_WARM_START_KEEP_STEPS", keep_steps)

    args = BaseArgs(
        compile=False, cuda=False, obs_normalization=False, total_rounds=110,
        learning_starts=10, weights_warm_start=True, actor_learning_rate=3e-4, critic_learning_rate=4e-4,
        alpha_lr=2e-4, actor_learning_rate_end=3e-5,
        critic_learning_rate_end=4e-5, alpha_learning_rate_end=2e-5,
    )

    def build():
        return build_fastdsac(
            args, 3, 2, device,
            actor_factory=lambda: Actor(3, 2, 1, 8).to(device),
            critic_factory=lambda: Critic(3, 2, 8, args.v_min, args.v_max, device).to(device),
        )

    continuous = build()
    learner = build()
    schedulers = [getattr(learner, name) for name in rl.FASTDSAC_SCHEDULERS]
    references = [getattr(continuous, name) for name in rl.FASTDSAC_SCHEDULERS]
    lr_tensors = [[group["lr"] for group in scheduler.optimizer.param_groups]
                  for scheduler in schedulers]

    num_agents = 8
    weights = {
        "actor": continuous.actor.state_dict(),
        "critic": continuous.qnet.state_dict(),
        "target_critic": continuous.qnet_target.state_dict(),
        "log_alpha": continuous.log_alpha.detach(),
        "stats": {"agent_steps": saved_rounds * num_agents},
    }
    steps = rl.load_fastdsac_weights(
        learner, weights, warm_start_num_agents=num_agents
    )
    assert steps == (saved_rounds * num_agents if keep_steps else 0)
    epoch = min(steps // num_agents, 100)

    def step(learner):
        for name in rl.FASTDSAC_SCHEDULERS:
            getattr(learner, name).optimizer.step()
        learner.step_schedulers()

    for _ in range(epoch):
        step(continuous)

    for offset in range(6):
        expected_epoch = min(epoch + offset, 100)
        for scheduler, reference, tensors in zip(schedulers, references, lr_tensors):
            assert scheduler.last_epoch == expected_epoch
            for group, base_lr, reference_group, tensor, last_lr in zip(
                scheduler.optimizer.param_groups, scheduler.base_lrs,
                reference.optimizer.param_groups, tensors, scheduler.get_last_lr(),
            ):
                lr = group["lr"]
                assert lr is tensor
                assert isinstance(lr, torch.Tensor) and lr.ndim == 0
                assert lr.device.type == device
                expected = scheduler.eta_min + (base_lr - scheduler.eta_min) * (
                    (1 + math.cos(math.pi * expected_epoch / scheduler.T_max)) / 2
                )
                torch.testing.assert_close(lr, expected, rtol=2e-6, atol=0)
                torch.testing.assert_close(lr, reference_group["lr"], rtol=2e-6, atol=0)
                torch.testing.assert_close(lr, last_lr, rtol=0, atol=0)
        previous = [tensor.clone() for tensors in lr_tensors for tensor in tensors]
        step(learner)
        if expected_epoch < 100:
            step(continuous)
        for lr, before in zip((tensor for tensors in lr_tensors for tensor in tensors), previous):
            if expected_epoch < 100:
                assert lr < before
            else:
                assert lr == before
