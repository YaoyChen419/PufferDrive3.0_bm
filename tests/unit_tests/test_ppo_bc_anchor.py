import contextlib
from types import SimpleNamespace

import pytest
import torch

from opengigaflow import APIUsageError, rl
from opengigaflow.config_schema import validate_opengigaflow_config
from opengigaflow.bc_anchor import action_table, anchor_kl, discrete_labels, kl_coefficient, observation_layout, reset_conditioning
from opengigaflow.ocean.torch import Drive
from opengigaflow.pytorch import sample_logits
from scripts.train_bc_anchor import episode_split


def test_schema():
    flags = ['policy.action_type=discrete', 'train.bc_anchor.enabled=true', 'train.bc_anchor.checkpoint_path=anchor.pt']
    config = rl.load_config(rl.ENV_NAME, flags)
    validate_opengigaflow_config(config, 'test')
    for invalid in ['policy.action_type=continuous', 'train.bc_anchor.checkpoint_path=null',
                    'train.bc_anchor.kl_coef=-1', 'train.bc_anchor.kl_direction=invalid',
                    'train.bc_anchor.kl_coef_end=0.01']:
        with pytest.raises(APIUsageError):
            validate_opengigaflow_config(rl.load_config(rl.ENV_NAME, flags + [invalid]), 'test')


def test_discrete_labels():
    table = action_table()
    config = rl.load_config(rl.ENV_NAME, ['policy.action_type=discrete'])
    env = SimpleNamespace(**observation_layout(config['env']), single_observation_space=SimpleNamespace(shape=(824,)))
    policy = Drive(env, **config['policy'])
    torch.testing.assert_close(table, policy.action_table_physical)
    normalized = table.clone()
    normalized[:, 0] /= torch.where(table[:, 0] < 0, 15., 4.)
    normalized[:, 1] /= 4.
    torch.testing.assert_close(discrete_labels(normalized), torch.arange(12))


def test_episode_split():
    episodes = torch.arange(12).repeat_interleave(5)
    train, val = episode_split(episodes, .2, 42)
    assert not torch.isin(episodes[train], episodes[val]).any()
    assert torch.equal(val, episode_split(episodes, .2, 42)[1])
    assert (train | val).all()


def test_conditioning_reset():
    obs = torch.randn(3, 40)
    original = obs.clone()
    result = reset_conditioning(obs, dict(start=11, end=29, values=[.5] * 18))
    torch.testing.assert_close(result[:, 11:29], torch.full((3, 18), .5))
    torch.testing.assert_close(result[:, :11], obs[:, :11])
    torch.testing.assert_close(result[:, 29:], obs[:, 29:])
    torch.testing.assert_close(obs, original)


@pytest.mark.parametrize('direction', ['forward', 'reverse'])
def test_kl_gradient(direction):
    policy = torch.nn.Linear(4, 12)
    anchor = torch.nn.Linear(4, 12).requires_grad_(False)
    obs = torch.randn(8, 4)
    logits, target = policy(obs), anchor(obs)
    loss, entropy = anchor_kl(logits, target, direction)
    p, q = logits.log_softmax(-1), target.log_softmax(-1)
    first, second = (q, p) if direction == 'forward' else (p, q)
    expected = (first.exp() * (first - second)).sum(-1).mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert policy.weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in anchor.parameters())
    assert entropy > 0


def test_annealing():
    config = dict(kl_coef=.1, kl_coef_end=.02, kl_coef_anneal_steps=100)
    assert kl_coefficient(config, 0) == .1
    assert kl_coefficient(config, 50) == pytest.approx(.06)
    assert kl_coefficient(config, 200) == pytest.approx(.02)
    assert kl_coefficient(dict(config, kl_coef_end=None), 100) == .1


def test_disabled_ppo_loss():
    trainer = rl.PPOTrainer.__new__(rl.PPOTrainer)
    trainer.config = dict(clip_coef=.2, vf_clip_coef=None, vf_coef=.5, ent_coef=.01, ent_coef_anneal=False)
    trainer.bc_anchor = None
    trainer.amp_context = contextlib.nullcontext()
    logits = torch.randn(8, 12)
    values = torch.randn(8)
    trainer.policy = lambda obs: (logits, values)
    actions = torch.arange(8)
    old_lp = torch.randn(8)
    old_values, returns, adv = (torch.randn(8) for _ in range(3))
    loss, metrics = trainer._ppo_loss(torch.randn(8, 4), actions, old_lp, old_values, returns, adv)
    _, new_lp, entropy, _ = sample_logits(logits, action=actions)
    ratio = (new_lp - old_lp).exp()
    normalized = (adv - adv.mean()) / (adv.std() + 1e-8)
    expected = torch.maximum(-normalized * ratio, -normalized * ratio.clamp(.8, 1.2)).mean()
    expected = expected + .5 * (.5 * (values - returns) ** 2).mean() - .01 * entropy.mean()
    torch.testing.assert_close(loss, expected, rtol=0, atol=0)
    assert not any(key.startswith('bc_') for key in metrics)
