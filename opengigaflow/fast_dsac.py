"""FastDSAC core from luge66/FastDSAC@7c916b430d474ee80df0dc391ddfd1c90c50bbe0."""

import math
from copy import deepcopy

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tensordict import TensorDict, from_module
from torch.amp import GradScaler, autocast
from torch.distributions import Independent, Normal, TanhTransform


LOG_ALPHA_MIN = -12.0
LOG_ALPHA_MAX = 2.0
TWO_SCALE_LOSS_SCALE_FLOOR = 1e-4

PRESCREEN_UNVISITED_SCORE = 1e6
PRESCREEN_EVENT_SCORE = 1e5
PRESCREEN_LEAK_SCORE = 2e5
PRESCREEN_VISITED_CUTOFF = PRESCREEN_UNVISITED_SCORE * 0.5


def validate_rollout_noise_settings(config):
    minimum = config.get("rollout_noise_scale_min")
    maximum = config.get("rollout_noise_scale_max", 1.0)
    schedule = config.get("rollout_noise_schedule", "geometric")
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("rollout_noise_scale_max must be finite and positive")
    if schedule not in ("linear", "geometric"):
        raise ValueError("rollout_noise_schedule must be linear or geometric")
    if minimum is not None:
        if not math.isfinite(minimum) or not 0 <= minimum <= maximum:
            raise ValueError("rollout_noise_scale_min must be finite and in [0, rollout_noise_scale_max]")
        if schedule == "geometric" and minimum == 0:
            raise ValueError("geometric rollout noise requires rollout_noise_scale_min > 0; use linear for zero")


def validate_actor_q_norm_settings(config):
    mode = config.get("actor_q_norm_mode")
    if mode not in (None, "none", "abs_mean", "std"):
        raise ValueError("actor_q_norm_mode must be null, none, abs_mean, or std")
    min_scale = config.get("actor_q_norm_min_scale", 1.0)
    if type(min_scale) not in (int, float) or not math.isfinite(min_scale) or min_scale <= 0:
        raise ValueError("actor_q_norm_min_scale must be finite and positive")


def validate_actor_kl_settings(config):
    coef = config.get("actor_kl_coef", 0.0)
    if type(coef) not in (int, float) or not math.isfinite(coef) or coef < 0:
        raise ValueError("actor_kl_coef must be finite and nonnegative")
    tau = config.get("actor_target_tau")
    if tau is not None and (type(tau) not in (int, float) or not math.isfinite(tau) or not 0 < tau <= 1):
        raise ValueError("actor_target_tau must be finite and in (0, 1]")


def actor_target_kl(distribution, target_mean, target_std):
    current = Normal(distribution.mean.float(), distribution.std.float(), validate_args=False)
    target = Normal(target_mean.detach().float(), target_std.detach().float(), validate_args=False)
    return torch.distributions.kl_divergence(current, target).sum(-1).mean()


def actor_q_scale(qf_value, mode, min_scale):
    detached_q = qf_value.detach().float()
    if mode == "abs_mean":
        return detached_q.abs().mean().clamp_min(min_scale)
    return detached_q.std(unbiased=False).clamp_min(min_scale)


def validate_prescreen_settings(config):
    for suffix, lower, upper, exclusive in (
        ("oversample_factor", 1.0, math.inf, False),
        ("leak_fraction", 0.0, 1.0, False),
        ("event_reward_threshold", 0.0, math.inf, False),
        ("ema_beta", 0.0, 1.0, True),
        ("threshold_scale", 0.0, math.inf, False),
        ("min_utd_scale", 0.0, 1.0, True),
    ):
        key = "replay_prescreen_" + suffix
        value = config[key]
        if not math.isfinite(value) or value > upper or value < lower or (exclusive and value == lower):
            raise ValueError(f"{key} has an invalid range or is not finite")
    enabled = config["replay_prescreen_enabled"]
    per = config.get("per", {})
    per_enabled = config.get("use_per")
    if per_enabled is None:
        per_enabled = per.get("enabled", False)
    if enabled and per_enabled:
        raise ValueError("PER and replay prescreen are mutually exclusive")
    if config["replay_prescreen_adaptive_utd"] and (not enabled or config["utd"] is None):
        raise ValueError("adaptive UTD requires replay prescreen and explicit utd")


class GaussDistribution:

    def __init__(self, mean, std, device, *, validate_args=None):
        self.mean = mean
        self.std = std
        self.gauss_distribution = Independent(
            base_distribution=Normal(self.mean, self.std, validate_args=validate_args), reinterpreted_batch_ndims=1
        )
        self.device = device

    def sample(self):
        action = self.gauss_distribution.sample()
        log_prob = self.gauss_distribution.log_prob(action)
        return (action, log_prob)

    def rsample(self, *, return_log_prob=True):
        action = self.gauss_distribution.rsample()
        log_prob = self.gauss_distribution.log_prob(action) if return_log_prob else None
        return action, log_prob

    def rsample_target(self, clip):
        clip = torch.tensor([clip], dtype=torch.float32).to(self.device)
        action = self.gauss_distribution.rsample()
        action_limited = self.mean + clip * torch.tanh(action - self.mean)
        log_prob = self.gauss_distribution.log_prob(action) + (
            2 * (action - self.mean)
            + 2 * F.softplus(-2 * (action - self.mean))
            - torch.log(torch.tensor(4.0, dtype=torch.float32))
            - torch.log(clip)
        ).sum(-1)
        return action_limited, log_prob

    def log_prob(self, action) -> torch.Tensor:
        log_prob = self.gauss_distribution.log_prob(action)
        return log_prob

    def entropy(self):
        return self.gauss_distribution.entropy()

    def mode(self):
        return self.mean.clamp(-1.0, 1.0)

    def kl_divergence(self, other: "GaussDistribution") -> torch.Tensor:
        if type(self) is not type(other):
            raise NotImplementedError("KL divergence between Gaussian and Tanh Gaussian is not supported")
        return torch.distributions.kl.kl_divergence(
            self.gauss_distribution, other.gauss_distribution
        )


class SquashedGaussDistribution(GaussDistribution):
    transform = TanhTransform()

    @classmethod
    def squash(cls, latent, log_prob):
        action = cls.transform(latent)
        if log_prob is not None:
            log_prob = log_prob - cls.transform.log_abs_det_jacobian(latent, action).sum(-1)
        return action, log_prob

    def sample(self):
        return self.squash(*super().sample())

    def rsample(self, *, return_log_prob=True):
        return self.squash(*super().rsample(return_log_prob=return_log_prob))

    def rsample_target(self, clip):
        return self.squash(*super().rsample_target(clip))

    def log_prob(self, action) -> torch.Tensor:
        in_support = action.abs() < 1.0
        safe_action = action.masked_fill(~in_support, 0.0)
        latent = self.transform.inv(safe_action)
        log_prob = self.gauss_distribution.log_prob(latent)
        log_prob = log_prob - self.transform.log_abs_det_jacobian(latent, safe_action).sum(-1)
        return log_prob.masked_fill(~in_support.all(dim=-1), -torch.inf)

    def entropy(self):
        latent = self.gauss_distribution.rsample()
        log_det = self.transform.log_abs_det_jacobian(latent, self.transform(latent))
        return self.gauss_distribution.entropy() + log_det.sum(-1)

    def mode(self):
        return self.transform(self.mean)


class GaussianQNetwork(nn.Module):

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int,
        v_min: float,
        v_max: float,
        device: torch.device = None,
        *,
        compact_head: bool = False,
        head_layer_norm: bool = False,
        two_scale_critic_enabled: bool = False,
    ):
        super().__init__()
        if compact_head:
            self.net = nn.Sequential(nn.Linear(n_obs + n_act, hidden_dim, device=device), nn.GELU())
            self.mu = nn.Sequential(nn.Linear(hidden_dim, 1, device=device))
            self.std = nn.Sequential(nn.Linear(hidden_dim, 1, device=device))
        else:
            self.net = nn.Sequential(
                nn.Linear(n_obs + n_act, hidden_dim, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2, device=device),
                nn.GELU(),
            )
            self.mu = nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1, device=device),
            )
            self.std = nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1, device=device),
            )
        if head_layer_norm:
            for name in ("net", "mu", "std"):
                original = list(getattr(self, name))
                layers = [component for index, layer in enumerate(original) for component in (
                    (layer, nn.LayerNorm(layer.out_features, device=device))
                    if isinstance(layer, nn.Linear) and index + 1 < len(original)
                    and isinstance(original[index + 1], nn.GELU) else (layer,)
                )]
                setattr(self, name, nn.Sequential(*layers))
        self.two_scale_critic_enabled = two_scale_critic_enabled
        if two_scale_critic_enabled:
            self.mu_dn = nn.Linear(self.mu[-1].in_features, 1, device=device)
            self.std_dn = nn.Linear(self.std[-1].in_features, 1, device=device)
        self.v_min = v_min
        self.v_max = v_max

    def forward(
        self, obs: torch.Tensor, actions: torch.Tensor, *, mean_only: bool = False,
    ):
        x = self.net(torch.cat([obs, actions], 1))
        if self.two_scale_critic_enabled:
            mean_features = x
            for layer in list(self.mu.children())[:-1]:
                mean_features = layer(mean_features)
            mean = self.mu[-1](mean_features).clamp(self.v_min, self.v_max).squeeze(-1)
            mean_dn = self.mu_dn(mean_features).clamp(self.v_min, self.v_max).squeeze(-1)
            if mean_only:
                return mean + mean_dn, None
            std_features = x
            for layer in list(self.std.children())[:-1]:
                std_features = layer(std_features)
            std = F.softplus(self.std[-1](std_features)).squeeze(-1)
            std_dn = F.softplus(self.std_dn(std_features)).squeeze(-1)
            return mean, std, mean_dn, std_dn
        mean = torch.clamp(self.mu(x), self.v_min, self.v_max).squeeze(-1)
        if mean_only:
            return mean, None
        std = torch.nn.functional.softplus(self.std(x))
        return mean, std.squeeze(-1)


class Critic(nn.Module):

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        hidden_dim: int,
        v_min: float,
        v_max: float,
        device: torch.device = None,
        *,
        compact_head: bool = False,
        head_layer_norm: bool = False,
        two_scale_critic_enabled: bool = False,
    ):
        super().__init__()
        self.qnet1 = GaussianQNetwork(
            n_obs=n_obs,
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
            compact_head=compact_head,
            head_layer_norm=head_layer_norm,
            two_scale_critic_enabled=two_scale_critic_enabled,
        )
        self.qnet2 = GaussianQNetwork(
            n_obs=n_obs,
            n_act=n_act,
            hidden_dim=hidden_dim,
            v_min=v_min,
            v_max=v_max,
            device=device,
            compact_head=compact_head,
            head_layer_norm=head_layer_norm,
            two_scale_critic_enabled=two_scale_critic_enabled,
        )
        self.device = device

    def forward(self, obs: torch.Tensor, actions: torch.Tensor, *, mean_only: bool = False):
        return self.qnet1(obs, actions, mean_only=mean_only), self.qnet2(obs, actions, mean_only=mean_only)


class Actor(nn.Module):

    def __init__(
        self,
        n_obs: int,
        n_act: int,
        num_envs: int,
        hidden_dim: int,
        std_min: float = -5,
        std_max: float = 0.5,
        log_std_init: float = -3.0,
        device: torch.device = None,
        *,
        compact_head: bool = False,
        action_distribution: str = "gaussian",
    ):
        super().__init__()
        self.n_act = n_act
        if action_distribution not in ("gaussian", "tanh_gaussian", "tanh_mean_gaussian"):
            raise ValueError(f"Unsupported FastDSAC action distribution {action_distribution!r}")
        self.squashed = action_distribution == "tanh_gaussian"
        self.tanh_mean = action_distribution == "tanh_mean_gaussian"
        self.distribution_cls = SquashedGaussDistribution if self.squashed else GaussDistribution
        if compact_head:
            self.net = nn.Sequential(nn.Linear(n_obs, hidden_dim, device=device), nn.GELU())
            self.fc_mu = nn.Sequential(nn.Linear(hidden_dim, n_act, device=device))
            self.fc_log = nn.Sequential(nn.Linear(hidden_dim, n_act, device=device))
        else:
            self.net = nn.Sequential(
                nn.Linear(n_obs, hidden_dim, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim // 2, device=device),
                nn.GELU(),
            )
            self.fc_mu = nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, n_act, device=device),
            )
            self.fc_log = nn.Sequential(
                nn.Linear(hidden_dim // 2, hidden_dim // 4, device=device),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, n_act, device=device),
            )
        nn.init.uniform_(self.fc_mu[-1].weight, -0.001, 0.001)
        nn.init.zeros_(self.fc_mu[-1].bias)
        nn.init.uniform_(self.fc_log[-1].weight, -0.001, 0.001)
        with torch.no_grad():
            self.fc_log[-1].bias.copy_(torch.as_tensor(log_std_init, device=device))
        self.register_buffer("std_min", torch.as_tensor(std_min, device=device))
        self.register_buffer("std_max", torch.as_tensor(std_max, device=device))
        self.register_buffer("mu_min", torch.as_tensor(-1, device=device))
        self.register_buffer("mu_max", torch.as_tensor(1, device=device))
        self.n_envs = num_envs
        self.device = device

    def distribution_parameters(self, obs, *, saturation=None):
        x = self.net(obs)
        mu = self.fc_mu(x)
        log_std = self.fc_log(x)
        if saturation is not None:
            mu_raw = mu.detach()
            log_std_raw = log_std.detach()
            saturation["mu_raw_abs_mean"] = mu_raw.float().abs().mean()
            if not self.squashed and not self.tanh_mean:
                saturation["mu_saturation_fraction"] = ((mu_raw < self.mu_min) | (mu_raw > self.mu_max)).float().mean()
                saturation["mu_clamp_grad_pass_fraction"] = 1.0 - saturation["mu_saturation_fraction"]
            saturation["log_std_saturation_fraction"] = (
                (log_std_raw < self.std_min) | (log_std_raw > self.std_max)
            ).float().mean()
        mu = torch.tanh(mu.float()) if self.tanh_mean else (
            mu.float() if self.squashed else torch.clamp(mu, self.mu_min, self.mu_max)
        )
        if saturation is not None:
            mean_action = mu.detach().float()
            if self.squashed:
                mean_action = mean_action.tanh()
            if self.squashed or self.tanh_mean:
                saturation["mu_tanh_near_bound_fraction"] = (mean_action.abs() > 0.99).float().mean()
            else:
                saturation["mu_clamped_abs_mean"] = mean_action.abs().mean()
            if mean_action.shape[-1] == 2:
                saturation["mu_long"], saturation["mu_lat"] = mean_action.mean(dim=0).unbind()
        if self.squashed:
            log_std = log_std.float()
        std = torch.clamp(log_std, self.std_min, self.std_max).exp()
        if saturation is not None and std.shape[-1] == 2:
            saturation["std_long_mean"], saturation["std_lat_mean"] = std.detach().float().mean(dim=0).unbind()
        return mu, std

    def forward(
        self, obs: torch.Tensor, is_deterministic=False, clip=None, *, saturation=None, return_distribution=False
    ) -> torch.Tensor:
        mu, std = self.distribution_parameters(obs, saturation=saturation)
        dist = self.distribution_cls(mu, std, self.device)
        if clip is not None:
            if is_deterministic:
                return (mu.tanh() if self.squashed else mu), None
            return dist.rsample_target(clip)
        if is_deterministic:
            latent_log_prob = dist.gauss_distribution.log_prob(mu)
            return dist.squash(mu, latent_log_prob) if self.squashed else (mu, latent_log_prob)
        sampled = dist.rsample()
        return (*sampled, dist) if return_distribution else sampled

    def get_actions(self, obs, is_deterministic=False, *, return_log_prob=True, noise_scale: torch.Tensor | None = None):
        mu, std = self.distribution_parameters(obs)
        if is_deterministic:
            return (mu.tanh() if self.squashed else mu), None
        if noise_scale is not None:
            std = std * noise_scale
            if not return_log_prob:
                return self.distribution_cls(mu, std, self.device, validate_args=False).rsample(return_log_prob=False)
            # A zero-scale row is a point mass with log probability zero.
            zero_scale = noise_scale == 0
            safe_std = torch.where(zero_scale, torch.ones_like(std), std)
            actions, log_prob = self.distribution_cls(mu, safe_std, self.device).rsample()
            actions = torch.where(zero_scale, mu.tanh() if self.squashed else mu, actions)
            return actions, torch.where(zero_scale.squeeze(-1), 0.0, log_prob)
        return self.distribution_cls(mu, std, self.device).rsample(return_log_prob=return_log_prob)


class FastDSACActor(Protocol):
    def distribution_parameters(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...

    def __call__(
        self, observations: torch.Tensor, *, clip: float | None = None,
        saturation: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def get_actions(
        self, observations: torch.Tensor, is_deterministic: bool = False, *, return_log_prob: bool = True,
        noise_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    def parameters(self): ...


class FastDSACCritic(Protocol):
    def __call__(
        self, observations: torch.Tensor, actions: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]: ...

    def parameters(self): ...

    def state_dict(self): ...

    def load_state_dict(self, state_dict): ...


@dataclass
class BaseArgs:
    # Experiment
    env_name: str = "h1hand-stand-v0"
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    device_rank: int = 0
    exp_name: str = "FastDSAC"
    project: str = "FastDSAC"
    use_wandb: bool = True
    checkpoint_path: str | None = None

    # Environment and training
    num_envs: int = 128
    num_eval_envs: int = 128
    total_rounds: int = 100000
    learning_starts: int = 126
    num_updates: int = 2
    policy_frequency: int = 2
    batch_size: int = 32768
    buffer_size: int = 1024 * 50
    num_steps: int = 1
    gamma: float = 0.99
    tau: float = 0.1

    # Optimizer
    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4
    critic_learning_rate_end: float = 3e-4
    actor_learning_rate_end: float = 3e-4
    alpha_learning_rate_end: float | None = None
    weight_decay: float = 0.1

    utd: float | None = None
    actor_update_interval: int | None = None
    alpha_update_interval: int | None = None
    target_update_interval: int = 1
    alpha_lr: float | None = None
    actor_beta1: float = 0.9
    actor_beta2: float = 0.999
    actor_eps: float = 1e-8
    actor_weight_decay: float | None = None
    critic_beta1: float = 0.9
    critic_beta2: float = 0.999
    critic_eps: float = 1e-8
    critic_weight_decay: float | None = None
    alpha_beta1: float = 0.9
    alpha_beta2: float = 0.999
    alpha_eps: float = 1e-8
    alpha_weight_decay: float | None = None
    actor_max_grad_norm: float | None = None
    critic_max_grad_norm: float | None = None
    alpha_max_grad_norm: float | None = None
    initial_alpha: float = 1e-4
    auto_alpha: bool = True
    action_distribution: str = "gaussian"
    rollout_noise_scale_min: float | None = None
    rollout_noise_scale_max: float = 1.0
    rollout_noise_schedule: str = "geometric"
    critic_clip_actions: bool = False
    two_scale_critic_enabled: bool = False
    two_scale_event_threshold: float = 0.25
    two_scale_dense_bias: float = 0.001
    two_scale_dense_loss_weight: float = 1.0
    reward_scale: float = 1.0
    sigma_ema_decay: float = 0.995

    def critic_budget(self, new_transitions, credit):
        if self.utd is None:
            return self.num_updates, credit
        credit += self.utd * new_transitions / self.batch_size
        updates = int(credit + 1e-12)
        return updates, max(0.0, credit - updates)

    # Actor
    actor_q_norm_mode: str | None = None
    actor_q_norm_min_scale: float = 1.0
    actor_kl_coef: float = 0.0
    actor_target_tau: float | None = None
    std_min: float | list[float] = 0.001
    std_max: float | list[float] = 0.4
    log_std_init: float | list[float] = 0.0

    # Mean-centered truncation radius used by FastDSAC (None or 0 disables target truncation)
    policy_noise: float | None = None

    use_nact: bool = True
    target_entropy: float | None = None
    target_entropy_end: float | None = None
    target_entropy_anneal_steps: int | None = None
    target_entropy_anneal_start_frac: float = 0.0

    # Critic
    v_min: float = -250.0
    v_max: float = 250.0
    critic_hidden_dim: int = 1024
    critic_backbone: str = "shared"
    critic_obs_embed_dim: int = 0
    critic_action_embed_dim: int = 0
    actor_hidden_dim: int = 512
    replay_compact_next_obs: bool = False
    critic_head_layer_norm: bool = False
    compact_heads: bool = False
    use_cdq: bool = True
    bias: float = 0.1
    critic_pal_enabled: bool = False
    critic_pal_alpha: float = 0.5
    critic_pal_min_td: float = 1.0
    critic_pal_max_weight: float = 5.0
    critic_td_filter_enabled: bool = False
    critic_td_filter_drop_fraction: float = 0.5
    critic_td_filter_leak_fraction: float = 0.0
    critic_td_filter_keep_events: bool = True
    critic_td_filter_event_reward_threshold: float = 0.05

    demo_bc_weight: float = 0.0
    demo_bc_q_filter: bool = True
    demo_bc_loss_type: str = "mse"
    replay_prescreen_enabled: bool = False
    replay_prescreen_oversample_factor: float = 2.0
    replay_prescreen_leak_fraction: float = 0.05
    replay_prescreen_keep_events: bool = True
    replay_prescreen_event_reward_threshold: float = 0.05
    replay_prescreen_adaptive_utd: bool = False
    replay_prescreen_ema_beta: float = 0.25
    replay_prescreen_threshold_scale: float = 0.05
    replay_prescreen_min_utd_scale: float = 0.25

    @property
    def warmup_rounds(self):
        # Keep the collection offset used by existing full checkpoints.
        return self.learning_starts if self.weights_warm_start else self.learning_starts + 1

    def current_target_entropy(self, initial, agent_steps):
        if self.target_entropy_end is None:
            return initial
        # A weight-started stage starts entropy annealing after replay warmup.
        warmup_steps = self.warmup_rounds * self.num_envs if self.weights_warm_start else 0
        agent_steps = max(0, agent_steps - warmup_steps)
        anneal_steps = self.target_entropy_anneal_steps or (self.total_rounds * self.num_envs - warmup_steps)
        progress = min(agent_steps / max(anneal_steps, 1), 1.0)
        start = self.target_entropy_anneal_start_frac
        if start == 1.0:
            return self.target_entropy_end if progress >= 1.0 else initial
        if progress <= start:
            return initial
        fraction = (progress - start) / max(1.0 - start, 1e-8)
        return initial + fraction * (self.target_entropy_end - initial)

    def __post_init__(self):
        validate_rollout_noise_settings(vars(self))
        validate_prescreen_settings(vars(self))
        validate_actor_q_norm_settings(vars(self))
        validate_actor_kl_settings(vars(self))
        if self.actor_kl_coef > 0 and self.actor_target_tau is None and not 0 < self.tau <= 1:
            raise ValueError("tau must be in (0, 1] when used as actor_target_tau")
        for name in ("two_scale_event_threshold", "two_scale_dense_bias", "two_scale_dense_loss_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0.0 <= self.critic_td_filter_leak_fraction <= 1.0:
            raise ValueError("critic_td_filter_leak_fraction must be in [0.0, 1.0]")
        if self.target_entropy_end is not None and not math.isfinite(self.target_entropy_end):
            raise ValueError("target_entropy_end must be finite")
        if self.target_entropy_anneal_steps is not None and (
            type(self.target_entropy_anneal_steps) is not int or self.target_entropy_anneal_steps <= 0
        ):
            raise ValueError("target_entropy_anneal_steps must be a positive integer")
        if not 0.0 <= self.target_entropy_anneal_start_frac <= 1.0:
            raise ValueError("target_entropy_anneal_start_frac must be in [0.0, 1.0]")
        self.critic_obs_embed_dim = 0 if self.critic_obs_embed_dim is None else int(self.critic_obs_embed_dim)
        self.critic_action_embed_dim = 0 if self.critic_action_embed_dim is None else int(self.critic_action_embed_dim)
        if self.policy_noise is not None:
            if self.policy_noise < 0:
                raise ValueError("policy_noise must be nonnegative")
            self.policy_noise = None if self.policy_noise == 0 else float(self.policy_noise)
        if self.critic_pal_alpha < 0:
            raise ValueError("critic_pal_alpha must be nonnegative")
        if self.critic_pal_min_td <= 0:
            raise ValueError("critic_pal_min_td must be positive")
        if self.critic_pal_max_weight <= 0:
            raise ValueError("critic_pal_max_weight must be positive")
        if not (0.0 <= self.critic_td_filter_drop_fraction <= 0.95):
            raise ValueError("critic_td_filter_drop_fraction must be in [0.0, 0.95]")
        if self.critic_td_filter_event_reward_threshold < 0:
            raise ValueError("critic_td_filter_event_reward_threshold must be nonnegative")

    # Normalization and optimization options
    obs_normalization: bool = True
    reward_normalization: bool = False
    use_grad_norm_clipping: bool = False
    max_grad_norm: float = 0.0
    disable_bootstrap: bool = False
    amp: bool = True
    amp_dtype: str = "bf16"
    compile: bool = True
    compile_mode: str = "reduce-overhead"

    # MuJoCo Playground options
    use_domain_randomization: bool = False
    use_push_randomization: bool = False
    use_tuned_reward: bool = False

    # Evaluation and saving
    measure_burnin: int = 3
    eval_interval: int = 1000
    render_interval: int = 5000
    save_interval: int = 20000
    weights_warm_start: bool = False
    snapshot_interval_steps: int | None = None

    @classmethod
    def from_checkpoint(cls, settings, *, model=None):
        settings = dict(settings)
        if "total_rounds" not in settings:
            settings["total_rounds"] = settings.pop("total_timesteps")
        if settings.get("target_entropy") == 0.0 and "initial_alpha" not in settings:
            settings["target_entropy"] = None
        if model is not None:
            _validate_checkpoint_model_settings(settings, model)
        return cls(**settings)


def _infer_actor_action_dim(actor_weights):
    mu_layers = [
        (int(key.split(".")[2]), tensor.shape[0])
        for key, tensor in actor_weights.items()
        if key.startswith("head.fc_mu.") and key.endswith(".weight") and tensor.ndim == 2
    ]
    return max(mu_layers)[1] if mu_layers else None


def _infer_critic_backbone_dim(critic_weights, actor_weights, branch_prefix):
    prefix = f"{branch_prefix}backbone.backbone."
    backbone_layers = [
        (int(key.removeprefix(prefix).split(".")[0]), tensor.shape[0])
        for key, tensor in critic_weights.items()
        if key.startswith(prefix) and key.endswith(".weight") and tensor.ndim == 2
    ]
    if backbone_layers:
        return max(backbone_layers)[1]
    has_critic_backbone = f"{branch_prefix}backbone.ego_encoder.0.weight" in critic_weights
    if has_critic_backbone and "head.net.0.weight" in actor_weights:
        return actor_weights["head.net.0.weight"].shape[1]
    return None


def _validate_checkpoint_compact_heads(settings, actor_weights, critic_weights, q_head_prefixes):
    deep_markers = ["head.net.2.weight", "head.fc_mu.2.weight", "head.fc_log.2.weight"]
    for prefix in q_head_prefixes:
        deep_markers.extend((f"{prefix}net.2.weight", f"{prefix}mu.2.weight", f"{prefix}std.2.weight"))
    has_deep = any(key in actor_weights or key in critic_weights for key in deep_markers)
    actor_compact = "head.fc_mu.0.weight" in actor_weights and "head.fc_mu.2.weight" not in actor_weights
    critic_compact = any(
        f"{prefix}mu.0.weight" in critic_weights and f"{prefix}mu.2.weight" not in critic_weights
        for prefix in q_head_prefixes
    )
    has_compact = actor_compact or critic_compact
    if has_deep and has_compact:
        raise ValueError("FastDSAC checkpoint compact_heads does not match its model weights")
    if not (has_deep or has_compact):
        return
    if "compact_heads" in settings and bool(settings["compact_heads"]) != has_compact:
        raise ValueError("FastDSAC checkpoint compact_heads does not match its model weights")
    settings["compact_heads"] = has_compact


def _validate_checkpoint_critic_encoder(settings, critic_weights, branch_prefixes, critic_keys, field, submodule):
    linear_keys = tuple(f"{prefix}{submodule}.0.weight" for prefix in branch_prefixes)
    norm_keys = tuple(f"{prefix}{submodule}.1.weight" for prefix in branch_prefixes)
    present_linear = [key for key in linear_keys if key in critic_weights]
    configured = 0 if settings.get(field) is None else int(settings[field])
    if not present_linear:
        has_critic_head = any(key in critic_weights for key in critic_keys)
        if has_critic_head and field in settings and configured != 0:
            raise ValueError(f"FastDSAC checkpoint {field} does not match its critic weights")
        settings[field] = 0 if not has_critic_head and field not in settings else configured if not has_critic_head else 0
        return None
    if len(present_linear) != len(linear_keys):
        raise ValueError(f"FastDSAC checkpoint {field} does not match its critic weights")
    out_dims = {critic_weights[key].shape[0] for key in linear_keys}
    in_dims = {critic_weights[key].shape[1] for key in linear_keys}
    if len(out_dims) != 1 or len(in_dims) != 1:
        raise ValueError(f"FastDSAC checkpoint {field} does not match its critic weights")
    embed_dim = out_dims.pop()
    for norm_key in norm_keys:
        if norm_key in critic_weights and tuple(critic_weights[norm_key].shape) != (embed_dim,):
            raise ValueError(f"FastDSAC checkpoint {field} does not match its critic weights")
    if field in settings and configured != embed_dim:
        raise ValueError(f"FastDSAC checkpoint {field} does not match its critic weights")
    settings[field] = embed_dim
    return in_dims.pop()


def _validate_checkpoint_model_settings(settings, model):
    shared_keys = ("head.qnet1.net.0.weight", "head.qnet2.net.0.weight")
    independent_keys = ("qnet1.head.net.0.weight", "qnet2.head.net.0.weight")
    actor_weights = model.get("actor", {})
    critic_weights = model.get("critic", {})
    shared = any(key in critic_weights for key in shared_keys)
    independent = any(key in critic_weights for key in independent_keys)
    if shared or independent:
        topology = "independent" if independent else "shared"
        if (shared and independent) or settings.get("critic_backbone", topology) != topology:
            raise ValueError("FastDSAC checkpoint critic_backbone does not match its critic weights")
        settings["critic_backbone"] = topology
    is_independent = settings.get("critic_backbone") == "independent"
    critic_keys = independent_keys if is_independent else shared_keys
    branch_prefixes = ("qnet1.", "qnet2.") if is_independent else ("",)
    q_head_prefixes = ("qnet1.head.", "qnet2.head.") if is_independent else ("head.qnet1.", "head.qnet2.")
    for field, section, keys in (
        ("actor_hidden_dim", "actor", ("head.net.0.weight",)),
        ("critic_hidden_dim", "critic", critic_keys),
    ):
        weights = model.get(section, {})
        widths = {weights[key].shape[0] for key in keys if key in weights}
        if len(widths) > 1 or (widths and field in settings and settings[field] not in widths):
            raise ValueError(f"FastDSAC checkpoint {field} does not match its {section} weights")
        if field not in settings:
            if not widths:
                raise ValueError(f"Cannot recover FastDSAC {field} from checkpoint weights")
            settings[field] = widths.pop()
    has_dense = [any(key.startswith(f"{prefix}mu_dn.") for key in critic_weights) for prefix in q_head_prefixes]
    if any(has_dense) != all(has_dense) or bool(settings.get("two_scale_critic_enabled", False)) != all(has_dense):
        raise ValueError("FastDSAC checkpoint two_scale_critic_enabled does not match weights")
    has_norm = any(f"{prefix}net.1.weight" in critic_weights for prefix in q_head_prefixes)
    if bool(settings.get("critic_head_layer_norm", False)) != has_norm:
        raise ValueError("FastDSAC checkpoint critic_head_layer_norm does not match weights")
    layout_weights = dict(critic_weights)
    if has_norm:
        for prefix in q_head_prefixes:
            for name in ("net", "mu", "std"):
                stem = f"{prefix}{name}."
                for key in list(layout_weights):
                    if key.startswith(stem):
                        del layout_weights[key]
                for key, value in critic_weights.items():
                    if key.startswith(stem):
                        index, suffix = key[len(stem):].split(".", 1)
                        if int(index) % 3 == 0:
                            layout_weights[f"{stem}{int(index) // 3 * 2}.{suffix}"] = value
    _validate_checkpoint_compact_heads(settings, actor_weights, layout_weights, q_head_prefixes)
    obs_encoder_in = _validate_checkpoint_critic_encoder(
        settings, critic_weights, branch_prefixes, critic_keys, "critic_obs_embed_dim", "obs_encoder"
    )
    act_encoder_in = _validate_checkpoint_critic_encoder(
        settings, critic_weights, branch_prefixes, critic_keys, "critic_action_embed_dim", "action_encoder"
    )
    head_in_dims = {critic_weights[key].shape[1] for key in critic_keys if key in critic_weights}
    if len(head_in_dims) > 1:
        raise ValueError("FastDSAC checkpoint critic head input width does not match its critic weights")
    if not head_in_dims:
        return
    head_in_dim = head_in_dims.pop()
    backbone_dim = _infer_critic_backbone_dim(critic_weights, actor_weights, branch_prefixes[0])
    action_dim = _infer_actor_action_dim(actor_weights)
    if obs_encoder_in is not None and backbone_dim is not None and obs_encoder_in != backbone_dim:
        raise ValueError("FastDSAC checkpoint critic_obs_embed_dim input width does not match its backbone")
    if act_encoder_in is not None and action_dim is not None and act_encoder_in != action_dim:
        raise ValueError("FastDSAC checkpoint critic_action_embed_dim input width does not match its action space")
    obs_dim = settings["critic_obs_embed_dim"] or backbone_dim
    act_dim = settings["critic_action_embed_dim"] or action_dim
    if obs_dim is not None and act_dim is not None and head_in_dim != obs_dim + act_dim:
        raise ValueError("FastDSAC checkpoint critic head input width does not match its critic weights")
    if (settings["critic_obs_embed_dim"] and head_in_dim <= settings["critic_obs_embed_dim"]) or (
        settings["critic_action_embed_dim"] and head_in_dim <= settings["critic_action_embed_dim"]
    ):
        raise ValueError("FastDSAC checkpoint critic head input width does not match its critic weights")


class SimpleReplayBuffer(nn.Module):
    def __init__(
        self,
        n_env: int,
        buffer_size: int,
        n_obs: int,
        n_act: int,
        n_critic_obs: int,
        asymmetric_obs: bool = False,
        playground_mode: bool = False,
        n_steps: int = 1,
        gamma: float = 0.99,
        device=None,
        *,
        observation_dtype: torch.dtype = torch.float32,
        compact_next_obs: bool = False,
    ):
        """
        A simple replay buffer that stores transitions in a circular buffer.
        Supports n-step returns and asymmetric observations.

        When playground_mode=True, critic_observations are treated as a concatenation of
        regular observations and privileged observations, and only the privileged part is stored
        to save memory.

        TODO (Younggyo): Refactor to split this into SimpleReplayBuffer and NStepReplayBuffer
        """
        super().__init__()

        self.n_env = n_env
        self.buffer_size = buffer_size
        self.n_obs = n_obs
        self.n_act = n_act
        self.n_critic_obs = n_critic_obs
        self.asymmetric_obs = asymmetric_obs
        self.playground_mode = playground_mode and asymmetric_obs
        self.gamma = gamma
        self.n_steps = n_steps
        self.device = device

        self.observations = torch.zeros(
            (n_env, buffer_size, n_obs), device=device, dtype=observation_dtype
        )
        self.actions = torch.zeros(
            (n_env, buffer_size, n_act), device=device, dtype=torch.float
        )
        self.rewards = torch.zeros(
            (n_env, buffer_size), device=device, dtype=torch.float
        )
        self.dones = torch.zeros((n_env, buffer_size), device=device, dtype=torch.bool if compact_next_obs else torch.long)
        self.truncations = torch.zeros(
            (n_env, buffer_size), device=device, dtype=torch.bool if compact_next_obs else torch.long
        )
        if not compact_next_obs:
            self.next_observations = torch.zeros(
                (n_env, buffer_size, n_obs), device=device, dtype=observation_dtype
            )
        if asymmetric_obs:
            if self.playground_mode:
                # Only store the privileged part of observations (n_critic_obs - n_obs)
                self.privileged_obs_size = n_critic_obs - n_obs
                self.privileged_observations = torch.zeros(
                    (n_env, buffer_size, self.privileged_obs_size),
                    device=device,
                    dtype=torch.float,
                )
                self.next_privileged_observations = torch.zeros(
                    (n_env, buffer_size, self.privileged_obs_size),
                    device=device,
                    dtype=torch.float,
                )
            else:
                # Store full critic observations
                self.critic_observations = torch.zeros(
                    (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
                )
                self.next_critic_observations = torch.zeros(
                    (n_env, buffer_size, n_critic_obs), device=device, dtype=torch.float
                )
        self.ptr = 0

    @torch.no_grad()
    def extend(
        self,
        tensor_dict: TensorDict,
    ):
        observations = tensor_dict["observations"]
        actions = tensor_dict["actions"]
        rewards = tensor_dict["next"]["rewards"]
        dones = tensor_dict["next"]["dones"]
        truncations = tensor_dict["next"]["truncations"]
        next_observations = tensor_dict["next"]["observations"]

        ptr = self.ptr % self.buffer_size
        self.observations[:, ptr] = observations
        self.actions[:, ptr] = actions
        self.rewards[:, ptr] = rewards
        self.dones[:, ptr] = dones
        self.truncations[:, ptr] = truncations
        self.next_observations[:, ptr] = next_observations
        if self.asymmetric_obs:
            critic_observations = tensor_dict["critic_observations"]
            next_critic_observations = tensor_dict["next"]["critic_observations"]

            if self.playground_mode:
                # Extract and store only the privileged part
                privileged_observations = critic_observations[:, self.n_obs :]
                next_privileged_observations = next_critic_observations[:, self.n_obs :]
                self.privileged_observations[:, ptr] = privileged_observations
                self.next_privileged_observations[:, ptr] = next_privileged_observations
            else:
                # Store full critic observations
                self.critic_observations[:, ptr] = critic_observations
                self.next_critic_observations[:, ptr] = next_critic_observations
        self.ptr += 1

    @torch.no_grad()
    def sample(self, batch_size: int):
        # we will sample n_env * batch_size transitions

        if self.n_steps == 1:
            indices = torch.randint(
                0,
                min(self.buffer_size, self.ptr),
                (self.n_env, batch_size),
                device=self.device,
            )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)
            observations = torch.gather(self.observations, 1, obs_indices).reshape(
                self.n_env * batch_size, self.n_obs
            )
            next_observations = torch.gather(
                self.next_observations, 1, obs_indices
            ).reshape(self.n_env * batch_size, self.n_obs)
            actions = torch.gather(self.actions, 1, act_indices).reshape(
                self.n_env * batch_size, self.n_act
            )

            rewards = torch.gather(self.rewards, 1, indices).reshape(
                self.n_env * batch_size
            )
            dones = torch.gather(self.dones, 1, indices).reshape(
                self.n_env * batch_size
            )
            truncations = torch.gather(self.truncations, 1, indices).reshape(
                self.n_env * batch_size
            )
            effective_n_steps = torch.ones_like(dones)
            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather privileged observations
                    priv_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.privileged_obs_size
                    )
                    privileged_observations = torch.gather(
                        self.privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)
                    next_privileged_observations = torch.gather(
                        self.next_privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)

                    # Concatenate with regular observations to form full critic observations
                    critic_observations = torch.cat(
                        [observations, privileged_observations], dim=1
                    )
                    next_critic_observations = torch.cat(
                        [next_observations, next_privileged_observations], dim=1
                    )
                else:
                    # Gather full critic observations
                    critic_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.n_critic_obs
                    )
                    critic_observations = torch.gather(
                        self.critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)
                    next_critic_observations = torch.gather(
                        self.next_critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)
        else:
            # Sample base indices
            if self.ptr >= self.buffer_size:
                # When the buffer is full, there is no protection against sampling across different episodes
                # We avoid this by temporarily setting self.pos - 1 to truncated = True if not done
                # https://github.com/DLR-RM/stable-baselines3/blob/b91050ca94f8bce7a0285c91f85da518d5a26223/stable_baselines3/common/buffers.py#L857-L860
                # TODO (Younggyo): Change the reference when this SB3 branch is merged
                current_pos = self.ptr % self.buffer_size
                curr_truncations = self.truncations[:, current_pos - 1].clone()
                self.truncations[:, current_pos - 1] = torch.logical_not(
                    self.dones[:, current_pos - 1]
                )
                indices = torch.randint(
                    0,
                    self.buffer_size,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            else:
                # Buffer not full - ensure n-step sequence doesn't exceed valid data
                max_start_idx = max(1, self.ptr - self.n_steps + 1)
                indices = torch.randint(
                    0,
                    max_start_idx,
                    (self.n_env, batch_size),
                    device=self.device,
                )
            obs_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            act_indices = indices.unsqueeze(-1).expand(-1, -1, self.n_act)

            # Get base transitions
            observations = torch.gather(self.observations, 1, obs_indices).reshape(
                self.n_env * batch_size, self.n_obs
            )
            actions = torch.gather(self.actions, 1, act_indices).reshape(
                self.n_env * batch_size, self.n_act
            )
            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather privileged observations
                    priv_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.privileged_obs_size
                    )
                    privileged_observations = torch.gather(
                        self.privileged_observations, 1, priv_obs_indices
                    ).reshape(self.n_env * batch_size, self.privileged_obs_size)

                    # Concatenate with regular observations to form full critic observations
                    critic_observations = torch.cat(
                        [observations, privileged_observations], dim=1
                    )
                else:
                    # Gather full critic observations
                    critic_obs_indices = indices.unsqueeze(-1).expand(
                        -1, -1, self.n_critic_obs
                    )
                    critic_observations = torch.gather(
                        self.critic_observations, 1, critic_obs_indices
                    ).reshape(self.n_env * batch_size, self.n_critic_obs)

            # Create sequential indices for each sample
            # This creates a [n_env, batch_size, n_step] tensor of indices
            seq_offsets = torch.arange(self.n_steps, device=self.device).view(1, 1, -1)
            all_indices = (
                indices.unsqueeze(-1) + seq_offsets
            ) % self.buffer_size  # [n_env, batch_size, n_step]

            # Gather all rewards and terminal flags
            # Using advanced indexing - result shapes: [n_env, batch_size, n_step]
            all_rewards = torch.gather(
                self.rewards.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_dones = torch.gather(
                self.dones.unsqueeze(-1).expand(-1, -1, self.n_steps), 1, all_indices
            )
            all_truncations = torch.gather(
                self.truncations.unsqueeze(-1).expand(-1, -1, self.n_steps),
                1,
                all_indices,
            )

            # Create masks for rewards *after* first done
            # This creates a cumulative product that zeroes out rewards after the first done
            all_dones_shifted = torch.cat(
                [torch.zeros_like(all_dones[:, :, :1]), all_dones[:, :, :-1]], dim=2
            )  # First reward should not be masked
            done_masks = torch.cumprod(
                1.0 - all_dones_shifted, dim=2
            )  # [n_env, batch_size, n_step]
            effective_n_steps = done_masks.sum(2)

            # Create discount factors
            discounts = torch.pow(
                self.gamma, torch.arange(self.n_steps, device=self.device)
            )  # [n_steps]

            # Apply masks and discounts to rewards
            masked_rewards = all_rewards * done_masks  # [n_env, batch_size, n_step]
            discounted_rewards = masked_rewards * discounts.view(
                1, 1, -1
            )  # [n_env, batch_size, n_step]

            # Sum rewards along the n_step dimension
            n_step_rewards = discounted_rewards.sum(dim=2)  # [n_env, batch_size]

            # Find index of first done or truncation or last step for each sequence
            first_done = torch.argmax(
                (all_dones > 0).float(), dim=2
            )  # [n_env, batch_size]
            first_trunc = torch.argmax(
                (all_truncations > 0).float(), dim=2
            )  # [n_env, batch_size]

            # Handle case where there are no dones or truncations
            no_dones = all_dones.sum(dim=2) == 0
            no_truncs = all_truncations.sum(dim=2) == 0

            # When no dones or truncs, use the last index
            first_done = torch.where(no_dones, self.n_steps - 1, first_done)
            first_trunc = torch.where(no_truncs, self.n_steps - 1, first_trunc)

            # Take the minimum (first) of done or truncation
            final_indices = torch.minimum(
                first_done, first_trunc
            )  # [n_env, batch_size]

            # Create indices to gather the final next observations
            final_next_obs_indices = torch.gather(
                all_indices, 2, final_indices.unsqueeze(-1)
            ).squeeze(
                -1
            )  # [n_env, batch_size]

            # Gather final values
            final_next_observations = self.next_observations.gather(
                1, final_next_obs_indices.unsqueeze(-1).expand(-1, -1, self.n_obs)
            )
            final_dones = self.dones.gather(1, final_next_obs_indices)
            final_truncations = self.truncations.gather(1, final_next_obs_indices)

            if self.asymmetric_obs:
                if self.playground_mode:
                    # Gather final privileged observations
                    final_next_privileged_observations = (
                        self.next_privileged_observations.gather(
                            1,
                            final_next_obs_indices.unsqueeze(-1).expand(
                                -1, -1, self.privileged_obs_size
                            ),
                        )
                    )

                    # Reshape for output
                    next_privileged_observations = (
                        final_next_privileged_observations.reshape(
                            self.n_env * batch_size, self.privileged_obs_size
                        )
                    )

                    # Concatenate with next observations to form full next critic observations
                    next_observations_reshaped = final_next_observations.reshape(
                        self.n_env * batch_size, self.n_obs
                    )
                    next_critic_observations = torch.cat(
                        [next_observations_reshaped, next_privileged_observations],
                        dim=1,
                    )
                else:
                    # Gather final next critic observations directly
                    final_next_critic_observations = (
                        self.next_critic_observations.gather(
                            1,
                            final_next_obs_indices.unsqueeze(-1).expand(
                                -1, -1, self.n_critic_obs
                            ),
                        )
                    )
                    next_critic_observations = final_next_critic_observations.reshape(
                        self.n_env * batch_size, self.n_critic_obs
                    )

            # Reshape everything to batch dimension
            rewards = n_step_rewards.reshape(self.n_env * batch_size)
            dones = final_dones.reshape(self.n_env * batch_size)
            truncations = final_truncations.reshape(self.n_env * batch_size)
            effective_n_steps = effective_n_steps.reshape(self.n_env * batch_size)
            next_observations = final_next_observations.reshape(
                self.n_env * batch_size, self.n_obs
            )

        out = TensorDict(
            {
                "observations": observations,
                "actions": actions,
                "next": {
                    "rewards": rewards,
                    "dones": dones,
                    "truncations": truncations,
                    "observations": next_observations,
                    "effective_n_steps": effective_n_steps,
                },
            },
            batch_size=self.n_env * batch_size,
        )
        if self.asymmetric_obs:
            out["critic_observations"] = critic_observations
            out["next"]["critic_observations"] = next_critic_observations

        if self.n_steps > 1 and self.ptr >= self.buffer_size:
            # Roll back the truncation flags introduced for safe sampling
            self.truncations[:, current_pos - 1] = curr_truncations
        return out


class FastDSACReplay(SimpleReplayBuffer):
    _checkpoint_fields = (
        "observations", "actions", "rewards", "dones", "truncations",
        "next_observations", "write_positions", "valid_counts",
    )

    def __init__(
        self, n_env, buffer_size, n_obs, n_act, device, *, observation_dtype=torch.float32,
        n_steps=1, gamma=0.99, reward_transform=None, replay_compact_next_obs=False,
        two_scale_critic_enabled=False, two_scale_event_threshold=0.25,
    ):
        super().__init__(
            n_env, buffer_size, n_obs, n_act, n_obs, device=device, observation_dtype=observation_dtype,
            n_steps=n_steps, gamma=gamma, compact_next_obs=replay_compact_next_obs,
        )
        self.reward_transform = reward_transform
        self.two_scale_critic_enabled = two_scale_critic_enabled
        self.two_scale_event_threshold = two_scale_event_threshold
        self.replay_compact_next_obs = replay_compact_next_obs
        if replay_compact_next_obs:
            capacity = max(n_env * 2, int(n_env * buffer_size * 0.04))
            self.latest_next_observations = torch.zeros((n_env, n_obs), device=device, dtype=observation_dtype)
            self.boundary_next_observations = torch.zeros((capacity, n_obs), device=device, dtype=observation_dtype)
            self.boundary_ptr = torch.full((n_env, buffer_size), -1, device=device, dtype=torch.int32)
            self.boundary_owners = torch.full((capacity,), -1, device=device, dtype=torch.long)
            self.boundary_write_pos = torch.zeros((), device=device, dtype=torch.long)
            self._checkpoint_fields = tuple(field for field in self._checkpoint_fields if field != "next_observations") + (
                "latest_next_observations", "boundary_next_observations", "boundary_ptr", "boundary_owners", "boundary_write_pos",
            )
        if n_steps > 1 or replay_compact_next_obs:
            self.step_ids = torch.full((n_env, buffer_size), -1, dtype=torch.long, device=device)
            self._checkpoint_fields += ("step_ids",)
        if n_steps > 1:
            self.window_offsets = torch.arange(n_steps, device=device)
            self.reward_discounts = gamma ** self.window_offsets
        self.write_positions = torch.zeros(n_env, dtype=torch.long, device=device)
        self.valid_counts = torch.zeros(n_env, dtype=torch.long, device=device)
        self.active_agent_ids = torch.empty(0, dtype=torch.long, device=device)
        self.active_agent_set = set()
        self._active_agent_ids_dirty = False

    def checkpoint_state(self):
        return {field: getattr(self, field) for field in self._checkpoint_fields}

    def restore_checkpoint_state(self, state):
        for field in self._checkpoint_fields:
            if field in ("boundary_next_observations", "boundary_owners"):
                setattr(self, field, state[field].to(self.device).clone())
            else:
                getattr(self, field).copy_(state[field])
        # Rebuild host layout metadata once during restore, outside the sampling path.
        self.active_agent_set = set(self.valid_counts.cpu().nonzero().flatten().tolist())
        self.active_agent_ids = torch.tensor(sorted(self.active_agent_set), dtype=torch.long, device=self.device)
        self._active_agent_ids_dirty = False

    def _track_active_agents(self, agent_ids):
        # Counts only grow until restore, which rebuilds the active layout.
        if self.active_agent_ids.numel() == self.valid_counts.numel():
            return
        if torch.is_tensor(agent_ids) and agent_ids.device.type != "cpu":
            self._active_agent_ids_dirty = True
            return
        host_ids = agent_ids.tolist() if hasattr(agent_ids, "tolist") else list(agent_ids)
        previous_count = len(self.active_agent_set)
        self.active_agent_set.update(host_ids)
        if len(self.active_agent_set) != previous_count:
            self.active_agent_ids = torch.tensor(sorted(self.active_agent_set), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def extend(self, agent_ids, transitions):
        self._track_active_agents(agent_ids)
        ids = torch.as_tensor(agent_ids, device=self.device)
        positions = self.write_positions[ids]
        successor = transitions["next"]
        observations = transitions["observations"].to(self.observations.dtype)
        if self.replay_compact_next_obs:
            self._preserve_boundaries(ids, positions, transitions, observations)
        self.observations[ids, positions] = observations
        self.actions[ids, positions] = transitions["actions"]
        if self.replay_compact_next_obs:
            self.latest_next_observations[ids] = successor["observations"].to(self.observations.dtype)
        else:
            self.next_observations[ids, positions] = successor["observations"].to(self.next_observations.dtype)
        self.rewards[ids, positions] = successor["rewards"]
        self.dones[ids, positions] = successor["dones"].to(self.dones.dtype)
        self.truncations[ids, positions] = successor["truncations"].to(self.truncations.dtype)
        if self.n_steps > 1 or self.replay_compact_next_obs:
            self.step_ids[ids, positions] = transitions["step_ids"]
        self.write_positions[ids] = (positions + 1) % self.buffer_size
        self.valid_counts[ids] = (self.valid_counts[ids] + 1).clamp_max(self.buffer_size)
        return ids, positions

    def _preserve_boundaries(self, ids, positions, transitions, observations):
        old_ptr = self.boundary_ptr[ids, positions].long()
        self.boundary_owners[old_ptr[old_ptr >= 0]] = -1
        self.boundary_ptr[ids, positions] = -1
        previous = (positions - 1) % self.buffer_size
        # Preserve terminal successors too: gather exposes them even without bootstrap.
        mismatch = (self.latest_next_observations[ids] != observations).any(-1)
        needed = (self.valid_counts[ids] > 0) & (previous != positions) & (
            self.truncations[ids, previous] | self.dones[ids, previous] | mismatch
            | (transitions["step_ids"] != self.step_ids[ids, previous] + 1))
        # Resolve the variable-length selection only once on CUDA.
        rows = needed.nonzero(as_tuple=True)[0]
        count = rows.numel()
        if count == 0:
            return
        boundary_ids = ids[rows]
        boundary_positions = previous[rows]
        capacity = self.boundary_owners.numel()
        order = (torch.arange(capacity, device=self.device) + self.boundary_write_pos) % capacity
        free = order[self.boundary_owners[order] < 0]
        if free.numel() < count:
            growth = max(capacity, count - free.numel())
            self.boundary_next_observations = torch.cat((self.boundary_next_observations,
                self.observations.new_zeros((growth, self.n_obs))))
            self.boundary_owners = torch.cat((self.boundary_owners,
                torch.full((growth,), -1, device=self.device, dtype=torch.long)))
            free = torch.cat((free, torch.arange(capacity, capacity + growth, device=self.device)))
        slots = free[:count]
        self.boundary_next_observations[slots] = self.latest_next_observations[boundary_ids]
        self.boundary_owners[slots] = boundary_ids * self.buffer_size + boundary_positions
        self.boundary_ptr[boundary_ids, boundary_positions] = slots.to(torch.int32)
        self.boundary_write_pos.add_(count).remainder_(self.boundary_owners.numel())

    def _sample_layout(self, batch_size):
        if self._active_agent_ids_dirty:
            self.active_agent_ids = self.valid_counts.nonzero().flatten()
            self._active_agent_ids_dirty = False
        ids = self.active_agent_ids
        if ids.numel() == 0:
            raise ValueError("FastDSAC replay has no valid transitions")
        samples_per_agent, remainder = divmod(batch_size, ids.numel())
        extra_rows = None
        if remainder:
            extra_rows = torch.randperm(ids.numel(), device=self.device)[:remainder]
        if samples_per_agent == 0:
            return ids[extra_rows], 1, None
        return ids, samples_per_agent, extra_rows

    def _join_draws(self, positions, extra_rows, extra_positions):
        rows = torch.arange(positions.size(0), device=self.device).repeat_interleave(positions.size(1))
        rows = torch.cat((rows, extra_rows))
        positions = torch.cat((positions.flatten(), extra_positions.flatten())).unsqueeze(1)
        return rows, positions

    @torch.no_grad()
    def sample(self, batch_size):
        ids, samples_per_agent, extra_rows = self._sample_layout(batch_size)
        counts = self.valid_counts[ids, None]
        # float32 has exact integer precision up to 2^24, avoiding slow FP64 RNG on consumer GPUs.
        positions = (
            torch.rand((ids.numel(), samples_per_agent), dtype=torch.float32, device=self.device) * counts
        ).long().clamp_max(counts - 1)
        if extra_rows is not None:
            extra_counts = counts[extra_rows]
            extra_draws = torch.rand((extra_rows.numel(), 1), dtype=torch.float32, device=self.device)
            extra_positions = (extra_draws * extra_counts).long().clamp_max(extra_counts - 1)
            rows, positions = self._join_draws(positions, extra_rows, extra_positions)
            ids = ids[rows]
        return self._gather(ids, positions)

    def _gather(self, ids, positions):
        ids = ids[:, None]
        end_positions = positions
        if self.n_steps > 1:
            window = (positions.unsqueeze(-1) + self.window_offsets) % self.buffer_size
            window_ids = ids.unsqueeze(-1)
            step_ids = self.step_ids[window_ids, window]
            window_dones = self.dones[window_ids, window]
            terminal = window_dones.bool()
            contiguous = step_ids == step_ids[..., :1] + self.window_offsets
            contiguous[..., 1:] &= ~terminal[..., :-1]
            valid = contiguous.cumprod(dim=-1, dtype=torch.int32).bool()
            effective_n_steps = valid.sum(dim=-1)
            end_indices = (effective_n_steps - 1).unsqueeze(-1)
            end_positions = window.gather(-1, end_indices).squeeze(-1)
            dones = window_dones.gather(-1, end_indices).flatten()
            rewards = self.rewards[window_ids, window]
            if self.two_scale_critic_enabled:
                events = (rewards.abs() >= self.two_scale_event_threshold) | terminal
            if self.reward_transform is not None:
                rewards = self.reward_transform(rewards)
            rewards = rewards.masked_fill(~valid, 0)
            if self.two_scale_critic_enabled:
                event_rewards = rewards.masked_fill(~events, 0)
                dense_rewards = rewards - event_rewards
                rewards_ev = (event_rewards * self.reward_discounts).sum(dim=-1).flatten()
                rewards_dn = (dense_rewards * self.reward_discounts).sum(dim=-1).flatten()
            rewards = (rewards * self.reward_discounts).sum(dim=-1).flatten()
        else:
            dones = self.dones[ids, positions].flatten()
            rewards = self.rewards[ids, positions].flatten()
            if self.two_scale_critic_enabled:
                events = (rewards.abs() >= self.two_scale_event_threshold) | dones.bool()
            if self.reward_transform is not None:
                rewards = self.reward_transform(rewards)
            if self.two_scale_critic_enabled:
                rewards_ev = rewards.masked_fill(~events, 0)
                rewards_dn = rewards - rewards_ev

        if self.replay_compact_next_obs:
            ptr = self.boundary_ptr[ids, end_positions].long()
            latest = end_positions == (self.write_positions[ids] - 1) % self.buffer_size
            next_observations = torch.where(latest.unsqueeze(-1), self.latest_next_observations[ids],
                torch.where((ptr >= 0).unsqueeze(-1), self.boundary_next_observations[ptr.clamp_min(0)],
                    self.observations[ids, (end_positions + 1) % self.buffer_size]))
        else:
            next_observations = self.next_observations[ids, end_positions]
        batch = TensorDict(
            {
                "observations": self.observations[ids, positions].flatten(0, 1).float(),
                "actions": self.actions[ids, positions].flatten(0, 1),
                "next": {
                    "observations": next_observations.flatten(0, 1).float(),
                    "rewards": rewards,
                    "dones": dones.long(),
                    "truncations": self.truncations[ids, end_positions].flatten().long(),
                },
            },
            batch_size=[dones.numel()],
        )
        if self.two_scale_critic_enabled:
            batch["next", "rewards_ev"] = rewards_ev
            batch["next", "rewards_dn"] = rewards_dn
        if self.n_steps > 1:
            batch["next", "effective_n_steps"] = effective_n_steps.flatten()
        return batch


class DemoReplayBuffer:
    """Immutable demonstrations stored on the CPU or learner GPU."""

    def __init__(self, path, *, n_obs, n_act, dt, n_steps, gamma, device,
                 action_distribution, max_transitions=None, reward_transform=None,
                 two_scale_critic_enabled=False, two_scale_event_threshold=0.25, storage_device="auto"):
        path = Path(path)
        files = sorted(file for file in path.glob("*.pt") if file.is_file()) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"Demo replay contains no .pt files: {path}")
        self.device = device
        shards = []
        trajectories = transitions = 0
        for file in files:
            data = torch.load(file, map_location="cpu", weights_only=True)
            meta = data["metadata"]
            if not math.isclose(meta["dt_seconds"], dt, abs_tol=1e-6):
                raise ValueError(f"Demo replay dt mismatch: {file}")
            obs, actions, successor = data["observations"], data["actions"], data["next"]
            count = len(obs)
            if obs.shape != (count, n_obs) or successor["observations"].shape != obs.shape:
                raise ValueError(f"Demo replay obs_dim mismatch: {file}")
            if actions.shape != (count, n_act):
                raise ValueError(f"Demo replay action_dim mismatch: {file}")
            if not all(torch.isfinite(tensor).all() for tensor in
                       (obs, actions, successor["observations"], successor["rewards"])):
                raise ValueError(f"Demo replay has nonfinite data: {file}")
            if (meta.get("action_distribution", action_distribution) != action_distribution
                    or action_distribution not in ("gaussian", "tanh_mean_gaussian", "tanh_gaussian")
                    or (actions.abs() > 1).any()):
                raise ValueError(f"Demo replay incompatible action_distribution: {file}")
            if action_distribution == "tanh_gaussian" and (actions.abs() >= 1).any():
                raise ValueError(f"Demo replay tanh_gaussian requires actions strictly within (-1, 1): {file}")
            if count == 0:
                raise ValueError(f"Empty demo replay shard: {file}")
            if any(data[key].shape != (count,) for key in ("episode_id", "step_ids")) or any(
                successor[key].shape != (count,) for key in ("rewards", "dones", "truncations")
            ):
                raise ValueError(f"Demo replay invalid transition fields: {file}")
            if any(((successor[key] != 0) & (successor[key] != 1)).any() for key in ("dones", "truncations")):
                raise ValueError(f"Demo replay invalid terminal flags: {file}")
            if max_transitions is not None:
                count = min(count, max_transitions - transitions)
            index = torch.arange(count)
            episode, steps = data["episode_id"], data["step_ids"]
            done, trunc = successor["dones"].bool(), successor["truncations"].bool()
            end = index.clone()
            reward = torch.zeros(count)
            event_reward = torch.zeros_like(reward)
            valid = torch.ones(count, dtype=torch.bool)
            for offset in range(n_steps):
                candidate = (index + offset).clamp_max(count - 1)
                if offset:
                    valid &= (index + offset < count) & ~done[end] & ~trunc[end]
                    valid &= (episode[candidate] == episode[index]) & (steps[candidate] == steps[index] + offset)
                end = torch.where(valid, candidate, end)
                raw = successor["rewards"][candidate]
                transformed = reward_transform(raw) if reward_transform else raw
                discounted = transformed.masked_fill(~valid, 0) * gamma ** offset
                reward += discounted
                if two_scale_critic_enabled:
                    event_reward += discounted * ((raw.abs() >= two_scale_event_threshold) | done[candidate])
            next_data = {
                "observations": successor["observations"][end].float(),
                "rewards": reward, "dones": done[end].long(), "truncations": trunc[end].long(),
            }
            if n_steps > 1:
                next_data["effective_n_steps"] = end - index + 1
            if two_scale_critic_enabled:
                next_data.update(rewards_ev=event_reward, rewards_dn=reward-event_reward)
            shards.append(TensorDict({
                "observations": obs[:count].float(), "actions": actions[:count].float(),
                "next": next_data, "is_demo": torch.ones(count, dtype=torch.bool),
            }, batch_size=[count]))
            transitions += count
            trajectories += episode[:count].unique().numel()
            if transitions == max_transitions:
                break
        self.data = torch.cat(shards)
        learner_device = torch.device(device)
        if storage_device not in ("auto", "cpu", "cuda"):
            raise ValueError("Invalid demo storage_device")
        if storage_device == "cuda" and learner_device.type != "cuda":
            raise ValueError("CUDA demo storage requires a CUDA learner")
        data_bytes = sum(t.numel() * t.element_size() for t in self.data.values(True, True))
        if storage_device == "cuda" or (storage_device == "auto" and learner_device.type == "cuda"
                and data_bytes < 4 * 1024**3 and data_bytes < torch.cuda.mem_get_info(learner_device)[0]):
            self.data = self.data.to(learner_device)
        self.storage_device = self.data["observations"].device
        self.pin_samples = self.storage_device.type == "cpu" and learner_device.type == "cuda"
        print(f"Demo replay: files={len(shards)}, trajectories={trajectories}, "
              f"transitions={transitions}, driving_hours={transitions * dt / 3600:.6f}")

    def sample(self, batch_size):
        batch = self.data[torch.randint(len(self.data), (batch_size,), device=self.storage_device)]
        if self.pin_samples:
            batch = batch.pin_memory()
        return batch.to(self.device, non_blocking=self.pin_samples)


def current_demo_ratio(config, agent_steps):
    if config["demo_ratio_end"] is None:
        return config["demo_ratio"]
    progress = min(agent_steps / config["demo_ratio_anneal_steps"], 1.0)
    return config["demo_ratio"] + progress * (config["demo_ratio_end"] - config["demo_ratio"])


def sample_mixed_replay(replay, demo, batch_size, ratio, beta=None):
    demo_count = round(batch_size * ratio)
    online_count = batch_size - demo_count
    batches = []
    if online_count:
        online = replay.sample(online_count) if beta is None else replay.sample(online_count, beta)
        online["is_demo"] = torch.zeros(online_count, dtype=torch.bool, device=online["actions"].device)
        batches.append(online)
    if demo_count:
        offline = demo.sample(demo_count)
        if beta is not None:
            offline["per_weights"] = torch.ones(demo_count, device=offline["actions"].device)
            offline["per_indices"] = torch.full((demo_count,), -1, dtype=torch.long, device=offline["actions"].device)
        batches.append(offline)
    return torch.cat(batches)


def update_mixed_priorities(replay, batch, td_errors):
    online = ~batch["is_demo"]
    if online.any():
        replay.update_priorities(batch[online], td_errors[online])


def demo_bc_loss(actor, observations, actions, demo_mask, gate, loss_type, distribution=None):
    if loss_type == "mse":
        mode = distribution.mode() if distribution is not None else actor.get_actions(observations, is_deterministic=True)[0]
        terms = (mode - actions).square().mean(-1)
    else:
        safe_actions = torch.where(demo_mask[:, None], actions, 0.0)
        if distribution is None:
            distribution, _ = actor.forward_eval(observations)
            terms = -distribution.log_prob(safe_actions).sum(-1)
        else:
            terms = -distribution.log_prob(safe_actions)
    return terms.masked_fill(~(gate & demo_mask), 0).sum() / demo_mask.sum().clamp_min(1)

class CachedTDFastDSACReplay(FastDSACReplay):
    _checkpoint_fields = (*FastDSACReplay._checkpoint_fields, "cached_z", "is_event", "ema_max_z", "utd_scale")

    def __init__(self, *replay_args, prescreen_args, **replay_options):
        super().__init__(*replay_args, **replay_options)
        self.prescreen_args = prescreen_args
        shape = self.observations.shape[:2]
        self.cached_z = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.is_event = torch.zeros(shape, dtype=torch.bool, device=self.device)
        self.ema_max_z = torch.zeros((), device=self.device)
        self.utd_scale = torch.ones((), device=self.device)

    @torch.no_grad()
    def extend(self, agent_ids, transitions):
        ids, positions = super().extend(agent_ids, transitions)
        self.cached_z[ids, positions] = PRESCREEN_UNVISITED_SCORE
        successor = transitions["next"]
        self.is_event[ids, positions] = successor["dones"].bool() | (
            successor["rewards"].abs() > self.prescreen_args.replay_prescreen_event_reward_threshold
        )
        return ids, positions

    @torch.no_grad()
    def prescreen_candidates(self, batch_size):
        args = self.prescreen_args
        candidate_count = max(batch_size, int(round(batch_size * args.replay_prescreen_oversample_factor)))
        ids, samples_per_agent, extra_rows = self._sample_layout(candidate_count)
        counts = self.valid_counts[ids, None]
        positions = (
            torch.rand((ids.numel(), samples_per_agent), device=self.device, dtype=torch.float32) * counts
        ).long().clamp_max(counts - 1)
        if extra_rows is not None:
            extra_counts = counts[extra_rows]
            extra_positions = (
                torch.rand((extra_rows.numel(), 1), device=self.device, dtype=torch.float32) * extra_counts
            ).long().clamp_max(extra_counts - 1)
            rows, positions = self._join_draws(positions, extra_rows, extra_positions)
            ids = ids[rows]
        else:
            ids = ids.repeat_interleave(samples_per_agent)
        positions = positions.flatten()
        # Permute candidates so the [:batch_size] actor prefix covers all active agents uniformly.
        permutation = torch.randperm(ids.numel(), device=self.device)
        return ids[permutation], positions[permutation]

    @torch.no_grad()
    def candidate_diagnostics(self, ids, positions, *, update_ema=False):
        args = self.prescreen_args
        scores = self.cached_z[ids, positions]
        events = self.is_event[ids, positions]
        visited = scores < PRESCREEN_VISITED_CUTOFF
        visited_count = visited.sum().clamp_min(1)
        if update_ema:
            batch_max = scores.masked_fill(~visited, 0).max()
            smoothed = self.ema_max_z.lerp(batch_max, args.replay_prescreen_ema_beta)
            self.ema_max_z.copy_(torch.where(visited.any(), smoothed, self.ema_max_z))
        threshold = args.replay_prescreen_threshold_scale * self.ema_max_z
        kept = ((scores >= threshold) | events | ~visited).float().mean()
        if not args.replay_prescreen_adaptive_utd:
            kept = torch.full_like(kept, 1.0 / args.replay_prescreen_oversample_factor)
        return {
            "prescreen_unvisited_fraction": (~visited).float().mean(),
            "prescreen_event_fraction": events.float().mean(),
            "prescreen_cached_z_mean": scores.masked_fill(~visited, 0).sum() / visited_count,
            "prescreen_kept_fraction": kept,
            "prescreen_utd_scale": self.utd_scale.clone(),
        }

    @torch.no_grad()
    def sample_prescreened(self, batch_size, *, need_actor_batch, log_diagnostics=False):
        ids, positions = self.prescreen_candidates(batch_size)
        scores = self.cached_z[ids, positions].clone()
        args = self.prescreen_args
        if args.replay_prescreen_keep_events:
            scores = torch.where(self.is_event[ids, positions], scores.clamp_min(PRESCREEN_EVENT_SCORE), scores)
        if args.replay_prescreen_leak_fraction > 0:
            leak = torch.rand_like(scores) < args.replay_prescreen_leak_fraction
            scores = torch.where(leak, scores.clamp_min(PRESCREEN_LEAK_SCORE), scores)
        selected = torch.topk(scores, batch_size, sorted=False).indices
        critic_ids, critic_positions = ids[selected], positions[selected]
        batch = self._gather(critic_ids, critic_positions[:, None])
        actor_obs = self.observations[ids[:batch_size], positions[:batch_size]].float() if need_actor_batch else None
        diagnostics = self.candidate_diagnostics(ids, positions) if log_diagnostics else {}
        return batch, (critic_ids, critic_positions), actor_obs, diagnostics

    @torch.no_grad()
    def update_cached_z(self, agent_ids, positions, td_scores):
        self.cached_z[agent_ids, positions] = td_scores.detach().to(self.cached_z.dtype)


class PrioritizedFastDSACReplay(FastDSACReplay):
    _checkpoint_fields = (*FastDSACReplay._checkpoint_fields, "priority_mass", "max_priority_mass")

    def __init__(self, n_env, buffer_size, n_obs, n_act, device, per, **replay_options):
        super().__init__(n_env, buffer_size, n_obs, n_act, device, **replay_options)
        self.alpha = per["alpha"]
        self.epsilon = per["epsilon"]
        self.priority_mass = torch.zeros(n_env, buffer_size, device=device, dtype=torch.float32)
        self.max_priority_mass = self.priority_mass.new_ones(())

    @torch.no_grad()
    def extend(self, agent_ids, transitions):
        ids, positions = super().extend(agent_ids, transitions)
        self.priority_mass[ids, positions] = self.max_priority_mass

    @torch.no_grad()
    def sample(self, batch_size, beta):
        valid_count = self.valid_counts.sum()
        if not valid_count:
            raise ValueError("FastDSAC replay has no valid transitions")

        mass = self.priority_mass.flatten()
        cumulative = mass.cumsum(dim=0, dtype=torch.float64)
        total = cumulative[-1]
        draws = torch.rand(batch_size, device=self.device, dtype=cumulative.dtype) * total
        indices = torch.searchsorted(cumulative, draws, right=True)
        probabilities = mass[indices].to(cumulative.dtype) / total
        weights = (valid_count * probabilities).pow(-beta).float()
        del cumulative

        ids = indices // self.buffer_size
        positions = (indices % self.buffer_size).unsqueeze(1)
        batch = self._gather(ids, positions)
        batch["per_weights"] = weights
        batch["per_indices"] = indices
        return batch

    @torch.no_grad()
    def update_priorities(self, batch, td_errors):
        mass = (td_errors.float() + self.epsilon).pow(self.alpha)
        mass = torch.where(torch.isfinite(mass), mass.clamp_min(torch.finfo(mass.dtype).tiny), self.max_priority_mass)
        self.priority_mass.flatten().scatter_reduce_(
            0, batch["per_indices"], mass, reduce="amax", include_self=False
        )
        self.max_priority_mass.copy_(torch.maximum(self.max_priority_mass, mass.max()))


class EmpiricalNormalization(nn.Module):
    """Normalize mean and variance of values based on empirical values."""

    def __init__(self, shape, device, eps=1e-2, until=None):
        """Initialize EmpiricalNormalization module.

        Args:
            shape (int or tuple of int): Shape of input values except batch axis.
            eps (float): Small value for stability.
            until (int or None): If this arg is specified, the link learns input values until the sum of batch sizes
            exceeds it.
        """
        super().__init__()
        self.eps = eps
        self.until = until
        self.device = device
        self.register_buffer("_mean", torch.zeros(shape).unsqueeze(0).to(device))
        self.register_buffer("_var", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("_std", torch.ones(shape).unsqueeze(0).to(device))
        self.register_buffer("count", torch.tensor(0, dtype=torch.long).to(device))

    @property
    def mean(self):
        return self._mean.squeeze(0).clone()

    @property
    def std(self):
        return self._std.squeeze(0).clone()

    @torch.no_grad()
    def forward(
        self, x: torch.Tensor, center: bool = True, update: bool = True
    ) -> torch.Tensor:
        if x.shape[1:] != self._mean.shape[1:]:
            raise ValueError(
                f"Expected input of shape (*,{self._mean.shape[1:]}), got {x.shape}"
            )

        if self.training and update:
            self.update(x)
        if center:
            return (x - self._mean) / (self._std + self.eps)
        else:
            return x / (self._std + self.eps)

    @torch.jit.unused
    def update(self, x):
        if self.until is not None and self.count >= self.until:
            return

        if dist.is_available() and dist.is_initialized():
            # Calculate global batch size arithmetically
            local_batch_size = x.shape[0]
            world_size = dist.get_world_size()
            global_batch_size = world_size * local_batch_size

            # Calculate the stats
            x_shifted = x - self._mean
            local_sum_shifted = torch.sum(x_shifted, dim=0, keepdim=True)
            local_sum_sq_shifted = torch.sum(x_shifted.pow(2), dim=0, keepdim=True)

            # Sync the stats across all processes
            stats_to_sync = torch.cat([local_sum_shifted, local_sum_sq_shifted], dim=0)
            dist.all_reduce(stats_to_sync, op=dist.ReduceOp.SUM)
            global_sum_shifted, global_sum_sq_shifted = stats_to_sync

            # Calculate the mean and variance of the global batch
            batch_mean_shifted = global_sum_shifted / global_batch_size
            batch_var = (
                global_sum_sq_shifted / global_batch_size - batch_mean_shifted.pow(2)
            )
            batch_mean = batch_mean_shifted + self._mean

        else:
            global_batch_size = x.shape[0]
            batch_mean = torch.mean(x, dim=0, keepdim=True)
            batch_var = torch.var(x, dim=0, keepdim=True, unbiased=False)

        new_count = self.count + global_batch_size

        # Update mean
        delta = batch_mean - self._mean
        self._mean.copy_(self._mean + delta * (global_batch_size / new_count))

        # Update variance
        delta2 = batch_mean - self._mean
        m_a = self._var * self.count
        m_b = batch_var * global_batch_size
        M2 = m_a + m_b + delta2.pow(2) * (self.count * global_batch_size / new_count)
        self._var.copy_(M2 / new_count)
        self._std.copy_(self._var.sqrt())
        self.count.copy_(new_count)

    @torch.jit.unused
    def inverse(self, y):
        return y * (self._std + self.eps) + self._mean


class RewardNormalizer(nn.Module):
    def __init__(
        self,
        gamma: float,
        device: torch.device,
        g_max: float = 10.0,
        epsilon: float = 1e-8,
    ):
        super().__init__()
        self.register_buffer(
            "G", torch.zeros(1, device=device)
        )  # running estimate of the discounted return
        self.register_buffer("G_r_max", torch.zeros(1, device=device))  # running-max
        self.G_rms = EmpiricalNormalization(shape=1, device=device)
        self.gamma = gamma
        self.g_max = g_max
        self.epsilon = epsilon

    def _scale_reward(self, rewards: torch.Tensor) -> torch.Tensor:
        var_denominator = self.G_rms.std[0] + self.epsilon
        min_required_denominator = self.G_r_max / self.g_max
        denominator = torch.maximum(var_denominator, min_required_denominator)

        return rewards / denominator

    def update_stats(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
    ):
        self.G = self.gamma * (1 - dones) * self.G + rewards
        self.G_rms.update(self.G.view(-1, 1))

        local_max = torch.max(torch.abs(self.G))

        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(local_max, op=dist.ReduceOp.MAX)

        self.G_r_max = max(self.G_r_max, local_max)

    def forward(self, rewards: torch.Tensor) -> torch.Tensor:
        return self._scale_reward(rewards)



class IdentityWithUpdate(nn.Identity):

    def forward(self, x, update: bool = False):
        return x


def resolve_weight_decay(args: BaseArgs, name: str) -> float:
    """Effective AdamW decay for ``actor``/``critic``/``alpha``; alpha defaults to 0.0."""
    decay = getattr(args, f"{name}_weight_decay")
    if decay is not None:
        return float(decay)
    return 0.0 if name == "alpha" else float(args.weight_decay)


NO_DECAY_MODULES = (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._NormBase)


def split_decay_parameters(module: nn.Module, weight_decay: float):
    """Split module parameters into AdamW groups.

    Only matrix-shaped weights (``ndim >= 2``) outside normalization layers are decayed.
    Biases, normalization affine parameters and every other 1D/scalar parameter use
    ``weight_decay=0.0`` so decoupled decay cannot drag log-std biases or LayerNorm gains.
    The decayed group is always first when it is non-empty.
    """
    norm_parameters = {
        id(parameter)
        for submodule in module.modules()
        if isinstance(submodule, NO_DECAY_MODULES)
        for parameter in submodule.parameters(recurse=False)
    }
    decay, no_decay = [], []
    for parameter in module.parameters():
        if parameter.ndim >= 2 and id(parameter) not in norm_parameters:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    groups = (
        {"params": decay, "weight_decay": float(weight_decay)},
        {"params": no_decay, "weight_decay": 0.0},
    )
    return [group for group in groups if group["params"]]


def upgrade_legacy_optimizer_state(optimizer: optim.Optimizer, state_dict, parameters):
    """Map a single-group optimizer state (pre parameter grouping) onto grouped parameters.

    ``parameters`` must be the parameter iterable that originally built the single group.
    Saved hyperparameters are kept, except ``weight_decay`` which follows the new grouping.
    """
    saved_groups = state_dict["param_groups"]
    if len(saved_groups) == len(optimizer.param_groups):
        return state_dict
    parameters = list(parameters)
    if len(saved_groups) != 1 or len(saved_groups[0]["params"]) != len(parameters):
        raise ValueError("FastDSAC optimizer state does not match the current parameter groups")
    saved_ids = {id(parameter): index for parameter, index in zip(parameters, saved_groups[0]["params"])}
    groups = []
    for group in optimizer.param_groups:
        upgraded = {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in saved_groups[0].items()
        }
        upgraded["params"] = [saved_ids[id(parameter)] for parameter in group["params"]]
        upgraded["weight_decay"] = group["weight_decay"]
        groups.append(upgraded)
    return {**state_dict, "param_groups": groups}


def two_scale_gaussian_terms(mean, std, td, target_sample, mean_std, bias):
    detached_std = std.detach()
    std_sq = detached_std.square()
    td_bound = 3 * mean_std
    bounded = mean.detach() + (target_sample - mean.detach()).clamp(-td_bound, td_bound)
    return (mean_std.square() + bias) * (
        -td / (std_sq + bias) * mean
        - ((mean.detach() - bounded).square() - std_sq)
        / (detached_std.pow(3) + bias) * std
    )


@torch.no_grad()
def compute_critic_priority_weights(
    td1: torch.Tensor,
    td2: torch.Tensor,
    qf1_std_detach: torch.Tensor,
    qf2_std_detach: torch.Tensor,
    bootstrap: torch.Tensor,
    raw_rewards: torch.Tensor,
    args: BaseArgs,
    per_weights: torch.Tensor | None = None,
    *, return_scores: bool = False, combined_scores=None, collect_metrics=True,
):
    """Compute scale-invariant TD scores, optional PAL/TD-filter normalized weights, and diagnostics."""
    if not (args.critic_pal_enabled or args.critic_td_filter_enabled):
        if combined_scores is not None and return_scores:
            return None, {}, combined_scores
        if args.replay_prescreen_enabled and return_scores:
            mean_std = 0.5 * (qf1_std_detach.float() + qf2_std_detach.float())
            scores = (td1.float().abs() + td2.float().abs()) / (2.0 * (mean_std + args.bias))
            return None, {}, scores
        return (None, {}, None) if return_scores else (None, {})
    if combined_scores is None:
        mean_std_detach = 0.5 * (qf1_std_detach.float() + qf2_std_detach.float())
        z = (td1.float().abs() + td2.float().abs()) / (2.0 * (mean_std_detach + args.bias))
    else:
        z = combined_scores
    norm_w, metrics = _normalize_priority_scores(z, bootstrap, raw_rewards, args, per_weights, collect_metrics)
    return (norm_w, metrics, z) if return_scores else (norm_w, metrics)


@torch.no_grad()
def _normalize_priority_scores(z, bootstrap, raw_rewards, args, per_weights, collect_metrics):
    if args.critic_pal_enabled:
        eff_w = (
            z.clamp(min=args.critic_pal_min_td)
            .pow(args.critic_pal_alpha)
            .clamp(max=args.critic_pal_max_weight)
        )

    if args.critic_td_filter_enabled:
        thresh = torch.quantile(z, args.critic_td_filter_drop_fraction)
        keep_mask = z >= thresh
        if args.critic_td_filter_keep_events:
            keep_mask = (
                keep_mask
                | (bootstrap < 0.5)
                | (raw_rewards.abs() > args.critic_td_filter_event_reward_threshold)
            )
        if args.critic_td_filter_leak_fraction > 0.0:
            keep_mask = keep_mask | (torch.rand_like(z) < args.critic_td_filter_leak_fraction)
        mask_weight = keep_mask.float()
        eff_w = eff_w * mask_weight if args.critic_pal_enabled else mask_weight

    if per_weights is not None:
        eff_w = eff_w * per_weights.float()

    denom = eff_w.mean().clamp_min(1e-8)
    norm_w = eff_w / denom
    metrics = {}
    if collect_metrics:
        metrics = {
            "critic_td_norm_mean": z.mean(),
            "critic_filter_kept_fraction": mask_weight.mean() if args.critic_td_filter_enabled else z.new_ones(()),
            "critic_pal_weight_max": norm_w.max(),
        }

    return norm_w, metrics


def build_fastdsac(
    args: BaseArgs,
    n_obs: int,
    n_act: int,
    device,
    *,
    actor_factory: Callable[[], FastDSACActor],
    critic_factory: Callable[[], FastDSACCritic],
    n_critic_obs=None,
):
    device = torch.device(device)
    torch.set_float32_matmul_precision("high")
    envs = SimpleNamespace(asymmetric_obs=n_critic_obs is not None)
    if n_critic_obs is None:
        n_critic_obs = n_obs
    amp_enabled = args.amp and args.cuda and torch.cuda.is_available()
    amp_device_type = (
        "cuda"
        if args.cuda and torch.cuda.is_available()
        else "mps" if args.cuda and torch.backends.mps.is_available() else "cpu"
    )
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_scaler = amp_enabled and amp_dtype == torch.float16
    scaler = GradScaler(enabled=use_scaler)
    if args.obs_normalization:
        obs_normalizer = EmpiricalNormalization(shape=n_obs, device=device)
        critic_obs_normalizer = EmpiricalNormalization(
            shape=n_critic_obs, device=device
        )
    else:
        obs_normalizer = IdentityWithUpdate()
        critic_obs_normalizer = IdentityWithUpdate()
    if args.reward_normalization:
        reward_normalizer = RewardNormalizer(
            gamma=args.gamma, device=device, g_max=min(abs(args.v_min), abs(args.v_max))
        )
    else:
        reward_normalizer = nn.Identity()
    actor = actor_factory()
    actor_target = deepcopy(actor).requires_grad_(False) if args.actor_kl_coef > 0 else None
    actor_target_tau = args.tau if args.actor_target_tau is None else args.actor_target_tau
    actor_detach = actor_factory()
    from_module(actor).data.to_module(actor_detach)
    policy = actor_detach.get_actions
    qnet = critic_factory()
    qnet_target = critic_factory()
    qnet_target.load_state_dict(qnet.state_dict())
    policy_q = getattr(qnet, "policy_values", qnet)
    if args.two_scale_critic_enabled and isinstance(qnet, Critic):
        policy_q = lambda observations, actions: qnet(observations, actions, mean_only=True)
    log_alpha = nn.Parameter(
        torch.log(torch.tensor(args.initial_alpha, dtype=torch.float32, device=device)),
        requires_grad=args.auto_alpha,
    )
    target_entropy = -n_act if args.target_entropy is None else args.target_entropy
    target_entropy_tensor = torch.tensor(float(target_entropy), dtype=torch.float32, device=device)

    def make_optimizer(name, groups, learning_rate):
        # Each group owns its LR tensor so schedulers never alias initial_lr across groups.
        for group in groups:
            group["lr"] = torch.tensor(learning_rate, device=device)
        return optim.AdamW(
            groups,
            lr=torch.tensor(learning_rate, device=device),
            betas=(getattr(args, f"{name}_beta1"), getattr(args, f"{name}_beta2")),
            eps=getattr(args, f"{name}_eps"),
            fused=device.type == "cuda",
        )

    q_optimizer = make_optimizer(
        "critic", split_decay_parameters(qnet, resolve_weight_decay(args, "critic")), args.critic_learning_rate
    )
    actor_optimizer = make_optimizer(
        "actor", split_decay_parameters(actor, resolve_weight_decay(args, "actor")), args.actor_learning_rate
    )
    # The scalar temperature is never decayed by default: AdamW would pull log_alpha toward 0 (alpha -> 1).
    alpha_optimizer = make_optimizer(
        "alpha",
        [{"params": [log_alpha], "weight_decay": resolve_weight_decay(args, "alpha")}],
        args.critic_learning_rate if args.alpha_lr is None else args.alpha_lr,
    )
    actor_clip = args.max_grad_norm if args.actor_max_grad_norm is None else args.actor_max_grad_norm
    critic_clip = args.max_grad_norm if args.critic_max_grad_norm is None else args.critic_max_grad_norm
    alpha_clip = args.max_grad_norm if args.alpha_max_grad_norm is None else args.alpha_max_grad_norm
    scheduler_rounds = max(1, args.total_rounds - args.warmup_rounds)
    q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        q_optimizer,
        T_max=scheduler_rounds,
        eta_min=torch.tensor(args.critic_learning_rate_end, device=device),
    )
    actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        actor_optimizer,
        T_max=scheduler_rounds,
        eta_min=torch.tensor(args.actor_learning_rate_end, device=device),
    )
    alpha_learning_rate_end = args.alpha_learning_rate_end
    if alpha_learning_rate_end is None:
        alpha_learning_rate_end = args.actor_learning_rate_end
    alpha_scheduler = optim.lr_scheduler.CosineAnnealingLR(
        alpha_optimizer,
        T_max=scheduler_rounds,
        eta_min=torch.tensor(alpha_learning_rate_end, device=device),
    )
    policy_noise = args.policy_noise
    one_step_discount = torch.as_tensor(args.gamma, device=device, dtype=torch.float32)

    def q_evaluate(mean, std):
        z = torch.randn_like(mean).clamp(-3.0, 3.0)
        q_value = mean + z * std
        return (mean, std, q_value)


    def bound_target_q(target_q_sample, q, q_std):
        td_bound = 3 * q_std
        difference = torch.clamp(target_q_sample - q, -td_bound, td_bound)
        return q + difference


    @torch.no_grad()
    def ema_update_tensor(
        prev: torch.Tensor | None,
        x: torch.Tensor,
        tau: float,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cur = x.detach().mean().to(device=device, dtype=dtype)
        if prev is None:
            return cur
        return prev * (1.0 - tau) + tau * cur


    def update_main(data, oldmean_std1, oldmean_std2, raw_rewards=None, oldmean_std1_dn=None, oldmean_std2_dn=None, *, collect_metrics=True, need_scores=False):
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            if envs.asymmetric_obs:
                critic_observations = data["critic_observations"]
                next_critic_observations = data["next"]["critic_observations"]
            else:
                critic_observations = observations
                next_critic_observations = next_observations
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            raw_rewards = rewards if raw_rewards is None else raw_rewards
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            if args.disable_bootstrap:
                bootstrap = (~dones).float()
            else:
                bootstrap = (truncations | ~dones).float()
            effective_n_steps = (
                data["next"]["effective_n_steps"] if args.num_steps > 1 else data["next"].get("effective_n_steps")
            )
            discount = one_step_discount if effective_n_steps is None else args.gamma ** effective_n_steps
            with torch.no_grad():
                next_state_actions, next_log_prob = actor(
                    next_observations, clip=policy_noise
                )
            scale_metrics = {}
            if args.two_scale_critic_enabled:
                with torch.no_grad():
                    target1, target2 = qnet_target(
                        next_critic_observations,
                        next_state_actions.clamp(-1.0, 1.0) if args.critic_clip_actions else next_state_actions,
                    )
                    total1 = target1[0] + target1[2]
                    total2 = target2[0] + target2[2]
                    # CDQ selects both components from the same twin by its total mean.
                    select_first = total1 < total2
                    alpha = log_alpha.exp().detach()
                    bootstrap_discount = bootstrap * discount
                    entropy_cost = alpha * next_log_prob
                critic_actions = actions.clamp(-1.0, 1.0) if args.critic_clip_actions else actions
                current1, current2 = qnet(critic_observations, critic_actions)
                per_weights = data.get("per_weights", None)
                # PAL, filtering and replay feedback consume scores even on silent rounds.
                score_required = (collect_metrics or need_scores or per_weights is not None
                                  or args.critic_pal_enabled or args.critic_td_filter_enabled)
                losses, scores, errors, emas, terms = [], [], [], [], []
                for offset, route, bias, previous1, previous2 in (
                    (0, "ev", args.bias, oldmean_std1, oldmean_std2),
                    (2, "dn", args.two_scale_dense_bias, oldmean_std1_dn, oldmean_std2_dn),
                ):
                    mean1, std1 = current1[offset:offset + 2]
                    mean2, std2 = current2[offset:offset + 2]
                    with torch.no_grad():
                        target_mean1, target_std1 = target1[offset:offset + 2]
                        target_mean2, target_std2 = target2[offset:offset + 2]
                        _, _, sample1 = q_evaluate(target_mean1, target_std1)
                        _, _, sample2 = q_evaluate(target_mean2, target_std2)
                        next_mean = torch.where(select_first, target_mean1, target_mean2) if args.use_cdq else (target_mean1 + target_mean2) * 0.5
                        next_sample = torch.where(select_first, sample1, sample2) if args.use_cdq else (sample1 + sample2) * 0.5
                        route_reward = data["next", "rewards_" + route]
                        entropy = entropy_cost if offset == 0 else 0.0
                        target_mean = route_reward + bootstrap_discount * (next_mean - entropy)
                        target_sample = route_reward + bootstrap_discount * (next_sample - entropy)
                        tau = 1.0 - args.sigma_ema_decay
                        ema1 = ema_update_tensor(previous1, std1, tau, std1.device, std1.dtype)
                        ema2 = ema_update_tensor(previous2, std2, tau, std2.device, std2.dtype)
                        td_first, td_second = target_mean - mean1, target_mean - mean2
                        if score_required:
                            score = (td_first.abs().float() + td_second.abs().float()) / (
                                std1.detach().float() + std2.detach().float() + 2.0 * bias
                            )
                    terms.append((
                        two_scale_gaussian_terms(mean1, std1, td_first, target_sample, ema1, bias),
                        two_scale_gaussian_terms(mean2, std2, td_second, target_sample, ema2, bias),
                    ))
                    if score_required:
                        scores.append(score)
                    if collect_metrics:
                        errors.append((td_first, td_second))
                    emas.append((ema1, ema2))
                    if collect_metrics:
                        scale_metrics.update({
                            "q_" + route + "_mean": ((mean1 + mean2) * 0.5).mean().detach(),
                            "q_" + route + "_std": ((std1 + std2) * 0.5).mean().detach(),
                            "td_norm_" + route: score.mean(),
                        })
                td_scores = torch.maximum(scores[0], scores[1]) if score_required else None
                if collect_metrics:
                    td1, td2 = errors[0][0] + errors[1][0], errors[0][1] + errors[1][1]
                    qf1, qf2 = current1[0] + current1[2], current2[0] + current2[2]
                per_td_errors = td_scores if per_weights is not None else None
                weights, priority_metrics = per_weights, {}
                if args.critic_pal_enabled or args.critic_td_filter_enabled:
                    weights, priority_metrics = _normalize_priority_scores(
                        td_scores, bootstrap, raw_rewards, args, per_weights, collect_metrics
                    )
                # Normalize each route by its detached EMA std so Event and Dense gradients stay balanced across scales.
                for route_terms, (ema1, ema2) in zip(terms, emas):
                    route_scale = (0.5 * (ema1 + ema2)).detach().clamp_min(TWO_SCALE_LOSS_SCALE_FLOOR)
                    losses.append(
                        sum((term if weights is None else term * weights).mean() for term in route_terms)
                        / route_scale
                    )
                qf_loss = losses[0] + args.two_scale_dense_loss_weight * losses[1]
                mean_std1, mean_std2 = emas[0]
                qf1_target_next_value = total1
                scale_metrics.update({
                    "mean_std1_dn": emas[1][0], "mean_std2_dn": emas[1][1],
                    "qf_loss_ev": losses[0].detach(), "qf_loss_dn": losses[1].detach(),
                })
            else:
                with torch.no_grad():
                    (qf1_target_next_value, qf1_target_next_std), (
                        qf2_target_next_value,
                        qf2_target_next_std,
                    ) = qnet_target(
                        next_critic_observations,
                        next_state_actions.clamp(-1.0, 1.0) if args.critic_clip_actions else next_state_actions,
                    )
                    (
                        qf1_target_next_value,
                        qf1_target_next_std,
                        qf1_target_next_value_sample,
                    ) = q_evaluate(qf1_target_next_value, qf1_target_next_std)
                    (
                        qf2_target_next_value,
                        qf2_target_next_std,
                        qf2_target_next_value_sample,
                    ) = q_evaluate(qf2_target_next_value, qf2_target_next_std)
                    if args.use_cdq:
                        qf_target_next_value_sample = torch.where(
                            qf1_target_next_value < qf2_target_next_value,
                            qf1_target_next_value_sample,
                            qf2_target_next_value_sample,
                        )
                        qf_target_next_value = torch.min(
                            qf1_target_next_value, qf2_target_next_value
                        )
                    else:
                        qf_target_next_value = 0.5 * (
                            qf1_target_next_value + qf2_target_next_value
                        )
                        qf_target_next_value_sample = 0.5 * (
                            qf1_target_next_value_sample + qf2_target_next_value_sample
                        )
                critic_actions = actions.clamp(-1.0, 1.0) if args.critic_clip_actions else actions
                (qf1, qf1_std), (qf2, qf2_std) = qnet(critic_observations, critic_actions)
                with torch.no_grad():
                    tau_b = 0.005 if args.sigma_ema_decay == 0.995 else 1.0 - args.sigma_ema_decay
                    mean_std1 = ema_update_tensor(
                        oldmean_std1, qf1_std, tau_b, qf1_std.device, qf1_std.dtype
                    )
                    mean_std2 = ema_update_tensor(
                        oldmean_std2, qf2_std, tau_b, qf2_std.device, qf2_std.dtype
                    )
                    alpha = log_alpha.exp().detach()
                    bootstrap_discount = bootstrap * discount
                    entropy_cost = alpha * next_log_prob
                    target_q = rewards + bootstrap_discount * (qf_target_next_value - entropy_cost)
                    target_q_sample = rewards + bootstrap_discount * (qf_target_next_value_sample - entropy_cost)
                    target_q1_bound = bound_target_q(target_q_sample, qf1, mean_std1)
                    target_q2_bound = bound_target_q(target_q_sample, qf2, mean_std2)
                    qf1_std_detach = torch.clamp(qf1_std, min=0.0).detach()
                    qf2_std_detach = torch.clamp(qf2_std, min=0.0).detach()
                    bias = args.bias
                td1 = (target_q - qf1).detach()
                td2 = (target_q - qf2).detach()
                qf1_terms = (
                    -td1
                    / (torch.pow(qf1_std_detach, 2) + bias)
                    * qf1
                    - (torch.pow(qf1.detach() - target_q1_bound, 2) - qf1_std_detach.pow(2))
                    / (torch.pow(qf1_std_detach, 3) + bias)
                    * qf1_std
                )
                qf2_terms = (
                    -td2
                    / (torch.pow(qf2_std_detach, 2) + bias)
                    * qf2
                    - (torch.pow(qf2.detach() - target_q2_bound, 2) - qf2_std_detach.pow(2))
                    / (torch.pow(qf2_std_detach, 3) + bias)
                    * qf2_std
                )
                per_weights = data.get("per_weights", None)
                per_td_errors = None
                if per_weights is not None:
                    per_td_errors = (td1.float().abs() + td2.float().abs()) * 0.5
                norm_w, priority_metrics, td_scores = compute_critic_priority_weights(
                    td1, td2, qf1_std_detach, qf2_std_detach, bootstrap, raw_rewards, args, per_weights, return_scores=True,
                    collect_metrics=collect_metrics,
                )
                if norm_w is not None:
                    qf1_terms = qf1_terms * norm_w
                    qf2_terms = qf2_terms * norm_w
                elif per_weights is not None:
                    qf1_terms = qf1_terms * per_weights
                    qf2_terms = qf2_terms * per_weights
                qf1_loss = (torch.pow(mean_std1, 2) + bias) * qf1_terms.mean()
                qf2_loss = (torch.pow(mean_std2, 2) + bias) * qf2_terms.mean()
                qf_loss = qf1_loss + qf2_loss
        q_optimizer.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(qf_loss).backward()
            scaler.unscale_(q_optimizer)
        else:
            qf_loss.backward()
        if args.use_grad_norm_clipping:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                qnet.parameters(),
                max_norm=critic_clip if critic_clip > 0 else float("inf"),
            )
        else:
            critic_grad_norm = torch.tensor(0.0, device=device)
        if use_scaler:
            scaler.step(q_optimizer)
            scaler.update()
        else:
            q_optimizer.step()
        if not collect_metrics:
            state = {"mean_std1": mean_std1, "mean_std2": mean_std2}
            if args.two_scale_critic_enabled:
                state.update(mean_std1_dn=emas[1][0], mean_std2_dn=emas[1][1])
            return state, per_td_errors, td_scores if need_scores else None
        return {
            "critic_grad_norm": critic_grad_norm.detach(),
            "qf_loss": qf_loss.detach(),
            "qf_max": qf1_target_next_value.max().detach(),
            "qf_min": qf1_target_next_value.min().detach(),
            "qf": qf1_target_next_value.mean().detach(),
            "mean_std1": mean_std1.detach(),
            "mean_std2": mean_std2.detach(),
            **priority_metrics,
            **scale_metrics,
        }, per_td_errors, (
            bootstrap, bootstrap_discount, alpha, next_log_prob, entropy_cost, td_scores,
            td1, td2, qf1.detach(), qf2.detach(),
        )


    def update_pol(data, *, update_actor, update_alpha, log_actor=False, collect_metrics=True):
        saturation = {} if log_actor else None
        with autocast(
            device_type=amp_device_type, dtype=amp_dtype, enabled=amp_enabled
        ):
            critic_observations = (
                data["critic_observations"]
                if envs.asymmetric_obs
                else data["observations"]
            )
            bc_enabled = update_actor and "is_demo" in data and args.demo_bc_weight > 0
            if bc_enabled or (update_actor and actor_target is not None):
                new_actions, new_log_prob, distribution = actor(
                    data["observations"], saturation=saturation, return_distribution=True
                )
            elif log_actor:
                new_actions, new_log_prob = actor(data["observations"], saturation=saturation)
            elif update_actor:
                new_actions, new_log_prob = actor(data["observations"])
            else:
                with torch.no_grad():
                    new_actions, new_log_prob = actor(data["observations"])
            if update_actor:
                # 前向使用环境动作，反向保留采样动作的梯度。
                critic_actions = (
                    new_actions + (new_actions.clamp(-1.0, 1.0) - new_actions).detach()
                    if args.critic_clip_actions else new_actions
                )
                (qf1_value, _), (qf2_value, _) = policy_q(critic_observations, critic_actions)
                if args.use_cdq:
                    qf_value = torch.minimum(qf1_value, qf2_value)
                else:
                    qf_value = (qf1_value + qf2_value) / 2.0
                if args.actor_q_norm_mode in (None, "none"):
                    actor_loss = (-qf_value + log_alpha.exp().detach() * new_log_prob).mean()
                    if log_actor:
                        saturation["actor_q_scale"] = qf_value.new_ones((), dtype=torch.float32)
                else:
                    q_scale = actor_q_scale(qf_value, args.actor_q_norm_mode, args.actor_q_norm_min_scale)
                    actor_loss = (-qf_value / q_scale + log_alpha.exp().detach() * new_log_prob).mean()
                    if log_actor:
                        saturation["actor_q_scale"] = q_scale
                if actor_target is not None:
                    with torch.no_grad():
                        target_mean, target_std = actor_target.distribution_parameters(data["observations"])
                    actor_kl = actor_target_kl(distribution, target_mean, target_std)
                    actor_kl_loss = args.actor_kl_coef * actor_kl
                    actor_loss = actor_loss + actor_kl_loss
                    if log_actor:
                        saturation["actor_target_kl"] = actor_kl.detach()
                        saturation["actor_target_kl_loss"] = actor_kl_loss.detach()
                demo_metrics = {}
                if "is_demo" in data and (log_actor or bc_enabled):
                    demo_mask = data["is_demo"]
                    gate = demo_mask
                    if log_actor or args.demo_bc_q_filter:
                        with torch.no_grad():
                            (demo_q1, _), (demo_q2, _) = policy_q(critic_observations, data["actions"])
                            demo_q = torch.minimum(demo_q1, demo_q2) if args.use_cdq else (demo_q1 + demo_q2) / 2
                            if args.demo_bc_q_filter:
                                gate = demo_mask & (demo_q > qf_value)
                    if log_actor:
                        demo_count = demo_mask.sum().clamp_min(1)
                        demo_metrics = {
                            "demo/ratio": demo_mask.float().mean(),
                            "demo/q_mean": demo_q.masked_fill(~demo_mask, 0).sum() / demo_count,
                            "online/q_mean": demo_q.masked_fill(demo_mask, 0).sum() / (~demo_mask).sum().clamp_min(1),
                            "demo/q_filter_rate": gate.sum() / demo_count,
                            "demo/bc_loss": torch.zeros((), device=device),
                        }
                    if bc_enabled:
                        bc_loss = demo_bc_loss(
                            actor, data["observations"], data["actions"], demo_mask, gate,
                            args.demo_bc_loss_type, distribution,
                        )
                        actor_loss = actor_loss + args.demo_bc_weight * bc_loss
                        if log_actor:
                            demo_metrics["demo/bc_loss"] = bc_loss.detach()
            if update_alpha:
                alpha_loss = -log_alpha * (new_log_prob.detach() + target_entropy_tensor).mean()
            total_loss = actor_loss + alpha_loss if update_actor and update_alpha else (
                actor_loss if update_actor else alpha_loss
            )
            if collect_metrics:
                entropy = -new_log_prob.detach().mean()
        if log_actor:
            dq_da, = torch.autograd.grad(qf_value.float().mean(), new_actions, retain_graph=True)
            dq_da_detached = dq_da.detach().float()
            saturation["dq_da_norm"] = dq_da_detached.norm()
            if dq_da_detached.shape[-1] == 2:
                dq_da_per_sample = dq_da_detached * new_actions.shape[0]
                saturation["dq_da_long_abs_mean"], saturation["dq_da_lat_abs_mean"] = (
                    dq_da_per_sample.abs().mean(dim=0).unbind()
                )
        actor_optimizer.zero_grad(set_to_none=True)
        alpha_optimizer.zero_grad(set_to_none=True)
        if use_scaler:
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()
        if log_actor:
            if use_scaler:
                scaler.unscale_(actor_optimizer)
            mu_output = tuple(getattr(actor, "head", actor).fc_mu[-1].parameters())
            mu_output_before = tuple(parameter.detach().clone() for parameter in mu_output)
            saturation["mu_output_grad_norm"] = torch.cat(
                [parameter.grad.detach().float().flatten() for parameter in mu_output]
            ).norm()
        metrics = {"entropy": entropy, **(saturation or {})} if collect_metrics else {}
        if update_actor:
            if use_scaler and not log_actor:
                scaler.unscale_(actor_optimizer)
            actor_grad_norm = (
                torch.nn.utils.clip_grad_norm_(actor.parameters(), actor_clip if actor_clip > 0 else float("inf"))
                if args.use_grad_norm_clipping else torch.tensor(0.0, device=device)
            )
            if use_scaler:
                scaler.step(actor_optimizer)
            else:
                actor_optimizer.step()
            if collect_metrics:
                metrics.update(actor_grad_norm=actor_grad_norm.detach(), actor_loss=actor_loss.detach(), **demo_metrics)
        if update_alpha:
            if use_scaler:
                scaler.unscale_(alpha_optimizer)
            alpha_grad_norm = (
                torch.nn.utils.clip_grad_norm_([log_alpha], alpha_clip if alpha_clip > 0 else float("inf"))
                if args.use_grad_norm_clipping else torch.tensor(0.0, device=device)
            )
            if use_scaler:
                scaler.step(alpha_optimizer)
            else:
                alpha_optimizer.step()
            with torch.no_grad():
                log_alpha.clamp_(LOG_ALPHA_MIN, LOG_ALPHA_MAX)
            if collect_metrics:
                metrics.update(alpha_grad_norm=alpha_grad_norm.detach(), alpha_loss=alpha_loss.detach())
        if log_actor:
            metrics["mu_output_update_norm"] = torch.cat([
                (parameter.detach() - before).float().flatten()
                for parameter, before in zip(mu_output, mu_output_before)
            ]).norm()
        if use_scaler:
            scaler.update()
        return metrics

    # Checkpoints load in place, so the parameter lists stay valid across resume.
    critic_pair = (list(qnet.parameters()), list(qnet_target.parameters()))
    if actor_target is not None:
        actor_pair = (list(actor.parameters()), list(actor_target.parameters()))

    @torch.no_grad()
    def soft_update(src_ps, tgt_ps, tau: float):
        torch._foreach_mul_(tgt_ps, 1.0 - tau)
        torch._foreach_add_(tgt_ps, src_ps, alpha=tau)

    # Keep the action tensor visible to autograd on the sampled diagnostic update.
    update_pol_diagnostics = update_pol
    if args.compile:
        compile_mode = args.compile_mode
        update_main = torch.compile(update_main, mode=compile_mode)
        update_pol = torch.compile(update_pol, mode=compile_mode)
        policy = torch.compile(policy, mode=None)
        normalize_obs = torch.compile(obs_normalizer.forward, mode=None) if args.obs_normalization else obs_normalizer.forward
        normalize_critic_obs = (torch.compile(critic_obs_normalizer.forward, mode=None)
                                if args.obs_normalization else critic_obs_normalizer.forward)
        if args.reward_normalization:
            update_stats = torch.compile(reward_normalizer.update_stats, mode=None)
            normalize_reward = torch.compile(reward_normalizer.forward, mode=None)
        else:
            normalize_reward = reward_normalizer.forward
    else:
        normalize_obs = obs_normalizer.forward
        normalize_critic_obs = critic_obs_normalizer.forward
        if args.reward_normalization:
            update_stats = reward_normalizer.update_stats
        normalize_reward = reward_normalizer.forward

    meanstd = TensorDict({"mean_std1": None, "mean_std2": None})
    if args.two_scale_critic_enabled:
        meanstd.update({"mean_std1_dn": None, "mean_std2_dn": None})

    def update_schedule(global_step, update_index, critic_step):
        if args.num_updates > 1:
            legacy_actor_due = update_index % args.policy_frequency == 1
        else:
            legacy_actor_due = global_step % args.policy_frequency == 0
        actor_interval = args.actor_update_interval
        alpha_interval = args.alpha_update_interval
        if args.utd is not None:
            actor_interval = actor_interval or args.policy_frequency
            alpha_interval = alpha_interval or args.policy_frequency
        actor_due = critic_step % actor_interval == 0 if actor_interval else legacy_actor_due
        alpha_due = critic_step % alpha_interval == 0 if alpha_interval else legacy_actor_due
        return actor_due, args.auto_alpha and alpha_due, critic_step % args.target_update_interval == 0

    def update(
        data, global_step, update_index, logs_dict=None, *, priority_feedback=None, log_target=False,
        log_actor=False, critic_step=None, schedule=None, agent_steps=None,
        actor_observations=None, td_feedback=None, collect_metrics=True,
    ):
        # update_index is zero-based within the current num_updates block.
        collect_metrics = collect_metrics or log_target or log_actor
        if collect_metrics and logs_dict is None:
            logs_dict = TensorDict()
        if args.obs_normalization:
            data["observations"] = normalize_obs(data["observations"])
            data["next"]["observations"] = normalize_obs(
                data["next"]["observations"]
            )
            if envs.asymmetric_obs:
                data["critic_observations"] = normalize_critic_obs(
                    data["critic_observations"]
                )
                data["next"]["critic_observations"] = normalize_critic_obs(
                    data["next"]["critic_observations"]
                )
        raw_rewards = data["next"]["rewards"]
        if args.reward_normalization or args.reward_scale != 1.0:
            keys = ("rewards", "rewards_ev", "rewards_dn") if args.two_scale_critic_enabled else ("rewards",)
            for key in keys:
                reward = data["next", key]
                if args.reward_normalization:
                    reward = normalize_reward(reward)
                data["next", key] = reward if args.reward_scale == 1.0 else reward * args.reward_scale
        if args.two_scale_critic_enabled:
            critic_logs, per_td_errors, target = update_main(
                data, meanstd["mean_std1"], meanstd["mean_std2"], raw_rewards,
                meanstd["mean_std1_dn"], meanstd["mean_std2_dn"],
                collect_metrics=collect_metrics, need_scores=td_feedback is not None,
            )
            for name in ("mean_std1_dn", "mean_std2_dn"):
                meanstd[name] = critic_logs[name].clone()
        else:
            critic_logs, per_td_errors, target = update_main(
                data, meanstd["mean_std1"], meanstd["mean_std2"], raw_rewards,
                collect_metrics=collect_metrics, need_scores=td_feedback is not None,
            )
        if td_feedback is not None:
            td_feedback(target[5] if collect_metrics else target)
        # Clone outside torch.compile so CUDAGraphs (reduce-overhead) never alias state across steps.
        meanstd["mean_std1"] = critic_logs["mean_std1"].clone()
        meanstd["mean_std2"] = critic_logs["mean_std2"].clone()
        if collect_metrics:
            logs_dict.update(critic_logs)
            if "is_demo" in data:
                logs_dict["demo/ratio"] = data["is_demo"].float().mean()
        if priority_feedback is not None:
            priority_feedback(data, per_td_errors)
        if args.target_entropy_end is not None:
            elapsed_steps = (global_step + 1) * args.num_envs if agent_steps is None else agent_steps
            target_entropy_tensor.fill_(args.current_target_entropy(target_entropy, elapsed_steps))
        if log_target:
            (
                bootstrap, bootstrap_discount, alpha, next_log_prob, entropy_cost, td_scores,
                td1, td2, qf1_detached, qf2_detached,
            ) = target
            if td_scores is not None:
                logs_dict["critic_td_norm_p95"] = torch.quantile(td_scores, 0.95).detach()
            logs_dict["q_signed_td_mean"] = 0.5 * (td1.float().mean() + td2.float().mean())
            logs_dict["q_twin_diff_mean"] = (qf1_detached.float() - qf2_detached.float()).abs().mean()
            logs_dict["target_entropy"] = target_entropy_tensor.detach().clone()
            no_bootstrap = ~bootstrap.bool()
            bootstrap_count = bootstrap.sum()
            count = bootstrap_count.clamp_min(1)
            entropy_term = -bootstrap_discount * entropy_cost
            logs_dict.update({
                "alpha": alpha,
                "log_alpha": log_alpha.detach(),
                "bootstrap_fraction": bootstrap_count / bootstrap.numel(),
                "target_log_prob": next_log_prob.masked_fill(no_bootstrap, 0).sum() / count,
                "target_entropy_term": entropy_term.sum() / count,
                "target_entropy_term_abs": entropy_term.abs().sum() / count,
                "target_reward_abs": data["next"]["rewards"].abs().masked_fill(no_bootstrap, 0).sum() / count,
            })
        del target
        if schedule is None:
            schedule = update_schedule(global_step, update_index, update_index + 1 if critic_step is None else critic_step)
        actor_due, alpha_due, target_due = schedule
        if actor_due or alpha_due:
            diagnostics = log_actor and actor_due
            policy_update = update_pol_diagnostics if diagnostics else update_pol
            policy_data = data if actor_observations is None else {"observations": normalize_obs(actor_observations)}
            policy_logs = policy_update(
                policy_data, update_actor=actor_due, update_alpha=alpha_due, log_actor=diagnostics,
                collect_metrics=collect_metrics,
            )
            if collect_metrics:
                logs_dict.update(policy_logs)
        if actor_due and actor_target is not None:
            soft_update(*actor_pair, actor_target_tau)
        if target_due:
            soft_update(*critic_pair, args.tau)
        return logs_dict

    warm_start_schedulers = False

    def align_schedulers(completed_rounds):
        nonlocal warm_start_schedulers
        warm_start_schedulers = True
        for scheduler in (actor_scheduler, q_scheduler, alpha_scheduler):
            epoch = min(completed_rounds, scheduler.T_max)
            cosine = (1 + math.cos(math.pi * epoch / scheduler.T_max)) / 2
            # Preserve optimizer LR tensor identity for CUDA graph capture.
            for group, base_lr in zip(scheduler.optimizer.param_groups, scheduler.base_lrs):
                group["lr"].copy_(scheduler.eta_min + (base_lr - scheduler.eta_min) * cosine)
            scheduler.last_epoch = epoch
            scheduler._step_count = epoch + 1
            scheduler._last_lr = [group["lr"].clone() for group in scheduler.optimizer.param_groups]

    def step_schedulers(*, critic=True, actor=True, alpha=True):
        for scheduler, enabled in (
            (actor_scheduler, actor), (q_scheduler, critic),
            (alpha_scheduler, alpha and args.auto_alpha),
        ):
            if enabled and (not warm_start_schedulers or scheduler.last_epoch < scheduler.T_max):
                scheduler.step()

    return SimpleNamespace(
        args=args,
        device=device,
        asymmetric_obs=envs.asymmetric_obs,
        actor=actor,
        actor_detach=actor_detach,
        actor_target=actor_target,
        qnet=qnet,
        qnet_target=qnet_target,
        log_alpha=log_alpha,
        target_entropy=target_entropy,
        target_entropy_tensor=target_entropy_tensor,
        obs_normalizer=obs_normalizer,
        critic_obs_normalizer=critic_obs_normalizer,
        reward_normalizer=reward_normalizer,
        q_optimizer=q_optimizer,
        actor_optimizer=actor_optimizer,
        alpha_optimizer=alpha_optimizer,
        q_scheduler=q_scheduler,
        actor_scheduler=actor_scheduler,
        alpha_scheduler=alpha_scheduler,
        scaler=scaler,
        amp_enabled=amp_enabled,
        amp_device_type=amp_device_type,
        amp_dtype=amp_dtype,
        meanstd=meanstd,
        policy=policy,
        normalize_obs=normalize_obs,
        normalize_critic_obs=normalize_critic_obs,
        normalize_reward=normalize_reward,
        update_stats=update_stats if args.reward_normalization else None,
        update=update,
        update_schedule=update_schedule,
        align_schedulers=align_schedulers,
        step_schedulers=step_schedulers,
    )
