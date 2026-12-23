"""PPO training and benchmarks: python -m opengigaflow.rl train | eval <benchmark> [overrides]; DDP via torchrun."""

import contextlib
import copy
import json
import math
import warnings

import pandas as pd


warnings.filterwarnings("error", category=RuntimeWarning)

import os
import sys
import traceback
import glob
import time
import random
import shutil
import subprocess
from datetime import datetime
from threading import Thread
from collections import defaultdict, deque
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

import numpy as np
import psutil

import torch
import torch.distributed
from torch.distributed.elastic.multiprocessing.errors import record

import opengigaflow
from opengigaflow.ocean import torch as drive_torch
from opengigaflow.ocean.cosim import arch as drive_arch
from opengigaflow.ocean.drive.drive import Drive
from opengigaflow.ocean.evaluation_utils import evaluation_utils as drive_benchmark
from opengigaflow.ocean.evaluation_utils import eval_replay as drive_eval_replay
from opengigaflow.ocean.evaluation_utils import eval_wandb_report as drive_eval_report
import opengigaflow.utils
import opengigaflow.vector
import opengigaflow.pytorch
from opengigaflow.pytorch import clean_policy_state_dict
from opengigaflow.config_schema import (
    MAX_C_SEED,
    normalize_opengigaflow_config,
    validate_opengigaflow_config,
    validate_opengigaflow_resources,
)


try:
    from opengigaflow import _C
except ImportError:
    raise ImportError(
        "Failed to import C/CUDA advantage kernel. If you have non-default PyTorch, try installing with --no-build-isolation"
    )

import rich
import rich.traceback
from rich.table import Table
from rich.console import Console
from tqdm import tqdm

rich.traceback.install(show_locals=False)

import signal  # Aggressively exit on ctrl+c

signal.signal(signal.SIGINT, lambda sig, frame: os._exit(0))

from torch.utils.cpp_extension import CUDA_HOME, ROCM_HOME  # noqa: E402

# assumes the op was built with its CUDA kernel whenever torch finds a CUDA / HIP toolkit at import (as setup.py does)
ADVANTAGE_CUDA = bool(CUDA_HOME or ROCM_HOME)
TRAINER_STATE_VERSION = 2
FASTDSAC_TRAINER_STATE_VERSION = 3
HIDDEN_DASHBOARD_METRICS = {
    "comfort_score",
    "driving_direction_score",
    "making_progress_rate",
    "multi_lane_score",
    "multi_lane_time",
    "speed_limit_compliance",
}
# sums over one logging window: their size follows the logging cadence, so they are not charted
UNCHARTED_WINDOW_SUM_METRICS = {"n", "total_distance_travelled", "total_infractions"}
FLOPS_PER_TFLOP = 1e12
ENV_NAME = "opengigaflow"
LOG_INTERVAL_SECONDS = 0.25
FASTDSAC_LOG_INTERVAL_SECONDS = 2.0
MAX_DASHBOARD_USER_STATS = 30
LABEL_COLOR = "[cyan]"
UNIT_COLOR = "[dim default]"
TITLE_COLOR = "[bright_cyan]"
VALUE_COLOR = "[default]"
# env settings a train-mode load_model_path run takes from the checkpoint's config.yaml with the network
FINE_TUNE_ENV_KEYS = {
    "goal_source",
    "goal_regen_mode",
    "num_goals",
    "min_goal_spacing",
    "max_goal_spacing",
    "reward_conditioning",
    "reward_randomization",
    "obs_slots_boundary_n",
    "obs_slots_lane_n",
    "obs_boundary_stride",
    "obs_lane_stride",
    "obs_stride_merge_segments",
    "obs_dropout_boundary",
    "obs_dropout_lane",
    "obs_slots_partners_n",
    "obs_slots_traffic_controls_n",
    "obs_traffic_light_yellow_remaining",
    "traffic_lights_enabled",
    "stop_signs_enabled",
}


def torch_device(device):
    if isinstance(device, int):
        return torch.device("cuda", device) if torch.cuda.is_available() else torch.device("cpu")
    return device


def is_cuda_device(device):
    if isinstance(device, int):
        return torch.cuda.is_available()
    device = torch.device(device)
    return device.type == "cuda"


def base_policy(policy):
    return policy.module if hasattr(policy, "module") else policy


def logits_to_float(logits):
    if isinstance(logits, torch.distributions.Normal):
        return torch.distributions.Normal(logits.loc.float(), logits.scale.float())
    return logits.float()


def accumulate_training_infos(metric_sums, infos):
    for info in infos:
        weight = float(info.get(opengigaflow.utils.EPISODE_COUNT_KEY, 1.0)) if isinstance(info, dict) else 1.0
        for key, value in opengigaflow.unroll_nested_dict(info):
            opengigaflow.utils.accumulate_environment_metric(metric_sums, key, value, weight)


def normalize_training_rewards(rewards):
    return torch.sign(rewards) * torch.log1p(torch.abs(rewards))


class TrainingDashboard:
    progress_label = "Epoch"
    performance_rows = (
        ("Evaluate", "eval"),
        ("  Forward", "eval_forward"),
        ("  Env", "env"),
        ("  Copy", "eval_copy"),
        ("  Misc", "eval_misc"),
        ("Train", "train"),
        ("  Forward", "train_forward"),
        ("  Learn", "learn"),
        ("  Copy", "train_copy"),
        ("  Misc", "train_misc"),
    )

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0

        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    def print_dashboard(self, clear=False):
        config = self.config
        sps = dist_sum(self.sps, config["device"])
        agent_steps = dist_sum(self.global_step, config["device"])
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return

        profile = self.profile
        console = Console()
        dashboard = Table(box=rich.box.ROUNDED, expand=True, show_header=False, border_style="bright_cyan")
        table = Table(box=None, expand=True, show_header=False)
        dashboard.add_row(table)

        table.add_column(justify="left", width=30)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=12)
        table.add_column(justify="center", width=13)
        table.add_column(justify="right", width=13)

        table.add_row(
            f"{TITLE_COLOR}OpenGigaFlow",
            f"{LABEL_COLOR}CPU: {VALUE_COLOR}{np.mean(self.utilization.cpu_util):.1f}{UNIT_COLOR}%",
            f"{LABEL_COLOR}GPU: {VALUE_COLOR}{np.mean(self.utilization.gpu_util):.1f}{UNIT_COLOR}%",
            f"{LABEL_COLOR}DRAM: {VALUE_COLOR}{np.mean(self.utilization.cpu_mem):.1f}{UNIT_COLOR}%",
            f"{LABEL_COLOR}VRAM: {VALUE_COLOR}{np.mean(self.utilization.gpu_mem):.1f}{UNIT_COLOR}%",
        )

        summary = Table(box=None, expand=True)
        remaining = f"{VALUE_COLOR}A hair past a freckle{UNIT_COLOR}"
        if sps != 0:
            # total_timesteps is this rank's share; agent_steps and sps are summed over the ranks
            world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            remaining = duration((config["total_timesteps"] * world_size - agent_steps) / sps)

        summary.add_column(f"{LABEL_COLOR}Summary", justify="left", vertical="top", width=10)
        summary.add_column(f"{LABEL_COLOR}Value", justify="right", vertical="top", width=14)
        summary.add_row(f"{VALUE_COLOR}Env", f"{VALUE_COLOR}{config['env']}")
        summary.add_row(f"{VALUE_COLOR}Params", abbreviate(self.model_size))
        summary.add_row(f"{VALUE_COLOR}Steps", abbreviate(agent_steps))
        summary.add_row(f"{VALUE_COLOR}SPS", abbreviate(sps))
        if getattr(self, "mfu", None) is not None:
            summary.add_row(f"{VALUE_COLOR}MFU", f"{VALUE_COLOR}{self.mfu:.2f}%")
        summary.add_row(f"{VALUE_COLOR}{self.progress_label}", f"{VALUE_COLOR}{self.epoch}")
        summary.add_row(f"{VALUE_COLOR}Uptime", duration(self.uptime))
        summary.add_row(f"{VALUE_COLOR}Remaining", remaining)

        delta = profile.eval["buffer"] + profile.train["buffer"]
        performance = Table(box=None, expand=True, show_header=False)
        performance.add_column(f"{LABEL_COLOR}Performance", justify="left", width=10)
        performance.add_column(f"{LABEL_COLOR}Time", justify="right", width=8)
        performance.add_column(f"{LABEL_COLOR}%", justify="right", width=4)
        for label, key in self.performance_rows:
            color = VALUE_COLOR if label.startswith(" ") else TITLE_COLOR
            performance.add_row(*fmt_perf(label, color, delta, getattr(profile, key)))

        losses_table = Table(box=None, expand=True)
        losses_table.add_column(f"{LABEL_COLOR}Losses", justify="left", width=16)
        losses_table.add_column(f"{LABEL_COLOR}Value", justify="right", width=8)
        for metric, value in self.losses.items():
            losses_table.add_row(f"{VALUE_COLOR}{metric}", f"{VALUE_COLOR}{value:.3f}")

        monitor = Table(box=None, expand=True, pad_edge=False)
        monitor.add_row(summary, performance, losses_table)
        dashboard.add_row(monitor)

        table = Table(box=None, expand=True, pad_edge=False)
        dashboard.add_row(table)
        left = Table(box=None, expand=True)
        right = Table(box=None, expand=True)
        table.add_row(left, right)
        for user_stats_table in (left, right):
            user_stats_table.add_column(f"{LABEL_COLOR}User Stats", justify="left", width=20)
            user_stats_table.add_column(f"{LABEL_COLOR}Value", justify="right", width=10)

        if self.stats:
            self.last_stats = self.stats

        shown_count = 0
        for metric, value in (self.stats or self.last_stats).items():
            if metric in HIDDEN_DASHBOARD_METRICS or not math.isfinite(value):
                continue
            stats_half = left if shown_count % 2 == 0 else right
            stats_half.add_row(f"{VALUE_COLOR}{metric}", f"{VALUE_COLOR}{value:.3f}")
            shown_count += 1
            if shown_count == MAX_DASHBOARD_USER_STATS:
                break

        if clear:
            console.clear()

        with console.capture() as capture:
            console.print(dashboard)

        print("\033[0;0H" + capture.get())



class PPOTrainer(TrainingDashboard):
    def __init__(self, config, vecenv, policy, logger=None):
        allow_tf32 = config["tf32"]
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.deterministic = config["torch_deterministic"]
        torch.backends.cudnn.benchmark = not config["torch_deterministic"]
        torch.use_deterministic_algorithms(config["torch_deterministic"], warn_only=True)

        seed = config["seed"]
        # Decorrelate reset streams across DDP ranks
        if seed is not None and torch.distributed.is_initialized():
            seed = seed * torch.distributed.get_world_size() + torch.distributed.get_rank()

        vecenv.async_reset(seed)

        obs_space = vecenv.single_observation_space
        # Custom policy attributes live on the base module, not the DDP/compile wrapper.
        unwrapped_policy = base_policy(policy)
        if not unwrapped_policy.is_continuous:
            action_shape = ()
            action_dtype = torch.int32
        else:
            action_shape = vecenv.single_action_space.shape
            action_dtype = opengigaflow.pytorch.numpy_to_torch_dtype_dict[vecenv.single_action_space.dtype]
        total_agents = vecenv.num_agents
        self.total_agents = total_agents

        if config["batch_size"] == "auto":
            config["batch_size"] = total_agents * config["bptt_horizon"]
        elif config["bptt_horizon"] == "auto":
            config["bptt_horizon"] = config["batch_size"] // total_agents

        batch_size = config["batch_size"]
        horizon = config["bptt_horizon"]
        segments = batch_size // horizon
        self.segments = segments

        device = config["device"]
        precision = config["precision"]
        use_cuda = is_cuda_device(device)
        if precision == "bfloat16" and use_cuda and not torch.cuda.is_bf16_supported():
            raise opengigaflow.APIUsageError("bfloat16 precision requires a CUDA device with bf16 support")
        fp32_heads = getattr(unwrapped_policy, "fp32_heads", False)
        if precision == "bfloat16" and not allow_tf32 and not fp32_heads:
            raise opengigaflow.APIUsageError(
                "train.tf32=False with train.precision=bfloat16 requires policy.fp32_heads=true"
            )

        obs_dtype = getattr(torch, config["rollout_dtype"])
        compress_observations = config["rollout_dtype"] != "float32"
        transport_dtype = getattr(vecenv, "observation_transport_dtype", obs_space.dtype)
        if transport_dtype != obs_space.dtype and not compress_observations:
            raise opengigaflow.APIUsageError(
                f"Observations arrive as {transport_dtype}; this needs train.rollout_dtype={transport_dtype}"
            )

        self.observations = torch.zeros(
            segments,
            horizon,
            *obs_space.shape,
            dtype=obs_dtype,
            device=device,
        )
        self.actions = torch.zeros(
            segments,
            horizon,
            *action_shape,
            device=device,
            dtype=action_dtype,
        )
        self.values = torch.zeros(segments, horizon, device=device)
        self.logprobs = torch.zeros(segments, horizon, device=device)
        self.rewards = torch.zeros(segments, horizon, device=device)
        self.terminals = torch.zeros(segments, horizon, device=device, dtype=torch.bool)
        self.masks = torch.zeros(segments, horizon, device=device, dtype=torch.bool)
        self.ep_lengths = torch.zeros(total_agents, dtype=torch.int32)
        self.ep_indices = torch.arange(total_agents, dtype=torch.int32)
        self.free_idx = total_agents

        minibatch_size = config["minibatch_size"]
        max_minibatch_size = config["max_minibatch_size"]
        self.minibatch_size = min(minibatch_size, max_minibatch_size)
        self.accumulate_minibatches = max(1, minibatch_size // max_minibatch_size)

        self.bc_anchor = None
        if config.get("bc_anchor", {}).get("enabled", False):
            from opengigaflow.bc_anchor import DriveDiscreteBCAnchor

            if unwrapped_policy.is_continuous:
                raise ValueError("BC anchor requires discrete PPO")
            self.bc_anchor = DriveDiscreteBCAnchor.load(
                config["bc_anchor"]["checkpoint_path"], unwrapped_policy, obs_space.shape[0], device
            )
        self.uncompiled_policy = unwrapped_policy
        self.policy = policy
        if config["compile"]:
            compile_kwargs = {
                "mode": config["compile_mode"],
                "fullgraph": config["compile_fullgraph"],
            }
            self.policy = torch.compile(policy, **compile_kwargs)
            self.policy.forward_eval = torch.compile(self.uncompiled_policy.forward_eval, **compile_kwargs)
            opengigaflow.pytorch.sample_logits = torch.compile(opengigaflow.pytorch.sample_logits, **compile_kwargs)

        optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=config["learning_rate"],
            betas=(config["adam_beta1"], config["adam_beta2"]),
            eps=config["adam_eps"],
            weight_decay=config["adam_weight_decay"],
        )
        self.optimizer = optimizer

        critic_params = [param for name, param in self.policy.named_parameters() if "critic" in name]
        critic_param_ids = {id(param) for param in critic_params}
        actor_params = [param for param in self.policy.parameters() if id(param) not in critic_param_ids]
        self.separate_grad_clip = bool(config["separate_grad_clip"] and critic_params and actor_params)
        self.actor_params = actor_params
        self.critic_params = critic_params

        self.logger = logger
        if logger is None:
            self.logger = NoLogger(config)

        self.forward_flops_per_transition, self.update_flops_per_transition = (
            unwrapped_policy.matmul_flops_per_transition()
        )
        self.peak_flops_per_second = None
        if use_cuda:
            from opengigaflow.tensor_core_peak import measure_tensor_core_peak_flops_per_second

            self.peak_flops_per_second = measure_tensor_core_peak_flops_per_second(device)
            distributed = torch.distributed.is_initialized()
            rank = torch.distributed.get_rank() if distributed else 0
            world_size = torch.distributed.get_world_size() if distributed else 1
            peak_tflops = self.peak_flops_per_second / FLOPS_PER_TFLOP
            gpu_name = torch.cuda.get_device_name(device)
            print(f"rank {rank}: {gpu_name} tensor-core peak {peak_tflops:.1f} TFLOP/s (bf16, fp32 accumulation)")
            self.logger.log_config({"peak_tensor_core_tflops": dist_sum(peak_tflops, device) / world_size})
        self.rollout_seconds = 0.0
        self.update_seconds = 0.0
        self.trained_transition_count = 0

        epochs = max(1, (config["total_timesteps"] + config["batch_size"] - 1) // config["batch_size"])
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        self.amp_context = contextlib.nullcontext()
        if use_cuda and precision == "bfloat16":
            self.amp_context = torch.amp.autocast(device_type="cuda", dtype=getattr(torch, precision))

        self.config = config
        self.vecenv = vecenv
        # Workers already exist; registration belongs to this rank's CUDA context.
        if use_cuda and hasattr(vecenv, "pin_observations"):
            with torch.cuda.device(device):
                vecenv.pin_observations()
        self.epoch = 0
        self.global_step = 0
        self.snapshot_interval_steps = config.get("snapshot_interval_steps")
        self.last_snapshot_bucket = 0
        self.last_log_step = 0
        self.last_log_time = time.time()
        self.start_time = time.time()
        self.utilization = Utilization()
        self.profile = Profile()
        self.stats = {}
        self.env_metric_sums = {}
        self.last_stats = {}
        self.losses = {}
        self.best_score = -float("inf")
        self.ema_max = 0.0

        self.model_size = sum(p.numel() for p in policy.parameters() if p.requires_grad)
        self.print_dashboard(clear=True)

    def load_training_state(self, path, state=None):
        if state is None:
            state = torch.load(path, map_location="cpu", weights_only=False)
        if state.get("state_version") != TRAINER_STATE_VERSION:
            raise ValueError(f"{path} is not a state_version {TRAINER_STATE_VERSION} trainer state")
        for key in ("total_timesteps", "batch_size", "anneal_lr"):
            if key in state and state[key] != self.config[key]:
                raise opengigaflow.APIUsageError(f"PPO resume requires the saved train.{key}={state[key]}")
        self.uncompiled_policy.load_state_dict(clean_policy_state_dict(state["policy_state_dict"]))
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.epoch = state["epoch"]
        self.global_step = state["global_step"]
        if self.snapshot_interval_steps:
            self.last_snapshot_bucket = self.global_step // self.snapshot_interval_steps
            if state.get("snapshot_interval_steps") == self.snapshot_interval_steps:
                self.last_snapshot_bucket = state.get("last_snapshot_bucket", self.last_snapshot_bucket)
        self.last_log_step = self.global_step
        self.best_score = state["best_score"]
        self.ema_max = state["ema_max"]
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        rank_rng_states = state.get("rank_rng_states", ())
        restore_rng_state(rank_rng_states[rank] if rank < len(rank_rng_states) else state["rng_state"])
        print(f"Resumed training from {path}: epoch={self.epoch}, global_step={self.global_step}")
        return rank == 0 or rank < len(rank_rng_states)

    def evaluate(self):
        rollout_start_time = time.perf_counter()
        profile = self.profile
        epoch = self.epoch
        profile("eval", epoch)
        profile("eval_misc", epoch, nest=True)

        config = self.config
        device = config["device"]
        if hasattr(self.vecenv, "bind_driver_thread"):
            self.vecenv.bind_driver_thread()

        full_rows = 0
        while full_rows < self.segments:
            profile("env", epoch)
            o, r, d, t, info, env_id, mask = self.vecenv.recv()

            profile("eval_misc", epoch)
            env_id = slice(env_id[0], env_id[-1] + 1)

            self.global_step += env_id.stop - env_id.start

            profile("eval_copy", epoch)
            # .float() is a no-op for float32 rollouts and widens float16 ones
            o_device = torch.as_tensor(o).to(device=device, dtype=self.observations.dtype, non_blocking=True).float()
            r = torch.as_tensor(r).to(device)
            d = torch.as_tensor(d).to(device)
            t = torch.as_tensor(t).to(device)
            m = torch.as_tensor(mask).to(device)
            done_mask = (d + t).clamp(max=1.0)

            profile("eval_forward", epoch)
            with torch.no_grad(), self.amp_context:
                logits, value = self.policy.forward_eval(o_device)
                logits = logits_to_float(logits)
                action, logprob, _, cont_action = opengigaflow.pytorch.sample_logits(
                    logits, env_continuous=True, policy=self.uncompiled_policy
                )
                if config["normalize_rewards"]:
                    r = normalize_training_rewards(r)

            profile("eval_copy", epoch)
            with torch.no_grad():
                l = self.ep_lengths[env_id.start].item()
                batch_rows = slice(self.ep_indices[env_id.start].item(), 1 + self.ep_indices[env_id.stop - 1].item())

                self.observations[batch_rows, l] = o_device

                self.actions[batch_rows, l] = action
                self.logprobs[batch_rows, l] = logprob.float()
                # Truncated envs expose the pre-reset state here, so V(o) is the bootstrap value (unclipped).
                if config["use_value_bootstrapping"]:
                    trunc_mask = (t > 0) & (d == 0)
                    r = r + trunc_mask.to(r.dtype) * config["gamma"] * value.flatten().float()
                self.rewards[batch_rows, l] = r
                self.terminals[batch_rows, l] = done_mask.bool()
                self.values[batch_rows, l] = value.flatten().float()
                self.masks[batch_rows, l] = m

                self.ep_lengths[env_id] += 1
                if l + 1 >= config["bptt_horizon"]:
                    num_full = env_id.stop - env_id.start
                    self.ep_indices[env_id] = self.free_idx + torch.arange(num_full, dtype=torch.int32)
                    self.ep_lengths[env_id] = 0
                    self.free_idx += num_full
                    full_rows += num_full

            profile("eval_misc", epoch)
            accumulate_training_infos(self.env_metric_sums, info)

            profile("env", epoch)

            if not self.uncompiled_policy.is_continuous:
                cont_action = cont_action.cpu().numpy()
                self.vecenv.send(cont_action)
            else:
                control = opengigaflow.pytorch.clip_continuous_actions(
                    action.float().cpu().numpy(), self.vecenv.single_action_space
                )
                self.vecenv.send(control)

        profile("eval_misc", epoch)
        if hasattr(self.vecenv, "release_driver_thread"):
            self.vecenv.release_driver_thread()
        self.free_idx = self.total_agents
        self.ep_indices = torch.arange(self.total_agents, dtype=torch.int32)
        self.ep_lengths.zero_()
        profile.end()
        # no synchronize needed: the last action copy to the CPU already waited for the GPU
        self.rollout_seconds += time.perf_counter() - rollout_start_time

    @record
    def train(self):
        update_start_time = time.perf_counter()
        profile = self.profile
        epoch = self.epoch
        config = self.config
        profile("train", epoch)
        profile("train_misc", epoch, nest=True)
        losses = defaultdict(float)
        self.trained_transition_count += self._train_ppo_transition(losses, profile, epoch)

        profile("train_misc", epoch)
        if config["anneal_lr"]:
            self.scheduler.step()

        profile.end()
        # no synchronize needed: the explained-variance read already waited for the GPU
        self.update_seconds += time.perf_counter() - update_start_time
        self.epoch += 1
        done_training = self.global_step >= config["total_timesteps"]
        should_log = done_training or time.time() > self.last_log_time + LOG_INTERVAL_SECONDS
        if torch.distributed.is_initialized():
            should_log_flag = torch.tensor([1 if should_log else 0], device=config["device"], dtype=torch.int32)
            torch.distributed.broadcast(should_log_flag, src=0)
            should_log = bool(should_log_flag.item())
        if should_log:
            self.losses = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in losses.items()}
            self.mean_and_log()
            self.print_dashboard()
            self.stats = {}
            self.env_metric_sums = {}
            self.last_log_time = time.time()
            self.last_log_step = self.global_step
            self.rollout_seconds = 0.0
            self.update_seconds = 0.0
            self.trained_transition_count = 0
            profile.clear()

        if self.snapshot_interval_steps and self.global_step >= (self.last_snapshot_bucket + 1) * self.snapshot_interval_steps:
            current_bucket = self.global_step // self.snapshot_interval_steps
            self.save_policy_snapshot(current_bucket * self.snapshot_interval_steps)
            self.last_snapshot_bucket = current_bucket

        if self.epoch % config["checkpoint_interval"] == 0 or done_training:
            self.save_checkpoint()

    def _current_ent_coef(self):
        config = self.config
        ent_coef = config["ent_coef"]
        if not config["ent_coef_anneal"]:
            return ent_coef
        progress = min(self.global_step / max(config["total_timesteps"], 1), 1.0)
        start_frac = config["ent_coef_anneal_start_frac"]
        if progress <= start_frac:
            return ent_coef
        anneal_frac = (progress - start_frac) / max(1.0 - start_frac, 1e-8)
        return ent_coef + anneal_frac * (config["ent_coef_final"] - ent_coef)

    def _ppo_loss(self, mb_obs, mb_actions, mb_logprobs, mb_values, mb_returns, mb_adv):
        config = self.config
        mb_obs = mb_obs.float()
        with self.amp_context:
            logits, newvalue = self.policy(mb_obs)
        logits = logits_to_float(logits)
        newvalue = newvalue.float()
        _, newlogprob, entropy, _ = opengigaflow.pytorch.sample_logits(logits, action=mb_actions)

        newlogprob = newlogprob.float().view_as(mb_logprobs)
        newvalue = newvalue.view_as(mb_returns)
        logratio = newlogprob - mb_logprobs
        ratio = logratio.exp()

        with torch.no_grad():
            approx_kl = ((ratio - 1) - logratio).mean()
            clipfrac = ((ratio - 1.0).abs() > config["clip_coef"]).float().mean()
            if torch.distributed.is_initialized():
                # This mean computation assumes that all GPUs use the same batch size. This is currently guaranteed.
                world_size = torch.distributed.get_world_size()
                advantage_mean = mb_adv.mean()
                torch.distributed.all_reduce(advantage_mean, op=torch.distributed.ReduceOp.SUM)
                advantage_mean = advantage_mean / world_size

                advantage_std = torch.sum(torch.square(mb_adv - advantage_mean))
                torch.distributed.all_reduce(advantage_std, op=torch.distributed.ReduceOp.SUM)
                advantage_std = advantage_std / (world_size * torch.numel(mb_adv) - 1)  # -1 is bessel's correction
                advantage_std = torch.sqrt(advantage_std)
            else:
                advantage_mean = mb_adv.mean()
                advantage_std = mb_adv.std()

            mb_adv = (mb_adv - advantage_mean) / (advantage_std + 1e-8)

        pg_loss1 = -mb_adv * ratio
        pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - config["clip_coef"], 1 + config["clip_coef"])
        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

        if config["vf_clip_coef"] is not None:
            v_clipped = mb_values + torch.clamp(newvalue - mb_values, -config["vf_clip_coef"], config["vf_clip_coef"])
            v_loss_unclipped = (newvalue - mb_returns) ** 2
            v_loss_clipped = (v_clipped - mb_returns) ** 2
            v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
        else:
            v_loss = (0.5 * (newvalue - mb_returns) ** 2).mean()
        entropy_loss = entropy.mean()
        ent_coef = self._current_ent_coef()
        loss = pg_loss + config["vf_coef"] * v_loss - ent_coef * entropy_loss

        anchor_metrics = {}
        if getattr(self, "bc_anchor", None) is not None:
            from opengigaflow.bc_anchor import anchor_kl, kl_coefficient, reset_conditioning

            anchor_config = config["bc_anchor"]
            anchor_obs = mb_obs.reshape(-1, mb_obs.shape[-1])
            if anchor_config["reset_reward_conditioning"]:
                anchor_obs = reset_conditioning(anchor_obs, self.bc_anchor.conditioning_slice)
            with torch.no_grad():
                anchor_logits = self.bc_anchor.get_action_logits(anchor_obs)
            kl_loss, anchor_entropy = anchor_kl(logits.reshape_as(anchor_logits), anchor_logits, anchor_config["kl_direction"])
            coef = kl_coefficient(anchor_config, _global_agent_steps(self))
            weighted = coef * kl_loss
            loss = loss + weighted
            anchor_metrics = dict(bc_kl_loss=kl_loss.detach(), bc_kl_weighted=weighted.detach(),
                                  bc_anchor_entropy=anchor_entropy, bc_kl_coef=coef)
        return loss, {
            **anchor_metrics,
            "policy_loss": pg_loss.detach(),
            "value_loss": v_loss.detach(),
            "entropy": entropy_loss.detach(),
            "approx_kl": approx_kl,
            "clipfrac": clipfrac,
        }

    def _clip_gradients(self, losses):
        # train() converts these logging-only scalars after the optimizer updates.
        max_grad_norm = self.config["max_grad_norm"]
        if self.separate_grad_clip:
            losses["actor_grad_norm"] = torch.nn.utils.clip_grad_norm_(self.actor_params, max_grad_norm).detach()
            losses["critic_grad_norm"] = torch.nn.utils.clip_grad_norm_(self.critic_params, max_grad_norm).detach()
        else:
            losses["grad_norm"] = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_grad_norm).detach()

    def _compute_advantages(self):
        config = self.config
        masks = self.masks
        terminals = (self.terminals | ~masks).float()
        advantages = compute_puff_advantage(self.values, self.rewards, terminals, config["gamma"], config["gae_lambda"])
        advantages = advantages.masked_fill(~masks, 0.0)
        return advantages, advantages + self.values, masks

    def _train_ppo_transition(self, losses, profile, epoch):
        config = self.config
        device = config["device"]

        advantages, returns, masks = self._compute_advantages()

        obs_shape = self.vecenv.single_observation_space.shape
        flat_obs = self.observations.reshape(-1, *obs_shape)
        flat_actions = self.actions.reshape(-1, *self.actions.shape[2:])
        flat_logprobs = self.logprobs.reshape(-1)
        flat_values = self.values.reshape(-1)
        flat_returns = returns.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_masks = masks.reshape(-1)
        total_transitions = flat_masks.numel()
        valid_idx = torch.nonzero(flat_masks, as_tuple=False).flatten()
        valid_abs_adv = flat_advantages[valid_idx].abs()

        losses["masked_fraction"] = 1.0 - (valid_idx.numel() / max(total_transitions, 1))

        if config["adv_filter_enabled"]:
            ewma_beta = config["adv_filter_ewma_beta"]
            current_max = valid_abs_adv.max().item() if valid_abs_adv.numel() > 0 else 0.0
            self.ema_max = current_max if epoch == 0 else ewma_beta * current_max + (1 - ewma_beta) * self.ema_max
            threshold = config["adv_filter_threshold_scale"] * self.ema_max

            keep_mask = valid_abs_adv >= threshold
            if config["adv_filter_leak_fraction"] > 0.0:
                keep_mask |= torch.rand_like(valid_abs_adv) < config["adv_filter_leak_fraction"]
            keep_idx = valid_idx[keep_mask]
            num_valid, num_kept = valid_idx.numel(), keep_idx.numel()

            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                # Ranks keep different counts: trim to the global minimum so minibatch counts stay in sync
                kept_tensor = torch.tensor([num_kept], device=device)
                torch.distributed.all_reduce(kept_tensor, op=torch.distributed.ReduceOp.MIN)
                min_num_kept = kept_tensor.item()
                if num_kept > min_num_kept:
                    if min_num_kept == 0:
                        keep_idx = keep_idx[:0]
                    else:
                        top_idx = torch.topk(valid_abs_adv[keep_mask], min_num_kept, largest=True, sorted=False).indices
                        keep_idx = keep_idx[top_idx]

            kept_fraction = keep_idx.numel() / max(num_valid, 1)
            losses["filter_threshold"] = threshold
            losses["ema_max"] = self.ema_max
            losses["kept_fraction"] = kept_fraction
            losses["filtered_fraction"] = 1.0 - kept_fraction
        else:
            keep_idx = valid_idx
            if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
                # Ranks mask different row counts: trim to the global minimum so minibatch counts stay in sync
                kept_tensor = torch.tensor([keep_idx.numel()], device=device)
                torch.distributed.all_reduce(kept_tensor, op=torch.distributed.ReduceOp.MIN)
                keep_idx = keep_idx[torch.randperm(keep_idx.numel(), device=device)[: kept_tensor.item()]]

        if config["min_batch_size"] is not None:
            num_missing = config["min_batch_size"] - keep_idx.numel()
            if num_missing > 0 and keep_idx.numel() > 0:
                pad_idx = torch.randint(keep_idx.numel(), (num_missing,), device=keep_idx.device)
                keep_idx = torch.cat([keep_idx, keep_idx[pad_idx]])

        self.optimizer.zero_grad()
        total_minibatches = 0
        retained_transition_count = keep_idx.numel()
        # A lone trailing transition has no sample std to normalize its advantage with (NaN), so it sits out this update
        if retained_transition_count % self.minibatch_size == 1:
            retained_transition_count -= 1
        optimizer_batch_size = self.minibatch_size * self.accumulate_minibatches
        if config["discard_partial_minibatch"] and retained_transition_count > optimizer_batch_size:
            retained_transition_count -= retained_transition_count % optimizer_batch_size

        for _ in range(config["update_epochs"]):
            permutation = keep_idx[torch.randperm(keep_idx.numel(), device=keep_idx.device)]
            for start in range(0, retained_transition_count, self.minibatch_size):
                profile("train_copy", epoch)
                mb_idx = permutation[start : start + self.minibatch_size]
                mb_obs = flat_obs[mb_idx]
                mb_actions = flat_actions[mb_idx]
                mb_logprobs = flat_logprobs[mb_idx]
                mb_values = flat_values[mb_idx]
                mb_returns = flat_returns[mb_idx]
                mb_adv = flat_advantages[mb_idx]

                profile("train_forward", epoch)
                loss, stats = self._ppo_loss(
                    mb_obs,
                    mb_actions,
                    mb_logprobs,
                    mb_values,
                    mb_returns,
                    mb_adv,
                )

                profile("train_misc", epoch)
                for key, value in stats.items():
                    losses[key] += value

                profile("learn", epoch)
                accumulation_start = (start // optimizer_batch_size) * optimizer_batch_size
                accumulation_end = min(accumulation_start + optimizer_batch_size, retained_transition_count)
                # Mean losses contribute in proportion to their samples, including a partial final group.
                if self.accumulate_minibatches > 1:
                    loss = loss * (mb_idx.numel() / (accumulation_end - accumulation_start))
                loss.backward()
                total_minibatches += 1

                # Flush at the end of each PPO epoch so updates never span two permutations.
                if start + self.minibatch_size < accumulation_end:
                    continue
                self._clip_gradients(losses)
                self.optimizer.step()
                self.optimizer.zero_grad()

        if total_minibatches > 0:
            for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
                losses[key] /= total_minibatches

        y_pred = flat_values[valid_idx]
        y_true = flat_returns[valid_idx]
        var_y = y_true.var(unbiased=False)
        losses["explained_variance"] = (
            float("nan") if var_y == 0 else (1 - (y_true - y_pred).var(unbiased=False) / var_y).item()
        )
        return config["update_epochs"] * retained_transition_count

    def flop_window(self):
        """This rank's (model FLOPs, FLOPs at its measured peak rate) since the last log, per logged MFU key."""
        if self.peak_flops_per_second is None or self.global_step == self.last_log_step:
            return {}
        rollout_flops = (self.global_step - self.last_log_step) * self.forward_flops_per_transition
        update_flops = self.trained_transition_count * self.update_flops_per_transition
        window_seconds = time.time() - self.last_log_time
        return {
            "MFU": (rollout_flops + update_flops, self.peak_flops_per_second * window_seconds),
            "MFU_rollout": (rollout_flops, self.peak_flops_per_second * self.rollout_seconds),
            "MFU_train": (update_flops, self.peak_flops_per_second * self.update_seconds),
        }

    def mean_and_log(self):
        config = self.config
        env_metric_sums = self.env_metric_sums
        losses = {k: float(v) for k, v in self.losses.items()}
        flop_windows = [self.flop_window()]
        if torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
            rank_payloads = [None] * world_size
            torch.distributed.all_gather_object(rank_payloads, (env_metric_sums, losses, flop_windows[0]))
            flop_windows = [rank_flop_window for _, _, rank_flop_window in rank_payloads]
            merged_env_sums = {}
            loss_sums = {}
            for rank_env_sums, rank_losses, _ in rank_payloads:
                for key, (value_sum, value_count) in rank_env_sums.items():
                    entry = merged_env_sums.setdefault(key, [0.0, 0])
                    entry[0] += value_sum
                    entry[1] += value_count
                for key, value in rank_losses.items():
                    if value != value:  # skip NaN so one degenerate rank can't poison the mean
                        continue
                    entry = loss_sums.setdefault(key, [0.0, 0])
                    entry[0] += value
                    entry[1] += 1
            env_metric_sums = merged_env_sums
            losses = {key: total / count for key, (total, count) in loss_sums.items()}
        self.stats = opengigaflow.utils.finalize_environment_metrics(env_metric_sums)

        device = config["device"]
        agent_steps = int(dist_sum(self.global_step, device))
        logs = {
            "SPS": dist_sum(self.sps, device),
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            **pooled_flop_utilization_percent(flop_windows),
            **{f"environment/{k}": v for k, v in self.stats.items() if k not in UNCHARTED_WINDOW_SUM_METRICS},
            **{f"losses/{k}": v for k, v in losses.items()},
        }

        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return

        self.logger.log(logs, agent_steps)

    def close(self):
        self.vecenv.close()
        self.utilization.stop()
        model_path = self.save_checkpoint()
        if model_path is None:
            return
        # fixed name: a chained eval job finds the final model without knowing the last epoch
        path = os.path.join(self.config["data_dir"], self.config["final_model_name"])
        shutil.copyfile(model_path, path + ".tmp")
        os.replace(path + ".tmp", path)
        return path

    def save_policy_snapshot(self, milestone_steps):
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        snapshots_dir = os.path.join(self.config["data_dir"], "snapshots")
        path = os.path.join(snapshots_dir, f"ppo_model_step_{milestone_steps:013d}.pt")
        save_atomic_snapshot(path, self.uncompiled_policy.state_dict)

    def save_checkpoint(self):
        distributed = torch.distributed.is_initialized()
        rng_state = capture_rng_state(local_cuda=distributed)
        rank_rng_states = []
        if distributed:
            rank = torch.distributed.get_rank()
            rank_rng_states = [None] * torch.distributed.get_world_size() if rank == 0 else None
            torch.distributed.gather_object(rng_state, rank_rng_states, dst=0)
            if rank != 0:
                return

        run_id = self.logger.run_id
        path = self.config["data_dir"]
        models_dir = os.path.join(path, "models")
        os.makedirs(models_dir, exist_ok=True)
        model_name = f"model_{self.config['env']}_{self.epoch:06d}.pt"
        model_path = os.path.join(models_dir, model_name)
        policy_state = self.uncompiled_policy.state_dict()
        torch.save(policy_state, model_path + ".tmp")
        os.replace(model_path + ".tmp", model_path)

        current_score = self.last_stats.get("score", -float("inf"))
        new_best = current_score > self.best_score
        if new_best:
            self.best_score = current_score

        state = {
            "state_version": TRAINER_STATE_VERSION,
            "policy_state_dict": policy_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "total_timesteps": self.config["total_timesteps"],
            "batch_size": self.config["batch_size"],
            "anneal_lr": self.config["anneal_lr"],
            "global_step": self.global_step,
            "agent_step": self.global_step,
            "epoch": self.epoch,
            "update": self.epoch,
            "model_name": model_name,
            "run_id": run_id,
            "env": self.config["env"],
            "best_score": self.best_score,
            "ema_max": self.ema_max,
            "rng_state": rng_state,
            "rank_rng_states": rank_rng_states,
        }
        if self.snapshot_interval_steps:
            state["snapshot_interval_steps"] = self.snapshot_interval_steps
            state["last_snapshot_bucket"] = self.last_snapshot_bucket
        state_path = os.path.join(path, "trainer_state.pt")
        torch.save(state, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
        for old_model_path in glob.glob(os.path.join(models_dir, "model_*.pt")):
            if old_model_path != model_path:
                os.remove(old_model_path)

        if new_best:
            best_state_file = os.path.join(path, f"best_models/best_trainer_state_{self.epoch:06d}.pt")
            os.makedirs(os.path.dirname(best_state_file), exist_ok=True)
            shutil.copy(model_path, best_state_file)
            for old_best_path in glob.glob(os.path.join(path, "best_models", "best_trainer_state_*.pt")):
                if old_best_path != best_state_file:
                    os.remove(old_best_path)
            print(f"New best model saved at epoch {self.epoch} with score {self.best_score:.4f}")

        return model_path

def compute_puff_advantage(values, rewards, terminals, gamma, gae_lambda):
    """GAE advantages; CPU fallback when torch finds no CUDA / HIP toolkit at import (ADVANTAGE_CUDA false)."""
    device = values.device
    if not ADVANTAGE_CUDA:
        values = values.cpu()
        rewards = rewards.cpu()
        terminals = terminals.cpu()
    advantages = torch.zeros_like(values)
    torch.ops.opengigaflow.compute_puff_advantage(values, rewards, terminals, advantages, gamma, gae_lambda)
    return advantages.to(device)


def abbreviate(num):
    if num < 1e3:
        return f"{VALUE_COLOR}{num}{UNIT_COLOR}"
    elif num < 1e6:
        return f"{VALUE_COLOR}{num / 1e3:.1f}{UNIT_COLOR}K"
    elif num < 1e9:
        return f"{VALUE_COLOR}{num / 1e6:.1f}{UNIT_COLOR}M"
    elif num < 1e12:
        return f"{VALUE_COLOR}{num / 1e9:.1f}{UNIT_COLOR}B"
    else:
        return f"{VALUE_COLOR}{num / 1e12:.2f}{UNIT_COLOR}T"


def duration(seconds):
    if seconds < 0:
        return f"{VALUE_COLOR}0{UNIT_COLOR}s"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{VALUE_COLOR}{h}{UNIT_COLOR}h {VALUE_COLOR}{m}{UNIT_COLOR}m {VALUE_COLOR}{s}{UNIT_COLOR}s"
    if m:
        return f"{VALUE_COLOR}{m}{UNIT_COLOR}m {VALUE_COLOR}{s}{UNIT_COLOR}s"
    return f"{VALUE_COLOR}{s}{UNIT_COLOR}s"


def fmt_perf(name, color, delta_ref, prof):
    percent = 0 if delta_ref == 0 else int(100 * prof["buffer"] / delta_ref - 1e-5)
    return f"{color}{name}", duration(prof["elapsed"]), f"{VALUE_COLOR}{percent:2d}{UNIT_COLOR}%"


def dist_sum(value, device):
    if not torch.distributed.is_initialized():
        return value

    tensor = torch.tensor(value, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
    return tensor.item()


def shutdown_distributed():
    if not torch.distributed.is_initialized():
        return

    # Every rank must be done with the shared buffers before any rank tears them down.
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def capture_rng_state(*, local_cuda=False):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if local_cuda and torch.cuda.is_available():
        state["cuda_current"] = torch.cuda.get_rng_state()
    elif torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state):
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"].cpu())
    if torch.cuda.is_available() and "cuda_current" in rng_state:
        torch.cuda.set_rng_state(rng_state["cuda_current"].cpu())
    elif torch.cuda.is_available() and "cuda" in rng_state:
        # a state saved on a node with more GPUs restores the generators of the devices that exist here
        device_states = rng_state["cuda"][: torch.cuda.device_count()]
        torch.cuda.set_rng_state_all([state.cpu() for state in device_states])


class Profile:
    def __init__(self, frequency=5):
        self.profiles = defaultdict(lambda: defaultdict(float))
        self.frequency = frequency
        self.stack = []

    def __getattr__(self, name):
        return self.profiles[name]

    def __call__(self, name, epoch, nest=False):
        # only every frequency-th epoch is timed; pop() scales its time up to stand for the skipped ones
        if (epoch + 1) % self.frequency != 0:
            return

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        tick = time.time()
        if len(self.stack) != 0 and not nest:
            self.pop(tick)

        self.stack.append(name)
        self.profiles[name]["start"] = tick

    def pop(self, end):
        profile = self.profiles[self.stack.pop()]
        delta = end - profile["start"]
        profile["delta"] += delta
        profile["elapsed"] += delta * self.frequency

    def end(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.time()
        for i in range(len(self.stack)):
            self.pop(end)

    def clear(self):
        for prof in self.profiles.values():
            if prof["delta"] > 0:
                prof["buffer"] = prof["delta"]
                prof["delta"] = 0


class Utilization(Thread):
    def __init__(self, delay=1, maxlen=20):
        super().__init__()
        self.cpu_mem = deque([0], maxlen=maxlen)
        self.cpu_util = deque([0], maxlen=maxlen)
        self.gpu_util = deque([0], maxlen=maxlen)
        self.gpu_mem = deque([0], maxlen=maxlen)
        self.stopped = False
        self.delay = delay
        self.start()

    def run(self):
        while not self.stopped:
            self.cpu_util.append(psutil.cpu_percent())
            mem = psutil.virtual_memory()
            self.cpu_mem.append(100 * mem.active / mem.total)
            if torch.cuda.is_available():
                # Monitoring in distributed crashes nvml
                if torch.distributed.is_initialized():
                    time.sleep(self.delay)
                    continue

                try:
                    self.gpu_util.append(torch.cuda.utilization())
                    free, total = torch.cuda.mem_get_info()
                    self.gpu_mem.append(100 * (total - free) / total)
                except (ModuleNotFoundError, RuntimeError):
                    self.gpu_util.append(0)
                    self.gpu_mem.append(0)
            else:
                self.gpu_util.append(0)
                self.gpu_mem.append(0)

            time.sleep(self.delay)

    def stop(self):
        self.stopped = True


class NoLogger:
    def __init__(self, args):
        self.run_id = args["run_name"]

    def log(self, logs, step):
        pass

    def log_config(self, values):
        pass

    def close(self, model_path):
        pass


class WandbLogger:
    def __init__(self, args):
        import wandb

        # run_name is the run id: resume="allow" attaches to the run that carries it or creates one
        wandb.init(
            id=args["run_name"],
            name=args["run_name"],
            project=args["wandb_project"],
            group=args["wandb_group"],
            allow_val_change=True,
            save_code=False,
            resume="allow",
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
            settings=wandb.Settings(console="off", x_disable_stats=True),
        )
        self.wandb = wandb
        self.run_id = wandb.run.id
        self.should_upload_model = not args["no_model_upload"]

    def log(self, logs, step):
        self.wandb.log(logs, step=step)

    def log_config(self, values):
        self.wandb.config.update(values, allow_val_change=True)

    def upload_model(self, model_path):
        artifact = self.wandb.Artifact(self.run_id, type="model")
        artifact.add_file(model_path)
        # evaluation reads the architecture from the config.yaml next to the weights
        config_path = os.path.join(drive_benchmark.resolve_run_dir(model_path), "config.yaml")
        if os.path.isfile(config_path):
            artifact.add_file(config_path)
        self.wandb.run.log_artifact(artifact)

    def close(self, model_path):
        if self.should_upload_model:
            self.upload_model(model_path)
        self.wandb.finish()


class SwanLabLogger:
    def __init__(self, args):
        import swanlab

        self.swanlab = swanlab
        self.run_id = args["run_name"]
        swanlab_id = os.environ.get("SWANLAB_RESUME_ID") or self.run_id
        swanlab.init(
            id=swanlab_id,
            experiment_name=self.run_id,
            project=args["swanlab_project"],
            group=args["swanlab_group"],
            resume="allow",
            config=args,
            tags=[args["tag"]] if args["tag"] is not None else [],
        )

    def log(self, logs, step):
        self.swanlab.log(logs, step=step)

    def log_config(self, values):
        self.swanlab.config.update(values)

    def close(self, model_path):
        self.swanlab.finish()


class TensorBoardLogger:
    def __init__(self, run_id, experiment_dir):
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            raise ImportError("TensorBoardLogger requires tensorboard.")

        self.run_id = run_id
        local_log_dir = experiment_dir
        os.makedirs(local_log_dir, exist_ok=True)
        print(f"[TensorBoardLogger] Logging locally to: {local_log_dir}")
        self.local_writer = SummaryWriter(log_dir=local_log_dir)

    def log(self, logs, step):
        for key, value in logs.items():
            if isinstance(value, (int, float)):
                self.local_writer.add_scalar(key, value, step)

    def log_config(self, values):
        pass

    def close(self, model_path):
        self.local_writer.close()


class TensorBoardMirror:
    """A remote run logger that also writes local TensorBoard event files."""

    def __init__(self, remote_logger, tensorboard_logger):
        self.remote_logger = remote_logger
        self.tensorboard_logger = tensorboard_logger

    def __getattr__(self, name):
        return getattr(self.remote_logger, name)

    def log(self, logs, step):
        self.remote_logger.log(logs, step)
        self.tensorboard_logger.log(logs, step)

    def close(self, model_path):
        self.tensorboard_logger.close(model_path)
        self.remote_logger.close(model_path)


def make_training_logger(args, logger=None):
    # if args["wandb"]:
    #     logger = WandbLogger(args)
    if args["swanlab"]:
        logger = SwanLabLogger(args)
    if args["tb"]:
        tensorboard_logger = TensorBoardLogger(
            run_id=args["run_name"],
            experiment_dir=args["train"]["data_dir"],
        )
        logger = TensorBoardMirror(logger, tensorboard_logger) if args["swanlab"] else tensorboard_logger
    return logger


def _get_git_metadata():
    git_metadata = {
        "commit_hash": os.environ.get("GITHUB_SHA") or os.environ.get("COMMIT_SHA"),
    }
    if git_metadata["commit_hash"] is not None:
        return git_metadata

    try:
        repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        git_metadata["commit_hash"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        pass

    return git_metadata


def _save_experiment_config(args, path):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.yaml"), "w") as f:
        # json round trip turns defaultdicts into plain dicts for yaml.dump
        yaml.dump(json.loads(json.dumps(args)), f)


def _global_agent_steps(trainer):
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    return int(trainer.global_step * world_size)


def derive_rank_seeds(vec_seed, train_seed, world_size, global_rank):
    """Per-rank (torch_seed, env_seed) from torchrun's global RANK: equal seeds would collect duplicate experience."""
    torch_seed = train_seed * world_size + global_rank
    env_seed = vec_seed
    if env_seed is not None:
        env_seed = int(np.random.SeedSequence([env_seed, train_seed, global_rank]).generate_state(1)[0])
    return torch_seed, env_seed


def parse_cpulist(cpulist):
    """sysfs cpulist ("0-119,256-375") to a set of CPU ids."""
    cpus = set()
    for part in cpulist.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        cpus.update(range(int(lo), int(hi or lo) + 1))
    return cpus


def pooled_flop_utilization_percent(flop_windows):
    """MFU per phase over all ranks: summed model FLOPs over the summed FLOPs each rank's GPU does at its peak rate."""
    utilization_percent = {}
    for key in flop_windows[0]:
        model_flops = sum(window[key][0] for window in flop_windows)
        peak_rate_flops = sum(window[key][1] for window in flop_windows)
        utilization_percent[key] = 100.0 * model_flops / peak_rate_flops
    return utilization_percent


def gpu_numa_node(device_index):
    """NUMA node of a CUDA device; None when sysfs does not report one."""
    props = torch.cuda.get_device_properties(device_index)
    pci_dir = f"/sys/bus/pci/devices/{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    try:
        numa_node = int(open(f"{pci_dir}/numa_node").read())
    except (OSError, ValueError):
        return None
    return numa_node if numa_node >= 0 else None


def rank_core_share(cores, share_count, share_idx):
    """Contiguous slice of a NUMA node's cores for one of the ranks whose GPUs sit on that node."""
    cores_per_share = len(cores) // share_count
    return cores[share_idx * cores_per_share : (share_idx + 1) * cores_per_share]


def bind_process_to_gpu_numa_node(device_index, local_devices=None):
    """Pin this process and its env workers to the GPU's NUMA node, shared with `local_devices`; True if pinned."""
    if os.environ.get("OPENGIGAFLOW_NUMA_BIND", "1") == "0" or not torch.cuda.is_available():
        return False
    numa_node = gpu_numa_node(device_index)
    if numa_node is None:
        return False
    try:
        node_cpus = parse_cpulist(open(f"/sys/devices/system/node/node{numa_node}/cpulist").read())
    except (OSError, ValueError):
        return False
    cpus = node_cpus & os.sched_getaffinity(0)
    if not cpus:
        print(
            f"NUMA bind skipped: GPU {device_index} is on node {numa_node} but none of its CPUs are in this process's affinity mask"
        )
        return False
    node_devices = [device for device in local_devices or [device_index] if gpu_numa_node(device) == numa_node]
    share_cpus = cpus
    if len(node_devices) > 1:
        node_cores = opengigaflow.vector.read_cpu_cores(cpus)
        share = rank_core_share(node_cores, len(node_devices), node_devices.index(device_index))
        share_cpus = {cpu for _, core_threads in share for cpu in core_threads}
    cpus = share_cpus or cpus
    os.sched_setaffinity(0, cpus)
    print(
        f"GPU {device_index} on NUMA node {numa_node}: process and env workers bound to {len(cpus)} CPUs "
        f"({len(node_devices)} local ranks on this node)"
    )
    return bool(share_cpus)


def build_fastdsac_rollout_noise(num_agents, num_envs, args, device):
    minimum = args.rollout_noise_scale_min
    if minimum is None:
        return None
    maximum = args.rollout_noise_scale_max
    if num_envs <= 0 or num_agents % num_envs:
        raise ValueError("FastDSAC rollout noise requires equal agent slots per vector environment")
    if num_envs == 1 or minimum == maximum:
        scales = torch.full((num_envs,), minimum, device=device, dtype=torch.float32)
    elif args.rollout_noise_schedule == "linear":
        scales = torch.linspace(minimum, maximum, num_envs, device=device, dtype=torch.float32)
    else:
        scales = torch.logspace(math.log10(minimum), math.log10(maximum), num_envs, device=device, dtype=torch.float32)
    return scales.repeat_interleave(num_agents // num_envs).unsqueeze(1)


class FastDSACCollector:
    def __init__(self, vecenv, device, *, track_steps=False):
        self.vecenv = vecenv
        self.device = torch.device(device)
        self.rollout_noise = None
        self.action_space = vecenv.single_action_space
        if len(self.action_space.shape) != 1 or not np.issubdtype(self.action_space.dtype, np.floating):
            raise opengigaflow.APIUsageError("FastDSAC requires a continuous action space")
        if not hasattr(self.action_space, "low") or not hasattr(self.action_space, "high"):
            raise opengigaflow.APIUsageError("FastDSAC requires bounded actions")

        self.pending = np.zeros(vecenv.num_agents, dtype=np.bool_)
        self.step_ids = np.full(vecenv.num_agents, -1, dtype=np.int64) if track_steps else None
        self.previous_observations = torch.empty(
            (vecenv.num_agents, *vecenv.single_observation_space.shape), dtype=torch.float32, device=self.device
        )
        self.previous_actions = torch.empty(
            (vecenv.num_agents, *self.action_space.shape), dtype=torch.float32, device=self.device
        )

    def reset(self, seed, *, step_base=-1):
        self.vecenv.async_reset(seed)
        self.pending.fill(False)
        if self.step_ids is not None:
            self.step_ids.fill(step_base)

    def receive(self):
        from tensordict import TensorDict

        observations, rewards, terminals, truncations, infos, agent_ids, masks = self.vecenv.recv()
        self.observations = torch.as_tensor(observations).to(
            device=self.device, dtype=torch.float32, non_blocking=self.device.type == "cuda", copy=True
        )
        self.agent_ids = np.array(agent_ids, copy=True)
        self.action_masks = np.array(masks, dtype=np.bool_, copy=True)

        rows = np.flatnonzero(self.pending[self.agent_ids])
        transition_ids = self.agent_ids[rows]
        terminal = np.asarray(terminals[rows], dtype=np.bool_)
        truncated = np.asarray(truncations[rows], dtype=np.bool_)
        next_invalid = ~self.action_masks[rows]
        transitions = TensorDict(
            {
                "observations": self.previous_observations[transition_ids],
                "actions": self.previous_actions[transition_ids],
                "next": {
                    "observations": self.observations[rows],
                    "rewards": torch.as_tensor(rewards[rows], dtype=torch.float32, device=self.device),
                    "dones": torch.as_tensor(terminal | truncated | next_invalid, dtype=torch.long, device=self.device),
                    "truncations": torch.as_tensor(truncated & ~terminal, dtype=torch.long, device=self.device),
                },
            },
            batch_size=[transition_ids.size],
            device=self.device,
        )
        if self.step_ids is not None:
            self.step_ids[self.agent_ids] += 1
            transitions["step_ids"] = torch.as_tensor(self.step_ids[transition_ids], device=self.device)
        self.pending[self.agent_ids] = False
        return self.observations, transition_ids, transitions, infos

    def send(self, actions):
        expected_shape = (self.agent_ids.size, *self.action_space.shape)
        if actions.shape != expected_shape:
            raise opengigaflow.APIUsageError(f"FastDSAC action shape {tuple(actions.shape)} must be {expected_shape}")

        policy_actions = actions.detach().float()
        sent_actions = opengigaflow.pytorch.clip_continuous_actions(
            policy_actions.cpu().numpy(), self.action_space
        )
        self.vecenv.send(sent_actions)

        valid_ids = self.agent_ids[self.action_masks]
        self.previous_observations[valid_ids] = self.observations[self.action_masks]
        # Store the policy sample, which is already bounded for tanh_gaussian.
        self.previous_actions[valid_ids] = policy_actions[self.action_masks]
        self.pending[self.agent_ids] = self.action_masks


def send_fastdsac_actions(collector, learner, observations):
    with torch.no_grad(), torch.amp.autocast(
        device_type=learner.amp_device_type, dtype=learner.amp_dtype, enabled=learner.amp_enabled
    ):
        normalized = learner.normalize_obs(observations)
        if collector.rollout_noise is None:
            actions, _ = learner.policy(normalized, return_log_prob=False)
        else:
            # Serial and Multiprocessing recv return contiguous global agent slots.
            first_agent = int(collector.agent_ids[0])
            batch_noise = collector.rollout_noise[first_agent:first_agent + collector.agent_ids.size]
            actions, _ = learner.policy(normalized, return_log_prob=False, noise_scale=batch_noise)
    collector.send(actions)


def fastdsac_drive_action_moments(transitions, action_low, action_high, drive_binding):
    raw = transitions["actions"]
    executed = torch.clamp(raw, action_low, action_high)
    command_long = executed[:, 0] * torch.where(
        executed[:, 0] < 0, -drive_binding.JERK_LONG[0], drive_binding.JERK_LONG[-1]
    )
    command_lat = executed[:, 1] * drive_binding.JERK_LAT[-1]
    next_data = transitions["next"]
    # Terminated slots may expose cleared observations. Truncations expose the pre-reset state.
    observed = ~next_data["dones"].bool() | next_data["truncations"].bool()
    accel_start = drive_arch.EGO_OBS_ACCEL_LONG_IDX
    accel_columns = slice(accel_start, accel_start + 2)
    accel_delta = next_data["observations"][:, accel_columns] - transitions["observations"][:, accel_columns]
    moments = torch.stack((
        (raw != executed).sum(dim=0),
        raw.square().sum(dim=0),
        executed.square().sum(dim=0),
        torch.stack((command_long.square().sum(), command_lat.square().sum())),
        accel_delta.masked_fill(~observed[:, None], 0).square().sum(dim=0),
        observed.sum().expand(2),
    ))
    return moments


class FastDSACMonitor(TrainingDashboard):
    progress_label = "Round"
    performance_rows = (
        ("Collect", "eval"),
        ("  Receive", "eval_receive"),
        ("  Replay", "eval_replay"),
        ("  Act/send", "eval_action"),
        ("Train", "train"),
        ("  Sample", "train_sample"),
        ("  Update", "train_update"),
        ("  Misc", "train_misc"),
    )

    def __init__(self, args, collector, learner, logger):
        self.config = dict(
            args["train"], env=ENV_NAME, total_timesteps=learner.args.total_rounds * collector.vecenv.num_agents
        )
        self.logger = logger
        self.optimizers = {
            "actor": learner.actor_optimizer,
            "critic": learner.q_optimizer,
            "alpha": learner.alpha_optimizer,
        }
        self.batch_size = learner.args.batch_size
        self.collection_slots = collector.vecenv.num_agents
        self.target_utd = learner.args.utd
        self.model_size = sum(
            parameter.numel()
            for model in (learner.actor, learner.qnet)
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        self.peak_flops_per_second = None
        self.mfu = None
        self.round_events = []
        self.update_flops = 0
        if collector.device.type == "cuda":
            from opengigaflow.tensor_core_peak import measure_tensor_core_peak_flops_per_second

            self.peak_flops_per_second = measure_tensor_core_peak_flops_per_second(collector.device)
            self.rollout_flops_per_transition, self.critic_flops_per_transition, self.actor_flops_per_transition = (
                drive_torch.fastdsac_matmul_flops(learner.actor, learner.qnet, learner.qnet_target)
            )
            peak_tflops = self.peak_flops_per_second / FLOPS_PER_TFLOP
            print(f"{torch.cuda.get_device_name(collector.device)} tensor-core peak {peak_tflops:.1f} TFLOP/s (bf16, fp32 accumulation)")
            self.logger.log_config({"peak_tensor_core_tflops": peak_tflops})

        self.epoch = self.global_step = self.last_log_step = self.last_updates = 0
        self.start_time = self.last_log_time = time.time()
        self.profile = Profile()
        self.utilization = Utilization()
        self.env_metric_sums = {}
        self.stats = {}
        self.last_stats = {}
        self.best_score = -float("inf")
        self.losses = {}

    def flop_utilization(self):
        if not self.round_events:
            return {}

        self.round_events[-1][-1].synchronize()
        collect_seconds = sum(start.elapsed_time(update) for start, update, _ in self.round_events) / 1000
        train_seconds = sum(update.elapsed_time(end) for _, update, end in self.round_events) / 1000
        rollout_flops = (self.global_step - self.last_log_step) * self.rollout_flops_per_transition
        window_seconds = time.time() - self.last_log_time
        peak = self.peak_flops_per_second
        window = {"MFU": (rollout_flops + self.update_flops, peak * window_seconds)}
        if collect_seconds > 0:
            window["MFU_rollout"] = (rollout_flops, peak * collect_seconds)
        if train_seconds > 0:
            window["MFU_train"] = (self.update_flops, peak * train_seconds)
        self.round_events.clear()
        self.update_flops = 0
        return pooled_flop_utilization_percent([window])

    def report(self, collection_round, stats, *, should_log, action_metrics=None):
        self.epoch = collection_round
        self.global_step = stats["agent_steps"]
        if not should_log:
            return

        self.stats = opengigaflow.utils.finalize_environment_metrics(self.env_metric_sums)
        self.env_metric_sums.clear()
        self.losses = {}
        if stats["updates"] > self.last_updates:
            self.losses = {key: float(value) for key, value in stats["losses"].items()}
            stats["losses"] = self.losses.copy()
            self.last_updates = stats["updates"]

        logs = {
            "SPS": self.sps,
            **{f"environment/{key}": value for key, value in self.stats.items() if key not in UNCHARTED_WINDOW_SUM_METRICS},
            **{f"losses/fastdsac/{key}": value for key, value in self.losses.items() if not key.startswith(("demo/", "online/"))},
            **{key: value for key, value in self.losses.items() if key.startswith(("demo/", "online/"))},
            **{f"learning_rate/{name}": optimizer.param_groups[0]["lr"] for name, optimizer in self.optimizers.items()},
            "fastdsac/collection_round": collection_round,
            "fastdsac/valid_transitions": int(stats["valid_transitions"]),
            "fastdsac/sampled_transitions": stats["sampled_transitions"],
            "fastdsac/critic_updates": stats["updates"],
            "fastdsac/utd/actual": (
                stats["utd_critic_updates"] * self.batch_size / stats["utd_new_transitions"]
                if stats["utd_new_transitions"] else 0.0
            ),
            "fastdsac/utd/critic_updates": stats["utd_critic_updates"],
            "fastdsac/utd/new_transitions": stats["utd_new_transitions"],
            "fastdsac/utd/agent_slots": self.collection_slots,
            "fastdsac/utd/sampled_transitions": stats["utd_critic_updates"] * self.batch_size,
            "fastdsac/utd/batch_size": self.batch_size,
            "fastdsac/utd/update_credit": stats["update_credit"],
            "fastdsac/updates/actor_updates": stats["actor_updates"],
            "fastdsac/updates/critic_updates": stats["updates"],
            "fastdsac/updates/alpha_updates": stats["alpha_updates"],
            "fastdsac/updates/target_updates": stats["target_updates"],
            **(action_metrics or {}),
        }
        mfu_metrics = self.flop_utilization()
        logs.update(mfu_metrics)
        self.mfu = mfu_metrics.get("MFU")
        if self.target_utd is not None:
            logs["fastdsac/utd/target"] = self.target_utd
        if "per_beta" in stats:
            logs["fastdsac/per_beta"] = stats["per_beta"]
        self.logger.log(logs, self.global_step)
        self.print_dashboard()
        self.last_log_step = self.global_step
        self.last_log_time = time.time()
        self.profile.clear()


FASTDSAC_OPTIMIZERS = ("actor_optimizer", "q_optimizer", "alpha_optimizer")
FASTDSAC_SCHEDULERS = ("actor_scheduler", "q_scheduler", "alpha_scheduler")
FASTDSAC_BEST_MODEL_PATH = os.path.join("best_models", "best_fastdsac_model.pt")
FASTDSAC_WEIGHT_ARCHITECTURE = (
    "actor_hidden_dim", "critic_hidden_dim", "critic_backbone", "critic_obs_embed_dim",
    "critic_action_embed_dim", "compact_heads", "critic_head_layer_norm", "action_distribution", "two_scale_critic_enabled",
)


def fastdsac_model_state(args, learner, stats):
    from dataclasses import asdict

    return {
        "actor": learner.actor.state_dict(),
        **({"actor_target": learner.actor_target.state_dict()} if learner.actor_target is not None else {}),
        "critic": learner.qnet.state_dict(),
        "target_critic": learner.qnet_target.state_dict(),
        "log_alpha": learner.log_alpha.detach(),
        "config": args,
        "fastdsac_args": asdict(learner.args),
        "stats": {**stats, "losses": {name: float(value) for name, value in stats["losses"].items()}},
    }


def save_fastdsac_snapshot(args, learner, stats, milestone_steps):
    snapshots_dir = os.path.join(args["train"]["data_dir"], "snapshots")
    path = os.path.join(snapshots_dir, f"fastdsac_model_step_{milestone_steps:013d}.pt")
    save_atomic_snapshot(path, lambda: fastdsac_model_state(args, learner, stats))


def save_atomic_snapshot(path, model_state):
    import fcntl

    snapshots_dir = os.path.dirname(path)
    os.makedirs(snapshots_dir, exist_ok=True)
    directory_fd = os.open(snapshots_dir, os.O_RDONLY | os.O_DIRECTORY)
    try:
        # Serialize the existence check and replace for writers sharing the run directory.
        fcntl.flock(directory_fd, fcntl.LOCK_EX)
        if os.path.lexists(path):
            return
        tmp_path = path + ".tmp"
        try:
            torch.save(model_state(), tmp_path)
            os.replace(tmp_path, path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
    finally:
        os.close(directory_fd)


def save_fastdsac_checkpoint(args, learner, replay, collection_round, stats, monitor):
    run_dir = args["train"]["data_dir"]
    models_dir = os.path.join(run_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model = fastdsac_model_state(args, learner, stats)
    current_score = monitor.last_stats.get("score", -float("inf"))
    best_path = os.path.join(run_dir, FASTDSAC_BEST_MODEL_PATH)
    new_best = current_score > monitor.best_score
    best_score = current_score if new_best else monitor.best_score
    model_path = os.path.join(models_dir, "fastdsac_model.pt")
    torch.save(model, model_path + ".tmp")
    save_trainer_state = args["fastdsac"]["checkpoint_format"] == "full"
    if save_trainer_state:
        state_path = os.path.join(run_dir, "trainer_state.pt")
        state = {
            "best_score": best_score,
            "fastdsac_state_version": FASTDSAC_TRAINER_STATE_VERSION,
            "collection_round": collection_round,
            "model": model,
            "optimizers": {name: getattr(learner, name).state_dict() for name in FASTDSAC_OPTIMIZERS},
            "schedulers": {name: getattr(learner, name).state_dict() for name in FASTDSAC_SCHEDULERS},
            "scaler": learner.scaler.state_dict(),
            "meanstd": {name: learner.meanstd.get(name) for name in learner.meanstd.keys()},
            "target_entropy": learner.target_entropy_tensor,
            "replay": replay.checkpoint_state(),
            "rng_state": capture_rng_state(),
        }
        if learner.args.snapshot_interval_steps:
            state["last_snapshot_bucket"] = monitor.last_snapshot_bucket
        torch.save(state, state_path + ".tmp")
    if new_best or not os.path.isfile(best_path):
        os.makedirs(os.path.dirname(best_path), exist_ok=True)
        torch.save({**model, "best_score": current_score}, best_path + ".tmp")
        os.replace(best_path + ".tmp", best_path)
        monitor.best_score = best_score
        if new_best:
            print(f"New best FastDSAC model saved at round {collection_round} with score {current_score:.4f}")
    if save_trainer_state:
        os.replace(state_path + ".tmp", state_path)
    os.replace(model_path + ".tmp", model_path)
    return model_path


def load_fastdsac_weights(learner, model, *, warm_start_num_agents=None):
    opengigaflow.pytorch.load_policy_weights(learner.actor, model["actor"])
    if learner.actor_target is not None:
        if "actor_target" in model:
            opengigaflow.pytorch.load_policy_weights(learner.actor_target, model["actor_target"])
        else:
            learner.actor_target.load_state_dict(learner.actor.state_dict())
    opengigaflow.pytorch.load_policy_weights(learner.qnet, model["critic"])
    opengigaflow.pytorch.load_policy_weights(learner.qnet_target, model["target_critic"])
    with torch.no_grad():
        learner.log_alpha.copy_(model["log_alpha"])

    warm_start_agent_steps = 0
    if warm_start_num_agents is not None and os.environ.get("FASTDSAC_WARM_START_KEEP_STEPS", "").lower() in ("1", "true", "yes"):
        warm_start_agent_steps = int(model.get("stats", {}).get("agent_steps", 0))
        if warm_start_agent_steps > 0:
            learner.align_schedulers(warm_start_agent_steps // warm_start_num_agents)
    return warm_start_agent_steps


def restore_fastdsac_checkpoint(state, learner, replay, args):
    from dataclasses import asdict

    from opengigaflow.fast_dsac import BaseArgs, upgrade_legacy_optimizer_state

    model = state["model"]
    learner_args = asdict(learner.args)
    saved_args = asdict(BaseArgs.from_checkpoint(model["fastdsac_args"], model=model))
    saved_args["snapshot_interval_steps"] = learner_args["snapshot_interval_steps"]
    if not learner_args["compile"] and not saved_args["compile"]:
        saved_args = {**saved_args, "compile_mode": learner_args["compile_mode"]}
    if saved_args != learner_args:
        raise opengigaflow.APIUsageError("FastDSAC resume requires matching learner settings, including total_timesteps")
    for section in ("env", "vec", "policy"):
        if model["config"][section] != args[section]:
            raise opengigaflow.APIUsageError(f"FastDSAC resume requires the saved {section} configuration")

    for key in ("rollout_dtype", "normalize_rewards"):
        if model["config"]["train"][key] != args["train"][key]:
            raise opengigaflow.APIUsageError(f"FastDSAC resume requires the saved train.{key} setting")
    per = args["fastdsac"]["per"]
    saved_per = model["config"].get("fastdsac", {}).get("per", {"enabled": False})
    if per["enabled"] != saved_per["enabled"] or (per["enabled"] and per != saved_per):
        raise opengigaflow.APIUsageError("FastDSAC resume requires matching PER settings")

    load_fastdsac_weights(learner, model)

    legacy_parameters = {
        "actor_optimizer": learner.actor.parameters, "q_optimizer": learner.qnet.parameters,
        "alpha_optimizer": lambda: [learner.log_alpha],
    }
    for name, optimizer_state in state["optimizers"].items():
        # Pre-grouping checkpoints stored a single AdamW group per optimizer.
        optimizer_state = upgrade_legacy_optimizer_state(
            getattr(learner, name), optimizer_state, legacy_parameters[name]()
        )
        for group in optimizer_state["param_groups"]:
            for key in ("lr", "initial_lr"):
                if isinstance(group.get(key), torch.Tensor):
                    group[key] = group[key].to(learner.device)
        getattr(learner, name).load_state_dict(optimizer_state)

    for name, scheduler_state in state["schedulers"].items():
        num_groups = len(getattr(learner, name).optimizer.param_groups)
        for key in ("base_lrs", "_last_lr"):
            values = scheduler_state[key]
            if len(values) == 1 and num_groups > 1:
                values = values * num_groups
            scheduler_state[key] = [
                value.to(learner.device).clone() if isinstance(value, torch.Tensor) else value for value in values
            ]
        if isinstance(scheduler_state["eta_min"], torch.Tensor):
            scheduler_state["eta_min"] = scheduler_state["eta_min"].to(learner.device)
        getattr(learner, name).load_state_dict(scheduler_state)
    learner.scaler.load_state_dict(state["scaler"])
    for name, value in state["meanstd"].items():
        if value is not None:
            learner.meanstd[name] = value.to(learner.device)
    replay.restore_checkpoint_state(state["replay"])
    restore_rng_state(state["rng_state"])
    stats = model["stats"]
    if "target_entropy" in state:
        learner.target_entropy_tensor.copy_(state["target_entropy"])
    elif stats["updates"]:
        learner.target_entropy_tensor.fill_(learner.args.current_target_entropy(
            learner.target_entropy, stats["agent_steps"]
        ))
    stats.setdefault("update_credit", 0.0)
    stats.setdefault("actor_updates", stats["updates"] // 2)
    stats.setdefault("alpha_updates", stats["actor_updates"])
    stats.setdefault("target_updates", stats["updates"])
    return state["collection_round"], stats


def run_fastdsac(collector, replay, learner, monitor, config, start_round, stop_round, stats, demo=None):
    args = learner.args
    if learner.asymmetric_obs or learner.update_stats is not None:
        raise opengigaflow.APIUsageError(
            "FastDSAC Drive collection requires symmetric observations and disabled running reward normalization"
        )

    num_agents = collector.vecenv.num_agents
    groups = num_agents // collector.vecenv.agents_per_batch
    per = config["fastdsac"]["per"]
    priority_feedback = replay.update_priorities if per["enabled"] else None
    if demo is not None:
        from opengigaflow.fast_dsac import current_demo_ratio, sample_mixed_replay, update_mixed_priorities
        if per["enabled"]:
            def priority_feedback(batch, errors):
                update_mixed_priorities(replay, batch, errors)
    if start_round == stop_round:
        return

    from opengigaflow.ocean.drive import binding as drive_binding

    vecenv = collector.vecenv
    action_low = torch.as_tensor(collector.action_space.low, device=collector.device)
    action_high = torch.as_tensor(collector.action_space.high, device=collector.device)
    collect_affinity = hasattr(vecenv, "bind_driver_thread")
    timing_stream = torch.cuda.current_stream(collector.device) if monitor.peak_flops_per_second is not None else None
    step_base = int(replay.step_ids.max().item()) + 1 if (args.num_steps > 1 or args.replay_compact_next_obs) and start_round else -1
    collector.reset(config["train"]["seed"], step_base=step_base)
    profile = monitor.profile
    log_interval_seconds = config["fastdsac"].get("log_interval_seconds", FASTDSAC_LOG_INTERVAL_SECONDS)
    snapshot_interval_steps = args.snapshot_interval_steps
    next_snapshot_steps = (
        (monitor.last_snapshot_bucket + 1) * snapshot_interval_steps if snapshot_interval_steps else None
    )
    for round_index in range(start_round, stop_round + 1):
        if collector.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()

        global_step = round_index - 1
        should_log = round_index > start_round and (
            round_index == stop_round or time.time() > monitor.last_log_time + log_interval_seconds
        )
        action_moments = None
        action_count = 0
        new_transitions = 0
        if round_index > start_round:
            profile("eval", global_step)
        events = None
        if timing_stream is not None and round_index > start_round:
            events = tuple(torch.cuda.Event(enable_timing=True) for _ in range(3))
            events[0].record(timing_stream)
        if collect_affinity:
            vecenv.bind_driver_thread()
        try:
            for group_index in range(groups):
                if round_index > start_round:
                    profile("eval_receive", global_step, nest=group_index == 0)
                observations, ids, transitions, infos = collector.receive()
                if round_index > start_round:
                    profile("eval_replay", global_step)
                accumulate_training_infos(monitor.env_metric_sums, infos)
                if ids.size:
                    replay.extend(ids, transitions)
                    new_transitions += ids.size
                    stats["valid_transitions"] += ids.size
                    if should_log:
                        action_count += ids.size
                        moments = fastdsac_drive_action_moments(transitions, action_low, action_high, drive_binding)
                        action_moments = moments if action_moments is None else action_moments + moments
                if round_index > start_round:
                    profile("eval_action", global_step)
                send_fastdsac_actions(collector, learner, observations)
        finally:
            if collect_affinity:
                vecenv.release_driver_thread()

        if round_index > start_round:
            if events is not None:
                events[1].record(timing_stream)
            if profile.stack:
                profile.end()
            profile("train", global_step)
            stats["agent_steps"] += num_agents
            stats["utd_new_transitions"] = new_transitions
            stats["utd_critic_updates"] = 0
            if round_index > args.warmup_rounds and stats["valid_transitions"]:
                effective_transitions = new_transitions
                if args.replay_prescreen_adaptive_utd:
                    candidate_ids, candidate_positions = replay.prescreen_candidates(args.batch_size)
                    diagnostics = replay.candidate_diagnostics(candidate_ids, candidate_positions, update_ema=True)
                    replay.utd_scale.copy_(diagnostics["prescreen_kept_fraction"].clamp_min(args.replay_prescreen_min_utd_scale))
                    effective_transitions *= replay.utd_scale.item()
                updates, stats["update_credit"] = args.critic_budget(effective_transitions, stats["update_credit"])
                logs = None
                if priority_feedback is not None and updates:
                    anneal_steps = config["fastdsac"]["per_beta_anneal_steps"]
                    progress = (
                        round_index / args.total_rounds if anneal_steps is None
                        else min(1.0, stats["agent_steps"] / anneal_steps)
                    )
                    stats["per_beta"] = per["beta0"] + (1.0 - per["beta0"]) * progress
                actor_log_index = None
                if should_log:
                    actor_log_index = next((
                        index for index in reversed(range(updates))
                        if learner.update_schedule(global_step, index, stats["updates"] + index + 1)[0]
                    ), None)
                for update_index in range(updates):
                    profile("train_sample", global_step, nest=update_index == 0)
                    schedule = learner.update_schedule(global_step, update_index, stats["updates"] + 1)
                    actor_observations = None
                    td_feedback = None
                    prescreen_diag = {}
                    if demo is not None:
                        ratio = current_demo_ratio(config["fastdsac"]["demo_replay"], stats["agent_steps"])
                        batch = sample_mixed_replay(
                            replay, demo, args.batch_size, ratio,
                            stats["per_beta"] if per["enabled"] else None,
                        )
                    elif args.replay_prescreen_enabled:
                        batch, coordinates, actor_observations, prescreen_diag = replay.sample_prescreened(
                            args.batch_size, need_actor_batch=schedule[0] or schedule[1],
                            log_diagnostics=should_log and update_index == updates - 1,
                        )
                        def td_feedback(scores):
                            replay.update_cached_z(*coordinates, scores)
                    elif priority_feedback is None:
                        batch = replay.sample(args.batch_size)
                    else:
                        batch = replay.sample(args.batch_size, stats["per_beta"])
                    batch_count = batch.batch_size[0]
                    stats["sampled_transitions"] += batch_count
                    profile("train_update", global_step)
                    actor_due, alpha_due, target_due = schedule
                    logs = learner.update(
                        batch, global_step, update_index, logs, priority_feedback=priority_feedback,
                        log_target=should_log and update_index == updates - 1,
                        log_actor=update_index == actor_log_index,
                        schedule=schedule, agent_steps=stats["agent_steps"],
                        actor_observations=actor_observations, td_feedback=td_feedback,
                        collect_metrics=should_log,
                    )
                    if logs is not None and prescreen_diag:
                        logs.update(prescreen_diag)
                    del batch
                    stats["updates"] += 1
                    stats["utd_critic_updates"] += 1
                    stats["actor_updates"] += int(actor_due)
                    stats["alpha_updates"] += int(alpha_due)
                    stats["target_updates"] += int(target_due)
                    if events is not None:
                        flops_per_transition = monitor.critic_flops_per_transition
                        if actor_due:
                            flops_per_transition += monitor.actor_flops_per_transition
                        monitor.update_flops += batch_count * flops_per_transition
                if should_log and not updates:
                    stats["losses"] = {}
                if logs is not None:
                    if demo is not None:
                        for name, value in stats["losses"].items():
                            if name.startswith(("demo/", "online/")) and name not in logs:
                                logs[name] = value
                    stats["losses"] = logs
                    profile("train_misc", global_step)
                if updates:
                    learner.step_schedulers(
                        critic=True,
                        actor=stats["actor_updates"] > 0,
                        alpha=stats["alpha_updates"] > 0,
                    )
            if events is not None:
                events[2].record(timing_stream)
                monitor.round_events.append(events)
            if profile.stack:
                profile.end()
            action_metrics = {}
            if action_moments is not None:
                clipped, raw_sq, executed_sq, jerk_sq, accel_sq, observed = action_moments.tolist()
                accel_scales = (drive_binding.ACCEL_LONG_NORM, drive_binding.ACCEL_LAT_NORM)
                for i, axis in enumerate(("long", "lat")):
                    action_metrics[f"fastdsac/action_clip_fraction_{axis}"] = clipped[i] / action_count
                    action_metrics[f"fastdsac/action_raw_rms_{axis}"] = math.sqrt(raw_sq[i] / action_count)
                    action_metrics[f"fastdsac/action_executed_rms_{axis}"] = math.sqrt(executed_sq[i] / action_count)
                    action_metrics[f"fastdsac/jerk_command_rms_{axis}_mps3"] = math.sqrt(jerk_sq[i] / action_count)
                    if observed[i]:
                        accel_rms = math.sqrt(accel_sq[i] / observed[i]) * accel_scales[i]
                        action_metrics[f"fastdsac/accel_delta_rms_{axis}_mps2"] = accel_rms
                        action_metrics[f"fastdsac/observed_jerk_rms_{axis}_mps3"] = accel_rms / config["env"]["dt"]
            monitor.report(round_index, stats, should_log=should_log, action_metrics=action_metrics)
            if next_snapshot_steps is not None and stats["agent_steps"] >= next_snapshot_steps:
                current_bucket = stats["agent_steps"] // snapshot_interval_steps
                save_fastdsac_snapshot(config, learner, stats, current_bucket * snapshot_interval_steps)
                monitor.last_snapshot_bucket = current_bucket
                next_snapshot_steps = (current_bucket + 1) * snapshot_interval_steps
            if round_index < stop_round and round_index % config["train"]["checkpoint_interval"] == 0:
                save_fastdsac_checkpoint(config, learner, replay, round_index, stats, monitor)


def summarize_fastdsac_budget(learner_args, num_agents):
    """Compute per-round replay ratio, total capacity, and warmup agent-steps."""
    if learner_args.utd is not None:
        expected_updates_per_round = learner_args.utd * num_agents / learner_args.batch_size
    else:
        expected_updates_per_round = float(learner_args.num_updates)
    effective_replay_ratio = (
        expected_updates_per_round * learner_args.batch_size / num_agents if num_agents > 0 else 0.0
    )
    return {
        "expected_updates_per_round": expected_updates_per_round,
        "effective_replay_ratio": effective_replay_ratio,
        "total_replay_capacity": num_agents * learner_args.buffer_size,
        "warmup_agent_steps": learner_args.warmup_rounds * num_agents,
    }


def resolve_fastdsac_settings(config, defaults):
    per = config["per"]
    for alias, field in (("use_per", "enabled"), ("per_alpha", "alpha"), ("per_beta", "beta0"), ("per_eps", "epsilon")):
        if config[alias] is not None:
            per[field] = config[alias]

    from opengigaflow.fast_dsac import validate_prescreen_settings, validate_rollout_noise_settings
    validate_prescreen_settings(config)
    validate_rollout_noise_settings(config)
    settings = {}
    for field in (
        "rollout_noise_scale_min", "rollout_noise_scale_max", "rollout_noise_schedule",
        "actor_q_norm_mode", "actor_q_norm_min_scale", "actor_kl_coef", "actor_target_tau",
    ):
        settings[field] = config.get(field, getattr(defaults, field))
    for field in (
        "utd", "num_updates", "batch_size", "buffer_size", "learning_starts", "actor_hidden_dim", "critic_hidden_dim",
        "actor_update_interval", "alpha_update_interval", "target_update_interval",
        "gamma", "bias", "initial_alpha", "auto_alpha", "target_entropy", "target_entropy_end",
        "target_entropy_anneal_steps", "target_entropy_anneal_start_frac", "reward_scale", "sigma_ema_decay",
        "action_distribution", "critic_clip_actions", "critic_backbone", "compact_heads", "critic_head_layer_norm", "replay_compact_next_obs", "weight_decay",
        "two_scale_critic_enabled", "two_scale_event_threshold", "two_scale_dense_bias", "two_scale_dense_loss_weight",
        "critic_pal_enabled", "critic_pal_alpha", "critic_pal_min_td", "critic_pal_max_weight",
        "replay_prescreen_enabled",
        "replay_prescreen_oversample_factor",
        "replay_prescreen_leak_fraction",
        "replay_prescreen_keep_events",
        "replay_prescreen_event_reward_threshold",
        "replay_prescreen_adaptive_utd",
        "replay_prescreen_ema_beta",
        "replay_prescreen_threshold_scale",
        "replay_prescreen_min_utd_scale",
        "critic_td_filter_enabled", "critic_td_filter_drop_fraction", "critic_td_filter_leak_fraction",
        "critic_td_filter_keep_events", "critic_td_filter_event_reward_threshold",
    ):
        if config[field] is not None:
            settings[field] = config[field]
    for field in ("critic_obs_embed_dim", "critic_action_embed_dim"):
        settings[field] = 0 if config[field] is None else config[field]
    for first, alias, field in (
        ("num_steps", "n_step", "num_steps"), ("v_min", "qf_min", "v_min"), ("v_max", "qf_max", "v_max"),
        ("actor_learning_rate", "actor_lr", "actor_learning_rate"),
    ):
        value = config[first] if config[alias] is None else config[alias]
        if value is not None:
            settings[field] = value
    for name, field in (("min", "std_min"), ("max", "std_max"), ("init", "log_std_init")):
        key = f"log_std_{name}"
        settings[field] = config[key] if config[f"{key}_by_action"] is None else config[f"{key}_by_action"]
    settings["policy_noise"] = None if config["policy_noise"] in (None, 0, 0.0) else config["policy_noise"]
    for key, field in (("target_tau", "tau"), ("critic_lr", "critic_learning_rate"), ("alpha_lr", "alpha_lr")):
        if config[key] is not None:
            settings[field] = config[key]
    for opt in ("actor", "critic", "alpha"):
        for parameter in ("beta1", "beta2", "eps", "weight_decay", "max_grad_norm"):
            key = f"{opt}_{parameter}"
            if config[key] is not None:
                settings[key] = config[key]
        start_field = f"{opt}_learning_rate" if opt != "alpha" else "alpha_lr"
        end = config[f"{opt}_lr_end"]
        if end is None:
            end = settings.get(start_field)
        if end is not None:
            settings[f"{opt}_learning_rate_end"] = end
    if "alpha_learning_rate_end" not in settings:
        settings["alpha_learning_rate_end"] = defaults.actor_learning_rate_end
    if settings.get("alpha_lr") is None:
        settings["alpha_lr"] = defaults.critic_learning_rate
    return settings


def train_fastdsac(args, logger=None):
    from dataclasses import asdict, replace

    from opengigaflow.fast_dsac import BaseArgs, FastDSACReplay, CachedTDFastDSACReplay, PrioritizedFastDSACReplay, DemoReplayBuffer, resolve_weight_decay

    args = normalize_opengigaflow_config(args, "FastDSAC training")
    validate_opengigaflow_config(args, "FastDSAC training")
    validate_opengigaflow_resources(args, "FastDSAC training")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise opengigaflow.APIUsageError("FastDSAC training currently supports one process")
    train_config = args["train"]
    fastdsac_config = args["fastdsac"]
    defaults = BaseArgs()
    run_dir = train_config["data_dir"]
    resume_path = train_config["resume_state_path"]
    weights_path = args["load_model_path"]
    if resume_path and weights_path:
        raise opengigaflow.APIUsageError("Choose either load_model_path or train.resume_state_path")
    if not resume_path and not weights_path:
        local_state = os.path.join(run_dir, "trainer_state.pt")
        if os.path.isfile(local_state):
            resume_path = local_state
    state = None
    if resume_path:
        state = torch.load(resume_path, map_location="cpu", weights_only=False, mmap=True)
        state_version = state.get("fastdsac_state_version") if isinstance(state, dict) else None
        if state_version == 1:
            raise opengigaflow.APIUsageError(
                "This FastDSAC trainer state stores clipped replay actions. "
                "Start a new run with a fresh replay buffer for policy actions."
            )
        if state_version not in (2, FASTDSAC_TRAINER_STATE_VERSION):
            raise opengigaflow.APIUsageError(f"Not a supported FastDSAC trainer state: {resume_path}")

    weights = None
    if weights_path:
        weights = torch.load(weights_path, map_location="cpu", weights_only=True, mmap=True)
        if not isinstance(weights, dict) or not {
            "actor", "critic", "target_critic", "log_alpha", "fastdsac_args", "config",
        }.issubset(weights):
            raise opengigaflow.APIUsageError(f"Not a FastDSAC weights checkpoint: {weights_path}")

    width_fields = ("actor_hidden_dim", "critic_hidden_dim")
    embed_fields = ("critic_obs_embed_dim", "critic_action_embed_dim")
    network_fields = (*width_fields, *embed_fields, "critic_backbone", "compact_heads", "critic_head_layer_norm", "replay_compact_next_obs", "two_scale_critic_enabled")
    explicit = {arg.partition("=")[0].lstrip("+") for arg in sys.argv[1:] if "=" in arg}
    width_source = {key: "CLI" if f"fastdsac.{key}" in explicit else "fastdsac config" for key in width_fields}
    saved_args = None
    if state is not None:
        model = state["model"]
        saved_settings = model["fastdsac_args"]
        saved_args = BaseArgs.from_checkpoint(saved_settings, model=model)
        saved_config = model["config"]["fastdsac"]
        default_config = load_config(ENV_NAME, [])["fastdsac"]
        for key in network_fields:
            saved_value = getattr(saved_args, key)
            current = fastdsac_config[key]
            default_value = default_config[key]
            if key in embed_fields:
                current = 0 if current is None else current
                default_value = 0 if default_value is None else default_value
            if current != saved_value and (current != default_value or f"fastdsac.{key}" in explicit):
                raise opengigaflow.APIUsageError(f"FastDSAC resume requires {key}={saved_value} from the checkpoint")
            fastdsac_config[key] = saved_value
            if key in width_fields:
                width_source[key] = "checkpoint settings" if key in saved_settings else "checkpoint weights"
        if fastdsac_config["snapshot_interval_steps"] is None and "fastdsac.snapshot_interval_steps" not in explicit:
            fastdsac_config["snapshot_interval_steps"] = saved_args.snapshot_interval_steps
        for key, value in saved_config.items():
            if key in (
                "checkpoint_format", "log_interval_seconds", "snapshot_interval_steps", "per", *network_fields,
            ) or key not in fastdsac_config:
                continue
            current = fastdsac_config[key]
            saved_value = value
            default_value = default_config[key]
            if key == "policy_noise":
                current = None if current in (None, 0, 0.0) else current
                saved_value = None if saved_value in (None, 0, 0.0) else saved_value
                default_value = None if default_value in (None, 0, 0.0) else default_value
            if current != saved_value and (current != default_value or f"fastdsac.{key}" in explicit or any(name.startswith(f"fastdsac.{key}.") for name in explicit)):
                raise opengigaflow.APIUsageError(f"FastDSAC resume requires the saved fastdsac.{key} setting")
            fastdsac_config[key] = saved_value
        saved_per = saved_config["per"]
        for key, value in saved_per.items():
            current = fastdsac_config["per"][key]
            if current != value and (current != default_config["per"][key] or f"fastdsac.per.{key}" in explicit):
                raise opengigaflow.APIUsageError(f"FastDSAC resume requires the saved fastdsac.per.{key} setting")
            fastdsac_config["per"][key] = value
        for key in fastdsac_config.keys() - saved_config.keys() - set(network_fields) - {"log_interval_seconds"}:
            if fastdsac_config[key] != default_config[key]:
                raise opengigaflow.APIUsageError(f"FastDSAC resume requires the saved fastdsac.{key} setting")
        fastdsac_config["backbone_layer_norm"] = state["model"]["config"]["policy"]["backbone_layer_norm"]
    args["policy"]["backbone_layer_norm"] = fastdsac_config["backbone_layer_norm"]

    device = torch_device(train_config["device"])
    seed = train_config["seed"]
    if seed is None:
        seed = state["model"]["fastdsac_args"]["seed"] if state is not None else time.time_ns() & 0xFFFFFFFF
    torch_seed, env_seed = derive_rank_seeds(args["vec"]["seed"], seed, 1, 0)
    use_cuda = is_cuda_device(device)
    cpus_bound = use_cuda and bind_process_to_gpu_numa_node(torch.device(device).index or 0)
    torch.manual_seed(torch_seed)
    vecenv = load_env(args, seed=env_seed, pin_workers=cpus_bound)
    monitor = None
    model_path = None
    try:
        if use_cuda and hasattr(vecenv, "pin_observations"):
            with torch.cuda.device(device):
                vecenv.pin_observations()
        per = fastdsac_config["per"]
        target_agent_steps = fastdsac_config["total_timesteps"]
        if target_agent_steps is None:
            if saved_args is None:
                target_agent_steps = train_config["total_timesteps"]
            elif "total_rounds" in state["model"]["fastdsac_args"]:
                target_agent_steps = (
                    state["model"]["config"]["fastdsac"]["total_timesteps"]
                    or state["model"]["config"]["train"]["total_timesteps"]
                )
            else:
                target_agent_steps = saved_args.total_rounds * saved_args.num_envs
        total_rounds = (target_agent_steps + vecenv.num_agents - 1) // vecenv.num_agents
        fastdsac_config["total_timesteps"] = target_agent_steps
        learner_settings = resolve_fastdsac_settings(fastdsac_config, defaults) if saved_args is None else {}
        if weights is not None:
            learner_settings["weights_warm_start"] = True
        learner_args = replace(
            defaults if saved_args is None else saved_args,
            **learner_settings,
            demo_bc_weight=fastdsac_config["demo_replay"]["bc_weight"] if fastdsac_config["demo_replay"]["enabled"] else 0.0,
            demo_bc_q_filter=fastdsac_config["demo_replay"]["bc_q_filter"],
            demo_bc_loss_type=fastdsac_config["demo_replay"]["bc_loss_type"],
            snapshot_interval_steps=fastdsac_config["snapshot_interval_steps"],
            num_envs=vecenv.num_agents,
            total_rounds=total_rounds,
            seed=seed,
            cuda=use_cuda,
            amp=train_config["precision"] == "bfloat16",
            compile=train_config["compile"],
            compile_mode=train_config["compile_mode"],
            obs_normalization=False,
            use_grad_norm_clipping=True,
            max_grad_norm=train_config["max_grad_norm"],
        )
        if weights is not None:
            checkpoint_args = BaseArgs.from_checkpoint(weights["fastdsac_args"], model=weights)
            for key in FASTDSAC_WEIGHT_ARCHITECTURE:
                current = getattr(learner_args, key)
                saved = getattr(checkpoint_args, key)
                if current != saved:
                    raise opengigaflow.APIUsageError(
                        f"FastDSAC weights require fastdsac.{key}={saved!r}, got {current!r}"
                    )
            saved_norm = weights["config"]["policy"]["backbone_layer_norm"]
            if args["policy"]["backbone_layer_norm"] != saved_norm:
                raise opengigaflow.APIUsageError(
                    f"FastDSAC weights require fastdsac.backbone_layer_norm={saved_norm!r}, "
                    f"got {args['policy']['backbone_layer_norm']!r}"
                )
        num_steps, gamma = learner_args.num_steps, learner_args.gamma
        fastdsac_config["batch_size"] = learner_args.batch_size

        if num_steps > learner_args.buffer_size:
            raise opengigaflow.APIUsageError("fastdsac.num_steps must not exceed the replay buffer size")
        collector = FastDSACCollector(vecenv, device, track_steps=num_steps > 1 or learner_args.replay_compact_next_obs)
        if learner_args.rollout_noise_scale_min is not None:
            # BaseArgs.num_envs counts agent slots; each Drive worker owns a contiguous block.
            vector_env_count = vecenv.num_agents // vecenv.driver_env.num_agents
            collector.rollout_noise = build_fastdsac_rollout_noise(vecenv.num_agents, vector_env_count, learner_args, device)
        n_obs = vecenv.single_observation_space.shape[0]
        n_act = vecenv.single_action_space.shape[0]
        observation_dtype = getattr(torch, train_config["rollout_dtype"])
        observation_bytes = torch.finfo(observation_dtype).bits // 8
        float_bytes = torch.finfo(torch.float32).bits // 8
        flag_bytes = torch.iinfo(torch.int64).bits // 8
        replay_bytes = vecenv.num_agents * (
            learner_args.buffer_size * (2 * n_obs * observation_bytes + (n_act + 1) * float_bytes + 2 * flag_bytes)
            + 2 * flag_bytes
        )
        if learner_args.replay_compact_next_obs:
            slots = vecenv.num_agents * learner_args.buffer_size
            capacity = max(vecenv.num_agents * 2, int(slots * 0.04))
            replay_bytes += -slots * (n_obs * observation_bytes + 2 * flag_bytes) + slots * (2 + 4)
            replay_bytes += (vecenv.num_agents + capacity) * n_obs * observation_bytes + capacity * flag_bytes + flag_bytes
            if num_steps == 1:
                replay_bytes += slots * flag_bytes
        if num_steps > 1:
            replay_bytes += vecenv.num_agents * learner_args.buffer_size * flag_bytes + num_steps * (flag_bytes + float_bytes)
        if per["enabled"]:
            replay_bytes += (vecenv.num_agents * learner_args.buffer_size + 1) * float_bytes
        if learner_args.replay_prescreen_enabled:
            replay_bytes += vecenv.num_agents * learner_args.buffer_size * (float_bytes + 1)
        free_bytes = torch.cuda.mem_get_info(device)[0] if is_cuda_device(device) else psutil.virtual_memory().available
        if replay_bytes >= free_bytes:
            raise opengigaflow.APIUsageError(
                f"FastDSAC replay requires {replay_bytes / 2**30:.2f} GiB, "
                f"only {free_bytes / 2**30:.2f} GiB are free. Set fastdsac.buffer_size."
            )

        learner = drive_torch.build_fastdsac_drive(vecenv.driver_env, args["policy"], learner_args, device)
        warm_start_agent_steps = 0
        if weights is not None:
            try:
                warm_start_agent_steps = load_fastdsac_weights(
                    learner, weights, warm_start_num_agents=vecenv.num_agents
                )
            except RuntimeError as exc:
                raise opengigaflow.APIUsageError(f"Incompatible FastDSAC weights {weights_path}: {exc}") from exc
            del weights
            print(
                f"Loaded FastDSAC weights from {weights_path}: warmup_rounds={learner_args.warmup_rounds}, "
                f"actor_lr={learner.actor_optimizer.param_groups[0]['lr'].item():.8g}, "
                f"critic_lr={learner.q_optimizer.param_groups[0]['lr'].item():.8g}, "
                f"alpha_lr={learner.alpha_optimizer.param_groups[0]['lr'].item():.8g}, "
                f"warm_start_agent_steps={warm_start_agent_steps:,}, "
                f"target_agent_steps={target_agent_steps:,}. "
                "Learning-rate and target-entropy annealing start after replay warmup."
            )
        replay_args = (vecenv.num_agents, learner_args.buffer_size, n_obs, n_act, device)
        replay_options = dict(
            observation_dtype=observation_dtype, n_steps=num_steps, gamma=learner_args.gamma,
            replay_compact_next_obs=learner_args.replay_compact_next_obs,
            two_scale_critic_enabled=learner_args.two_scale_critic_enabled,
            two_scale_event_threshold=learner_args.two_scale_event_threshold,
            reward_transform=normalize_training_rewards if train_config["normalize_rewards"] else None,
        )
        demo = None
        demo_config = fastdsac_config["demo_replay"]
        if demo_config["enabled"]:
            if learner_args.replay_prescreen_enabled:
                raise ValueError("Demo replay cannot be combined with replay prescreen")
            demo = DemoReplayBuffer(
                demo_config["path"], n_obs=n_obs, n_act=n_act, dt=args["env"]["dt"],
                n_steps=num_steps, gamma=gamma, device=device,
                action_distribution=learner_args.action_distribution,
                max_transitions=demo_config["max_transitions"],
                storage_device=demo_config["storage_device"],
                reward_transform=replay_options["reward_transform"],
                two_scale_critic_enabled=learner_args.two_scale_critic_enabled,
                two_scale_event_threshold=learner_args.two_scale_event_threshold,
            )
        if learner_args.replay_prescreen_enabled:
            replay = CachedTDFastDSACReplay(*replay_args, prescreen_args=learner_args, **replay_options)
        elif per["enabled"]:
            replay = PrioritizedFastDSACReplay(*replay_args, per=per, **replay_options)
        else:
            replay = FastDSACReplay(*replay_args, **replay_options)
        start_round = 0
        best_score = -float("inf")
        best_path = os.path.join(os.path.abspath(run_dir), FASTDSAC_BEST_MODEL_PATH)
        if os.path.isfile(best_path):
            best_score = torch.load(best_path, map_location="cpu", weights_only=True, mmap=True)["best_score"]
        stats = dict(agent_steps=warm_start_agent_steps, valid_transitions=0, sampled_transitions=0, updates=0, losses={},
                     update_credit=0.0, actor_updates=0, alpha_updates=0, target_updates=0)
        last_snapshot_bucket = (
            warm_start_agent_steps // learner_args.snapshot_interval_steps
            if warm_start_agent_steps and learner_args.snapshot_interval_steps
            else 0
        )
        if state is not None:
            start_round, stats = restore_fastdsac_checkpoint(state, learner, replay, args)
            if learner_args.snapshot_interval_steps:
                last_snapshot_bucket = stats["agent_steps"] // learner_args.snapshot_interval_steps
                if saved_args.snapshot_interval_steps == learner_args.snapshot_interval_steps:
                    last_snapshot_bucket = state.get("last_snapshot_bucket", last_snapshot_bucket)
            state_best_score = state.get("best_score", -float("inf"))
            del state
            saved_best = os.path.join(os.path.dirname(os.path.abspath(resume_path)), FASTDSAC_BEST_MODEL_PATH)
            if saved_best != best_path and os.path.isfile(saved_best):
                best_model = torch.load(saved_best, map_location="cpu", weights_only=True, mmap=True)
                saved_best_score = best_model["best_score"]
                del best_model
                if not os.path.isfile(best_path) or saved_best_score > best_score:
                    os.makedirs(os.path.dirname(best_path), exist_ok=True)
                    shutil.copyfile(saved_best, best_path + ".tmp")
                    os.replace(best_path + ".tmp", best_path)
                best_score = max(best_score, saved_best_score)
            best_score = max(best_score, state_best_score)
            print(f"Resumed FastDSAC from {resume_path}: round={start_round}, agent_steps={stats['agent_steps']}")

        stop_round = learner_args.total_rounds
        if train_config["stop_after_epochs"] is not None:
            stop_round = min(stop_round, start_round + train_config["stop_after_epochs"])

        args["git"] = _get_git_metadata()
        _save_experiment_config(args, run_dir)
        logger = make_training_logger(args, logger)
        logger = logger if logger is not None else NoLogger(args)
        resolved = asdict(learner_args)
        resolved.update(
            per=per,
            per_beta_anneal_steps=fastdsac_config["per_beta_anneal_steps"] or target_agent_steps,
            train_normalize_rewards=train_config["normalize_rewards"],
            head_width_source=width_source,
            network=drive_torch.describe_fastdsac_network(learner),
        )
        for opt in ("actor", "critic", "alpha"):
            # Report the decay actually applied to matrix weights (alpha defaults to 0.0, never the shared value).
            resolved[f"{opt}_weight_decay"] = resolve_weight_decay(learner_args, opt)
            if resolved[f"{opt}_max_grad_norm"] is None:
                resolved[f"{opt}_max_grad_norm"] = learner_args.max_grad_norm
        resolved["no_weight_decay_parameters"] = "bias, LayerNorm/normalization affine and all 1D parameters"
        if resolved["alpha_lr"] is None:
            resolved["alpha_lr"] = learner_args.critic_learning_rate
        if resolved["alpha_learning_rate_end"] is None:
            resolved["alpha_learning_rate_end"] = learner_args.actor_learning_rate_end
        resolved["target_entropy"] = learner.target_entropy
        budget = summarize_fastdsac_budget(learner_args, vecenv.num_agents)
        resolved["budget"] = budget
        print(
            "FastDSAC budget: "
            f"effective_replay_ratio={budget['effective_replay_ratio']:.3f}x, "
            f"expected_updates_per_round={budget['expected_updates_per_round']:.2f}, "
            f"total_replay_capacity={budget['total_replay_capacity']:,}, "
            f"warmup_agent_steps={budget['warmup_agent_steps']:,}"
        )
        if budget["effective_replay_ratio"] < 1.0:
            print(
                f"WARNING: FastDSAC effective_replay_ratio={budget['effective_replay_ratio']:.3f}x < 1.0 "
                f"(num_agents={vecenv.num_agents}, batch_size={learner_args.batch_size}, "
                f"expected_updates_per_round={budget['expected_updates_per_round']:.2f}). "
                "Most transitions will be overwritten before being trained once. "
                "Lower vec.num_envs / env.num_agents or set fastdsac.utd >= 1.0.",
                file=sys.stderr,
            )
        print("Resolved FastDSAC config:", json.dumps(resolved, sort_keys=True))
        logger.log_config({"resolved_fastdsac_args": resolved})
        monitor = FastDSACMonitor(args, collector, learner, logger)
        monitor.epoch = start_round
        monitor.global_step = monitor.last_log_step = stats["agent_steps"]
        monitor.last_updates = stats["updates"]
        monitor.last_snapshot_bucket = last_snapshot_bucket
        monitor.best_score = best_score
        monitor.print_dashboard(clear=True)
        demo_options = {"demo": demo} if demo is not None else {}
        run_fastdsac(collector, replay, learner, monitor, args, start_round, stop_round, stats, **demo_options)
        stats["losses"] = {name: float(value) for name, value in stats["losses"].items()}
        print(f"FastDSAC: {stats}")

        latest_model_path = save_fastdsac_checkpoint(args, learner, replay, stop_round, stats, monitor)
        checkpoint_path = os.path.join(run_dir, "fastdsac_model.pt")
        shutil.copyfile(latest_model_path, checkpoint_path + ".tmp")
        os.replace(checkpoint_path + ".tmp", checkpoint_path)
        model_path = checkpoint_path
        return stats
    finally:
        if monitor is not None:
            monitor.utilization.stop()
        try:
            vecenv.close()
        finally:
            if logger is not None:
                logger.close(model_path)


def train(env_name, args=None, vecenv=None, policy=None, logger=None):
    args = args or load_config(env_name)
    if args.get("fastdsac", {}).get("enabled", False):
        return train_fastdsac(args, logger=logger)
    if args["load_model_path"] and args["train"]["resume_state_path"]:
        raise opengigaflow.APIUsageError("Choose either load_model_path or train.resume_state_path")

    # fine-tuning keeps the checkpoint's network and observation layout; rewards, maps and sim mode are this run's
    checkpoint_run_dir = None
    if args["load_model_path"]:
        checkpoint_dir = os.path.dirname(os.path.abspath(args["load_model_path"]))
        checkpoint_run_dir = checkpoint_dir if os.path.isfile(os.path.join(checkpoint_dir, "trainer_state.pt")) else (
            drive_benchmark.resolve_run_dir(args["load_model_path"])
        )
        config_yaml_path = os.path.join(checkpoint_run_dir, "config.yaml")
        if os.path.exists(config_yaml_path):
            print(f"Found config.yaml at {config_yaml_path}. Merging with defaults...")
            yaml_config = drive_arch.load_checkpoint_config(config_yaml_path)
            if isinstance(yaml_config.get("policy"), dict):
                args["policy"].update(yaml_config["policy"])
            if isinstance(yaml_config.get("env"), dict):
                checkpoint_env = yaml_config["env"]
                # a config saved before this obs column existed carries no key: that policy has no such column
                args["env"]["obs_traffic_light_yellow_remaining"] = False
                args["env"].update({key: checkpoint_env[key] for key in checkpoint_env if key in FINE_TUNE_ENV_KEYS})
        else:
            print(
                f"No config.yaml at {config_yaml_path}; fine-tuning with the configured "
                "policy/observation architecture instead of the checkpoint's."
            )

    args = normalize_opengigaflow_config(args, "training")
    validate_opengigaflow_config(args, "training")
    if vecenv is None:
        validate_opengigaflow_resources(args, "training")

    cpus_bound = False
    # Assume TorchRun DDP is used if LOCAL_RANK is set
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", 0)))
    if "LOCAL_RANK" in os.environ:
        master_addr = os.environ.get("MASTER_ADDR", "localhost")
        master_port = os.environ.get("MASTER_PORT", "29500")
        local_rank = int(os.environ["LOCAL_RANK"])
        print(f"rank: {global_rank} (local {local_rank}), MASTER_ADDR={master_addr}, MASTER_PORT={master_port}")
        torch.cuda.set_device(local_rank)
        local_rank_count = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count()))
        cpus_bound = bind_process_to_gpu_numa_node(local_rank, range(local_rank_count))
    elif is_cuda_device(args["train"]["device"]) and torch.cuda.is_available():
        cpus_bound = bind_process_to_gpu_numa_node(torch.device(args["train"]["device"]).index or 0)

    train_seed = args["train"]["seed"]
    if train_seed is None:
        train_seed = time.time_ns() & 0xFFFFFFFF

    torch_seed, env_seed = derive_rank_seeds(args["vec"]["seed"], train_seed, world_size, global_rank)
    torch.manual_seed(torch_seed)
    vecenv = vecenv or load_env(args, seed=env_seed, pin_workers=cpus_bound)
    policy = policy or load_policy(args, vecenv)

    if "LOCAL_RANK" in os.environ:
        args["train"]["device"] = "cuda"
        torch.distributed.init_process_group(backend="nccl", world_size=world_size)
        policy = policy.to(local_rank)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[local_rank], output_device=local_rank)
        model.forward_eval = policy.forward_eval
        policy = model

    # Set before the logger so the run config the logger uploads carries it too.
    args["git"] = _get_git_metadata()

    # Only rank 0 owns the run logger; the other ranks use NoLogger.
    is_rank0 = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
    if is_rank0:
        logger = make_training_logger(args, logger)

    train_config = dict(**args["train"], env=env_name, run_name=args["run_name"])
    if torch.distributed.is_initialized():
        train_config["total_timesteps"] //= torch.distributed.get_world_size()
    trainer = PPOTrainer(train_config, vecenv, policy, logger)

    # relaunching a run name resumes its own trainer_state.pt unless resume_state_path or load_model_path is set
    resume_state_path = args["train"]["resume_state_path"]
    if not resume_state_path and not args["load_model_path"]:
        run_state_path = os.path.join(args["train"]["data_dir"], "trainer_state.pt")
        if os.path.exists(run_state_path):
            print(f"Run '{args['run_name']}' already exists in {args['train']['data_dir']}; resuming it.")
            resume_state_path = run_state_path

    paired_state = None
    if checkpoint_run_dir is not None:
        trainer_state_path = os.path.join(checkpoint_run_dir, "trainer_state.pt")
        if os.path.exists(trainer_state_path):
            candidate = torch.load(trainer_state_path, map_location="cpu", weights_only=False, mmap=True)
            if candidate.get("state_version") == TRAINER_STATE_VERSION:
                saved_weights = clean_policy_state_dict(candidate["policy_state_dict"])
                loaded_weights = trainer.uncompiled_policy.state_dict()
                if saved_weights.keys() == loaded_weights.keys() and all(
                    torch.equal(saved_weights[key], tensor.cpu()) for key, tensor in loaded_weights.items()
                ):
                    paired_state = candidate
                    resume_state_path = trainer_state_path
            del candidate
        if paired_state is None:
            print(f"Starting PPO from weights {args['load_model_path']} with a fresh optimizer and schedule.")

    if resume_state_path and not trainer.load_training_state(resume_state_path, paired_state):
        # Older checkpoints contain rank 0's RNG streams only.
        torch.manual_seed(int(np.random.SeedSequence([torch_seed, trainer.epoch]).generate_state(1)[0]))

    path = args["train"]["data_dir"]
    if is_rank0:
        _save_experiment_config(args, path)

    stop_after_epochs = args["train"]["stop_after_epochs"]
    stop_epoch = float("inf") if stop_after_epochs is None else trainer.epoch + stop_after_epochs

    use_cuda = is_cuda_device(train_config["device"])
    while trainer.global_step < train_config["total_timesteps"] and trainer.epoch < stop_epoch:
        try:
            if use_cuda:
                torch.compiler.cudagraph_mark_step_begin()
            trainer.evaluate()
            if use_cuda:
                torch.compiler.cudagraph_mark_step_begin()
            trainer.train()
        except Exception:
            trainer.vecenv.close()
            trainer.utilization.stop()
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            raise

        if is_rank0 and args["train"]["render"] and trainer.epoch % args["train"]["render_interval"] == 0:
            render_training_replays(
                args=args,
                policy=trainer.uncompiled_policy,
                epoch=trainer.epoch,
                global_step=_global_agent_steps(trainer),
                run_dir=path,
            )

    # the last epoch of a finished run has logged already; a run stopped early still holds an unlogged window
    if trainer.global_step != trainer.last_log_step:
        trainer.mean_and_log()
    trainer.print_dashboard()
    model_path = trainer.close()
    shutdown_distributed()
    trainer.logger.close(model_path)


def eval(
    env_name,
    args=None,
    policy=None,
    eval_output_dir=None,
    eval_output_subdir=None,
    benchmark_names=None,
):
    """Run configured benchmarks or replay failures from an existing CSV."""
    cli_overrides = known_cli_overrides(env_name) if args is None else []
    if any(override.split("=", 1)[0] == "env.num_agents" for override in cli_overrides):
        raise opengigaflow.APIUsageError("Use eval.num_agents to configure evaluation agent count")
    args = args or load_config(env_name, overrides=cli_overrides)
    eval_config = args["eval"]
    benchmark_config_path = eval_config["benchmark_config"]
    selected_benchmarks = benchmark_names if benchmark_names is not None else eval_config["benchmarks"]
    eval_config["benchmarks"] = selected_benchmarks
    output_name = eval_config["output_name"]
    render_filter = eval_config["render_filter"]
    max_rendered_failures = eval_config["max_rendered_failures"]
    failure_replay_csv = eval_config["failure_replay_csv"]
    scenario_offset = eval_config["scenario_offset"]
    configured_output_subdir = eval_config["output_subdir"]
    eval_training_render = args["env"]["eval_training_render"]
    eval_device = torch.device(args["train"]["device"])
    if eval_device.type == "cuda":
        bind_process_to_gpu_numa_node(eval_device.index or 0)

    report_to_wandb = bool(args["wandb"]) and failure_replay_csv is None
    environment_config, benchmarks = drive_benchmark.load_benchmark_config(
        benchmark_config_path, selected_benchmarks, eval_config["map_dir"], eval_config["num_scenarios"]
    )
    base_args, checkpoint_config_path = drive_benchmark.load_checkpoint_architecture(args)
    base_args["env"]["eval_training_render"] = eval_training_render

    if report_to_wandb:
        drive_eval_report.load_run_identity(checkpoint_config_path)
    if eval_output_dir is None:
        run_dir = os.path.dirname(checkpoint_config_path)
        eval_output_dir = os.path.join(run_dir, eval_config["output_dir_name"])
    if eval_output_subdir is None:
        eval_output_subdir = configured_output_subdir or datetime.now().strftime("%Y%m%d-%H%M%S")
    failure_replay_output_dir = None
    if failure_replay_csv is not None:
        failure_replay_csv = os.path.abspath(failure_replay_csv)
        failure_replay_output_dir = os.path.dirname(failure_replay_csv)
    benchmark_results = {}
    selfplay_summary_path = None
    evaluation_policy_cache = {"policy": policy}
    for benchmark in benchmarks:
        run_args = drive_benchmark.build_benchmark_args(
            base_args,
            benchmark,
            environment_config,
            cli_overrides,
        )
        render_scenarios = eval_config["render_scenarios"] or run_args["env"]["eval_training_render"]
        if scenario_offset:
            if run_args["env"]["simulation_mode"] == "replay":
                map_dir = run_args["env"]["map_dir"]
                available_map_count = (
                    1 if os.path.isfile(map_dir) else len([f for f in os.listdir(map_dir) if f.endswith(".bin")])
                )
                if scenario_offset + run_args["num_scenarios"] > available_map_count:
                    raise opengigaflow.APIUsageError(
                        f"eval.scenario_offset ({scenario_offset}) plus num_scenarios "
                        f"({run_args['num_scenarios']}) exceeds the {available_map_count} replay maps in {map_dir}"
                    )
            # Shard-unique seed: identical seeds make every shard re-draw the same scenarios.
            shard_seed = (run_args["train"]["seed"] + scenario_offset) % (MAX_C_SEED + 1)
            run_args["train"]["seed"] = shard_seed
            run_args["vec"]["seed"] = shard_seed
        output_directory_name = benchmark["name"]
        if output_name is not None:
            output_directory_name = f"{output_directory_name}_{output_name}"
        if failure_replay_output_dir is not None:
            benchmark_output_dir = failure_replay_output_dir
            resolved_benchmark_output_dir = os.path.join(benchmark_output_dir, "failures")
            os.makedirs(resolved_benchmark_output_dir, exist_ok=True)
        else:
            benchmark_output_dir = os.path.join(eval_output_dir, output_directory_name)
            benchmark_output_dir = os.path.join(benchmark_output_dir, eval_output_subdir)
            os.makedirs(benchmark_output_dir)
            resolved_benchmark_output_dir = benchmark_output_dir
        drive_benchmark.write_resolved_benchmark_config(
            run_args,
            benchmark,
            benchmark_config_path,
            checkpoint_config_path,
            os.path.join(resolved_benchmark_output_dir, "resolved_benchmark.yaml"),
        )

        np.random.seed(run_args["train"]["seed"])
        if failure_replay_csv is not None:
            benchmark_results[benchmark["name"]] = _render_eval_failures(
                run_args,
                benchmark,
                failure_replay_csv,
                benchmark_output_dir,
                policy,
                eval_config["capture_observations"],
                max_rendered_failures,
                evaluation_policy_cache=evaluation_policy_cache,
            )
            continue

        num_scenarios = run_args["num_scenarios"]
        num_workers = min(run_args["vec"]["num_envs"], num_scenarios)
        worker_env_kwargs, total_steps = drive_benchmark._plan_benchmark_eval_workers(
            run_args,
            num_scenarios,
            num_workers,
            run_args["env"]["scenario_length"],
            capture_replay=render_scenarios,
            scenario_offset=scenario_offset,
        )
        print(f"Evaluation {benchmark['name']}: {num_scenarios} scenarios across {num_workers} workers")
        replay_output_dir = (
            os.path.join(benchmark_output_dir, drive_eval_replay.ZLIB_REPLAY_DIR_NAME) if render_scenarios else None
        )
        summaries = _run_eval_rollout(
            run_args,
            worker_env_kwargs,
            total_steps,
            f"Evaluating {benchmark['name']}",
            num_scenarios,
            policy=policy,
            replay_output_dir=replay_output_dir,
            capture_observations=render_scenarios and eval_config["capture_observations"],
            evaluation_policy_cache=evaluation_policy_cache,
        )
        summary = drive_benchmark._write_eval_reports(summaries, benchmark_output_dir, num_scenarios)
        benchmark_results[benchmark["name"]] = {
            "episodes": summaries,
            "summary": summary,
        }
        if benchmark["name"] == drive_eval_report.SELFPLAY_BENCHMARK_NAME and summary is not None:
            selfplay_summary_path = os.path.join(benchmark_output_dir, drive_eval_report.SELFPLAY_SUMMARY_FILE_NAME)

        if render_scenarios:
            max_renderer_count = (
                eval_config["observation_replay_writer_count"] if eval_config["capture_observations"] else None
            )
            drive_eval_replay._render_eval_replays(
                summaries, benchmark_output_dir, eval_config["keep_zlib_replays"], max_renderer_count
            )
        elif render_filter is not None:
            _render_eval_failures(
                run_args,
                benchmark,
                os.path.join(benchmark_output_dir, "episode_metrics.csv"),
                benchmark_output_dir,
                policy,
                eval_config["capture_observations"],
                max_rendered_failures,
                evaluation_policy_cache=evaluation_policy_cache,
            )

    if report_to_wandb and selfplay_summary_path is not None:
        drive_eval_report.report_headline_metric(
            drive_eval_report.EVAL_TYPE_SELFPLAY, selfplay_summary_path, os.path.dirname(checkpoint_config_path)
        )
    elif report_to_wandb:
        print(
            f"wandb: nothing reported; only the {drive_eval_report.SELFPLAY_BENCHMARK_NAME} benchmark has a headline metric."
        )
    return benchmark_results


def _require_finite_eval_batch(batch_array, what, num_workers, worker_env_kwargs):
    if np.isfinite(batch_array).all():
        return
    rows_per_worker = batch_array.shape[0] // num_workers
    bad_rows = np.unique(np.where(~np.isfinite(batch_array))[0])
    bad_workers = sorted({int(row) // rows_per_worker for row in bad_rows})
    details = ", ".join(
        f"worker {w} (starting_map={worker_env_kwargs[w].get('starting_map')},"
        f" num_eval_scenarios={worker_env_kwargs[w].get('num_eval_scenarios')})"
        for w in bad_workers
    )
    raise opengigaflow.APIUsageError(f"Non-finite {what} from {details}")


def _run_eval_rollout(
    args,
    worker_env_kwargs,
    total_steps,
    desc,
    expected_episodes,
    policy=None,
    recorded_agents_per_batch=None,
    replay_output_dir=None,
    capture_observations=False,
    episode_id_offset=0,
    evaluation_policy_cache=None,
):
    """Roll out a deterministic policy over the workers and gather evaluation episode summaries."""
    num_workers = len(worker_env_kwargs)
    vecenv = opengigaflow.vector.make(
        [Drive] * num_workers,
        env_args=[[]] * num_workers,
        env_kwargs=worker_env_kwargs,
        backend="Multiprocessing",
        num_envs=num_workers,
        num_workers=num_workers,
        batch_size=num_workers,
        seed=args["vec"]["seed"],
    )
    scenario_progress = None
    try:
        agents_per_batch = vecenv.agents_per_batch
        inference_agents_per_batch = recorded_agents_per_batch or agents_per_batch
        if agents_per_batch > inference_agents_per_batch:
            raise opengigaflow.APIUsageError(
                f"Replay environment batch has {agents_per_batch} agents, which exceeds the "
                f"CSV policy batch of {inference_agents_per_batch}. Reduce num_agents or the replay worker count."
            )
        if agents_per_batch < inference_agents_per_batch:
            print(
                f"Padding policy inference from {agents_per_batch} to "
                f"{inference_agents_per_batch} agents to preserve the recorded batch shape"
            )

        rollout_seed = args["train"]["seed"]
        torch.manual_seed(rollout_seed)
        if evaluation_policy_cache is None:
            evaluation_policy_cache = {"policy": policy}
        policy = evaluation_policy_cache["policy"]
        if policy is None:
            policy = load_policy(args, vecenv)
            evaluation_policy_cache["policy"] = policy
        policy.eval()
        if "policy_forward_eval" not in evaluation_policy_cache:
            policy_forward_eval = policy.forward_eval
            eval_sample_logits = opengigaflow.pytorch.sample_logits
            if args["train"]["compile"]:
                compile_kwargs = {
                    "mode": args["train"]["compile_mode"],
                    "fullgraph": args["train"]["compile_fullgraph"],
                }
                policy_forward_eval = torch.compile(policy_forward_eval, **compile_kwargs)
                eval_sample_logits = torch.compile(eval_sample_logits, **compile_kwargs)
            evaluation_policy_cache["policy_forward_eval"] = policy_forward_eval
            evaluation_policy_cache["sample_logits"] = eval_sample_logits
        policy_forward_eval = evaluation_policy_cache["policy_forward_eval"]
        eval_sample_logits = evaluation_policy_cache["sample_logits"]
        action_selection = args["eval"]["action_selection"]
        uncompiled_policy = base_policy(policy)
        discrete_policy = not uncompiled_policy.is_continuous
        device = torch_device(args["train"]["device"])
        use_bfloat16 = args["train"]["precision"] == "bfloat16" and is_cuda_device(device)
        if use_bfloat16 and not torch.cuda.is_bf16_supported():
            raise opengigaflow.APIUsageError("bfloat16 evaluation requires CUDA BF16 support")
        allow_tf32 = args["train"]["tf32"]
        if not allow_tf32 and use_bfloat16 and not getattr(uncompiled_policy, "fp32_heads", False):
            raise opengigaflow.APIUsageError(
                "train.tf32=False with train.precision=bfloat16 requires policy.fp32_heads=true"
            )
        torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        eval_amp_context = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16)
        obs, _ = vecenv.reset(rollout_seed)
        _require_finite_eval_batch(obs, "observations after eval reset", num_workers, worker_env_kwargs)
        padding_agent_count = inference_agents_per_batch - agents_per_batch
        policy_obs_tensor = None
        if padding_agent_count:
            policy_obs_tensor = torch.zeros(
                (inference_agents_per_batch, *obs.shape[1:]),
                dtype=torch.as_tensor(obs).dtype,
                device=device,
            )
        capture_batch_steps = worker_env_kwargs[0]["resample_frequency"]
        replay_capture = None
        if replay_output_dir is not None:
            replay_capture = drive_eval_replay.EvalReplayCapture(
                args,
                policy,
                replay_output_dir,
                capture_observations,
                num_workers,
                agents_per_batch,
                capture_batch_steps,
                episode_id_offset,
            )

        episode_summaries = []
        scenario_progress = tqdm(total=expected_episodes, desc=desc, unit="scenario")
        for _ in range(total_steps):
            with torch.no_grad(), eval_amp_context:
                environment_obs_tensor = torch.as_tensor(obs, device=device)
                if padding_agent_count:
                    policy_obs_tensor[:agents_per_batch].copy_(environment_obs_tensor)
                else:
                    policy_obs_tensor = environment_obs_tensor
                logits, value = policy_forward_eval(policy_obs_tensor)
                action, logprob, entropy, cont_action = eval_sample_logits(
                    logits,
                    action_selection=action_selection,
                    env_continuous=True,
                    policy=uncompiled_policy,
                )
                if discrete_policy:
                    # replay logs record the discrete class; the env steps on its continuous counterpart
                    raw_action = action[:agents_per_batch].cpu().numpy()
                    continuous_actions = cont_action.reshape(-1, *vecenv.single_action_space.shape)
                    action = continuous_actions[:agents_per_batch].float().cpu().numpy()
                else:
                    raw_action = action[:agents_per_batch].float().cpu().numpy().reshape(vecenv.action_space.shape)
                    action = raw_action
            action = opengigaflow.pytorch.clip_continuous_actions(action, vecenv.single_action_space)

            if replay_capture is not None:
                replay_capture.capture_frame(
                    obs,
                    policy_obs_tensor,
                    raw_action,
                    action,
                    logits,
                    value,
                    logprob,
                    entropy,
                )

            obs, _, _, _, infos = vecenv.step(action)
            for worker_info in infos:
                worker_items = worker_info if isinstance(worker_info, list) else [worker_info]
                for item in worker_items:
                    if not isinstance(item, dict) or item.get("summary_type") != "evaluation_episode":
                        continue
                    if replay_capture is not None:
                        replay_capture.queue_replay(item, len(episode_summaries))
                    else:
                        item.pop("replay_environment_bundle", None)
                    item["agents_per_batch"] = inference_agents_per_batch
                    episode_summaries.append(item)
                    if len(episode_summaries) <= expected_episodes:
                        scenario_progress.update(1)

            if replay_capture is not None and replay_capture.pending_count:
                scenario_progress.set_postfix_str(f"writing {replay_capture.pending_count} replays")
                replay_capture.write_pending()
                scenario_progress.set_postfix_str("")

            if len(episode_summaries) >= expected_episodes:
                break
    finally:
        if scenario_progress is not None:
            scenario_progress.close()
        vecenv.close()
    if len(episode_summaries) != expected_episodes:
        print(
            f"WARNING: Evaluation expected {expected_episodes} episode summaries, "
            f"but received {len(episode_summaries)}. Writing the available results.",
            file=sys.stderr,
        )
    return episode_summaries


def render_training_replays(args, policy, epoch, global_step, run_dir):
    """Render one HTML replay per selected training map with the live policy, observations included."""
    run_args = copy.deepcopy(args)
    env_config = run_args["env"]
    # Fixed-length episodes: eval-mode summaries flush on the resample boundary.
    env_config["termination_mode"] = False
    env_config["compute_eval_metrics"] = True
    # Without it eval mode spawns max_agents_per_env eval-sized cars per map, not the training distribution.
    env_config["eval_training_render"] = True
    env_config["num_agents"] = env_config["max_agents_per_env"]
    run_args["eval"]["action_selection"] = opengigaflow.pytorch.ACTION_SELECT_SAMPLE
    capture_observations = run_args["eval"]["capture_observations"]
    # Observation replays render at multi-GB RSS each; the obs writer count bounds that too.
    max_renderer_count = run_args["eval"]["observation_replay_writer_count"] if capture_observations else None
    # Same maps and episode seeds at every render of a run, so renders across epochs compare like for like.
    render_seed = run_args["train"]["seed"] if run_args["train"]["seed"] is not None else 0
    render_rng = np.random.default_rng(render_seed)
    render_num_maps = run_args["train"]["render_num_maps"]
    if render_num_maps is None:
        map_indices = list(range(env_config["num_maps"]))
    else:
        map_indices = sorted(render_rng.choice(env_config["num_maps"], size=render_num_maps, replace=False).tolist())
    map_seed_pairs = [(map_idx, int(render_rng.integers(0, 2**63, dtype=np.int64))) for map_idx in map_indices]
    num_scenarios = len(map_seed_pairs)
    num_workers = min(run_args["vec"]["num_envs"], num_scenarios)
    worker_env_kwargs, total_steps = drive_benchmark._plan_failure_replay_workers(
        run_args, map_seed_pairs, num_workers, env_config["scenario_length"]
    )
    output_dir = os.path.join(run_dir, "renders", f"epoch_{epoch:06d}_step_{global_step}")

    rng_state = capture_rng_state()
    policy_was_training = bool(getattr(policy, "training", False))
    try:
        summaries = _run_eval_rollout(
            run_args,
            worker_env_kwargs,
            total_steps,
            "Rendering training replays",
            num_scenarios,
            policy=policy,
            replay_output_dir=os.path.join(output_dir, drive_eval_replay.ZLIB_REPLAY_DIR_NAME),
            capture_observations=capture_observations,
        )
        drive_eval_replay._render_eval_replays(
            summaries, output_dir, run_args["eval"]["keep_zlib_replays"], max_renderer_count
        )
    except Exception:
        print(f"\n[training render] Replay rendering failed at epoch {epoch}; continuing training:")
        traceback.print_exc()
    finally:
        if hasattr(policy, "train"):
            policy.train(policy_was_training)
        restore_rng_state(rng_state)


def _render_eval_failures(
    run_args,
    benchmark,
    metrics_path,
    benchmark_output_dir,
    policy,
    capture_observations,
    max_rendered_failures,
    evaluation_policy_cache=None,
):
    configured_render_filter = run_args["eval"]["render_filter"]
    selected_rows = drive_benchmark.select_render_rows(metrics_path, configured_render_filter)
    if max_rendered_failures is not None:
        selected_rows = selected_rows.head(max_rendered_failures).copy()
    failures_dir = os.path.join(benchmark_output_dir, "failures")
    os.makedirs(failures_dir, exist_ok=True)
    selected_path = os.path.join(failures_dir, "selected_failures.csv")
    selected_rows.to_csv(selected_path, index=False)
    if selected_rows.empty:
        print(f"No failures matched for benchmark {benchmark['name']}; wrote {selected_path}")
        return {"episodes": [], "summary": None}

    map_indices = drive_benchmark._resolve_map_indices(
        run_args["env"]["map_dir"],
        selected_rows["map_name"].tolist(),
    )
    seeds = pd.to_numeric(selected_rows["seed"], errors="raise").astype(np.int64).tolist()
    pairs = list(zip(map_indices, seeds))
    failure_args = copy.deepcopy(run_args)
    configured_worker_count = failure_args["vec"]["num_envs"]
    replay_wave_size = len(pairs)
    if capture_observations:
        observation_replay_wave_size = run_args["eval"]["observation_replay_wave_size"]
        replay_wave_size = min(
            len(pairs),
            configured_worker_count,
            observation_replay_wave_size,
        )
        replay_agent_capacity = failure_args["env"]["max_agents_per_env"]
        failure_args["env"]["num_agents"] = replay_agent_capacity
    replay_output_dir = os.path.join(failures_dir, drive_eval_replay.ZLIB_REPLAY_DIR_NAME)
    os.makedirs(replay_output_dir, exist_ok=True)
    agents_per_batch_values = selected_rows["agents_per_batch"].unique()
    if len(agents_per_batch_values) != 1:
        raise opengigaflow.APIUsageError("Benchmark failure rows must contain exactly one agents_per_batch value")
    recorded_agents_per_batch = int(agents_per_batch_values[0])
    summaries = []
    replay_wave_count = (len(pairs) + replay_wave_size - 1) // replay_wave_size
    for replay_wave_idx, replay_pair_start in enumerate(range(0, len(pairs), replay_wave_size)):
        replay_pairs = pairs[replay_pair_start : replay_pair_start + replay_wave_size]
        num_workers = min(configured_worker_count, len(replay_pairs))
        failure_args["vec"]["num_envs"] = num_workers
        worker_env_kwargs, total_steps = drive_benchmark._plan_failure_replay_workers(
            failure_args,
            replay_pairs,
            num_workers,
            failure_args["env"]["scenario_length"],
        )
        replay_desc = f"Rendering {benchmark['name']} failures"
        if replay_wave_count > 1:
            replay_desc += f" (wave {replay_wave_idx + 1}/{replay_wave_count})"
        wave_summaries = _run_eval_rollout(
            failure_args,
            worker_env_kwargs,
            total_steps,
            replay_desc,
            len(replay_pairs),
            policy=policy,
            recorded_agents_per_batch=recorded_agents_per_batch,
            replay_output_dir=replay_output_dir,
            capture_observations=capture_observations,
            episode_id_offset=len(summaries),
            evaluation_policy_cache=evaluation_policy_cache,
        )
        summaries.extend(wave_summaries)
    summary = drive_benchmark._write_eval_reports(summaries, failures_dir, len(pairs))
    max_renderer_count = run_args["eval"]["observation_replay_writer_count"] if capture_observations else None
    drive_eval_replay._render_eval_replays(
        summaries, failures_dir, run_args["eval"]["keep_zlib_replays"], max_renderer_count
    )
    return {
        "episodes": summaries,
        "summary": summary,
    }


def load_env(args, seed=None, pin_workers=False):
    vec_kwargs = dict(args["vec"])
    if seed is not None:
        vec_kwargs["seed"] = seed
    if vec_kwargs["backend"] == "Multiprocessing":
        vec_kwargs["pin_workers"] = pin_workers
        if args["train"]["rollout_dtype"] == "float16":
            vec_kwargs["observation_transport_dtype"] = "float16"
    return opengigaflow.vector.make(Drive, env_kwargs=args["env"], **vec_kwargs)


def load_policy(args, vecenv):
    device = torch_device(args["train"]["device"])
    load_path = args["load_model_path"]
    checkpoint = torch.load(load_path, map_location="cpu", weights_only=True) if load_path is not None else None
    if isinstance(checkpoint, dict) and "fastdsac_args" in checkpoint:
        from opengigaflow.fast_dsac import BaseArgs

        learner_args = BaseArgs.from_checkpoint(checkpoint["fastdsac_args"], model=checkpoint)
        actor = drive_torch.build_fastdsac_actor(vecenv.driver_env, args["policy"], learner_args, device)
        return opengigaflow.pytorch.load_policy_weights(actor, checkpoint["actor"])

    policy_cls = getattr(drive_torch, args["policy_name"])
    policy = policy_cls(vecenv.driver_env, **args["policy"]).to(device)
    if checkpoint is not None:
        policy = opengigaflow.pytorch.load_policy_weights(policy, checkpoint)

    return policy


CONFIG_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "config")


def config_has_setting(config, setting_path):
    node = config
    for name in setting_path.split("."):
        if not isinstance(node, dict) or name not in node:
            return False
        node = node[name]
    return True


def known_cli_overrides(env_name):
    """Hydra overrides from argv; one that names a setting the config lacks is dropped with a warning."""
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        settings = OmegaConf.to_container(compose(config_name=env_name))
    overrides = []
    for arg in sys.argv[1:]:
        if arg.startswith("--"):
            hint = arg.lstrip("-").replace("-", "_").split("=")[0]
            raise opengigaflow.APIUsageError(f"'{arg}' uses the old flag syntax. Use Hydra overrides: {hint}=<value>")
        setting_path, assignment, _ = arg.partition("=")
        is_plain_setting = bool(assignment) and all(name.isidentifier() for name in setting_path.split("."))
        if is_plain_setting and not config_has_setting(settings, setting_path):
            if setting_path.startswith("fastdsac."):
                raise opengigaflow.APIUsageError(f"Unknown FastDSAC setting: {setting_path}")
            print(
                f"WARNING: ignoring override '{arg}': the {env_name} config has no setting '{setting_path}' "
                "(removed or misspelled)",
                file=sys.stderr,
            )
            continue
        overrides.append(arg)
    return overrides


def load_config(env_name, overrides=None):
    if overrides is None:
        overrides = known_cli_overrides(env_name)

    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        cfg = compose(config_name=env_name, overrides=overrides)

    args = defaultdict(dict, OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    return defaultdict(dict, normalize_opengigaflow_config(args, "load"))


def main():
    err = "Usage: opengigaflow [train | eval <benchmark>] [optional args]"
    if len(sys.argv) < 2:
        raise opengigaflow.APIUsageError(err)

    mode = sys.argv.pop(1)
    if mode == "train":
        train(env_name=ENV_NAME)
    elif mode == "eval":
        if len(sys.argv) < 2:
            raise opengigaflow.APIUsageError("Usage: opengigaflow eval <benchmark> [optional args]")
        benchmark_name = sys.argv.pop(1)
        eval(env_name=ENV_NAME, benchmark_names=benchmark_name)
    else:
        raise opengigaflow.APIUsageError(err)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
