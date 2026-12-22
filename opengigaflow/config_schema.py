"""OpenGigaFlow config schemas and validation; enums mirrored in C keep the int values of constants.h's #defines."""

import copy
import inspect
import math
import os
from pathlib import Path
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, get_args

from omegaconf import MISSING, OmegaConf
from omegaconf.errors import OmegaConfBaseException

import opengigaflow
from opengigaflow.core import MAX_C_SEED


POSITIVE_INT_CONSTRAINT = 1
NONNEGATIVE_INT_CONSTRAINT = 2
POSITIVE_NUMBER_CONSTRAINT = 3
NONNEGATIVE_NUMBER_CONSTRAINT = 4
PROBABILITY_CONSTRAINT = 5
NONEMPTY_STRING_CONSTRAINT = 6
FINITE_NUMBER_CONSTRAINT = 7


def _raise_config_error(context, path, message):
    """Raise a config error with separate field-path and validation-context labels."""
    location = "configuration root" if path == "root" else path
    if context == "load":
        context_suffix = " while loading"
    elif context:
        context_suffix = f" during {context}"
    else:
        context_suffix = ""
    raise opengigaflow.APIUsageError(f"Invalid OpenGigaFlow configuration at {location}{context_suffix}: {message}")


def _constrained_field(constraint_mode, default=MISSING):
    return field(default=default, metadata={"constraint_mode": constraint_mode})


def _validate_value_constraint(value, constraint_mode, context, path):
    if value is None and constraint_mode in (
        POSITIVE_INT_CONSTRAINT,
        NONNEGATIVE_INT_CONSTRAINT,
        POSITIVE_NUMBER_CONSTRAINT,
        NONNEGATIVE_NUMBER_CONSTRAINT,
    ):
        return

    if constraint_mode == POSITIVE_INT_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, int) and value > 0
        message = "must be a positive integer"
    elif constraint_mode == NONNEGATIVE_INT_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, int) and value >= 0
        message = "must be a non-negative integer"
    elif constraint_mode == POSITIVE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value > 0
        message = "must be positive"
    elif constraint_mode == NONNEGATIVE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value) and value >= 0
        message = "must be non-negative"
    elif constraint_mode == PROBABILITY_CONSTRAINT:
        valid = (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and 0.0 <= value <= 1.0
        )
        message = "must be in [0, 1]"
    elif constraint_mode == NONEMPTY_STRING_CONSTRAINT:
        valid = isinstance(value, str) and bool(value.strip())
        message = "must be a non-empty string"
    elif constraint_mode == FINITE_NUMBER_CONSTRAINT:
        valid = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
        message = "must be finite"
    else:
        raise RuntimeError(f"Unknown config constraint mode: {constraint_mode}")
    if not valid:
        _raise_config_error(context, path, message)


class SimulationMode(Enum):
    gigaflow = 0
    replay = 1


class ActionType(Enum):
    discrete = 0
    continuous = 1


class InfractionBehavior(Enum):
    ignore = 0
    stop = 1


class ControlMode(Enum):
    control_vehicles = 0
    control_sdc_only = 1


class Controller(Enum):
    static = 0
    policy = 1
    replay = 2
    idm = 3
    pdm = 4


class NonVehicleController(Enum):
    # config-only "auto": Drive resolves it to replay when non_sdc_controller is idm or pdm, else to non_sdc_controller
    auto = -1
    static = 0
    policy = 1
    replay = 2
    idm = 3
    pdm = 4


class InitMode(Enum):
    create_all_valid = 0
    create_controllable_types = 1


class GoalRegen(Enum):
    finite = 0
    rolling = 1


class GoalSource(Enum):
    route = 0
    map = 1
    gt = 2
    external = 3
    gt_map = 4


class PolicyName(Enum):
    Drive = 0


class Activation(Enum):
    relu = 0
    tanh = 1
    gelu = 2


class Precision(Enum):
    float32 = 0
    bfloat16 = 1


class RolloutDtype(Enum):
    float32 = 0
    float16 = 1


class VectorBackend(Enum):
    Serial = 1
    Multiprocessing = 2


class ActionSelection(Enum):
    sample = 0
    mode = 1
    mean = 2


@dataclass
class VectorConfig:
    backend: VectorBackend = MISSING
    num_envs: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    num_workers: int | str = MISSING
    batch_size: int | str | None = MISSING
    seed: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)


@dataclass
class DriveEnvConfig:
    simulation_mode: SimulationMode = MISSING
    num_agents: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    min_agents_per_env: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_agents_per_env: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    dt: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    base_max_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    max_speed_mps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    conditioning_speed_scale: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    spawn_lateral_offset_max_frac: float = _constrained_field(PROBABILITY_CONSTRAINT)
    spawn_heading_max_deg: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    pose_noise_xy_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    pose_noise_yaw_deg: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    speed_limit_random_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    speed_limit_random_delta_mps: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    speed_limit_random_min_mps: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    speed_limit_random_max_mps: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    collision_behavior: InfractionBehavior = MISSING
    offroad_behavior: InfractionBehavior = MISSING
    traffic_light_behavior: InfractionBehavior = MISSING
    stop_sign_behavior: InfractionBehavior = MISSING
    disable_red_light_infractions: bool = MISSING
    red_light_train_front_margin_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    disable_stop_sign_infractions: bool = MISSING
    traffic_light_green_min_s: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    traffic_light_yellow_min_s: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    traffic_light_yellow_max_s: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    traffic_lights_enabled: bool = MISSING
    stop_signs_enabled: bool = MISSING
    use_map_cache: bool = MISSING
    preload_map_cache: bool = MISSING
    use_neighbor_cache: bool = MISSING
    scenario_length: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    resample_frequency: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    termination_mode: bool = MISSING
    inactive_agent_threshold: float = _constrained_field(PROBABILITY_CONSTRAINT)
    init_step: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    init_step_min_horizon: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    stagger_first_episode: bool = MISSING
    control_mode: ControlMode = MISSING
    sdc_controller: Controller = MISSING
    non_sdc_controller: Controller = MISSING
    non_vehicle_controller: NonVehicleController = MISSING
    pdm_horizon_s: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    replay_expert_agents: int = MISSING
    init_mode: InitMode = MISSING
    compute_eval_metrics: bool = MISSING
    eval_training_render: bool = MISSING
    goal_regen_mode: GoalRegen = MISSING
    goal_source: GoalSource = MISSING
    goal_radius: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    goal_speed: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    goal_reach_requires_speed: bool = MISSING
    num_goals: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    min_goal_spacing: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    max_goal_spacing: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    goal_heading_max_deg: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_conditioning: bool = MISSING
    reward_randomization: bool = MISSING
    reward_goal: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_collision: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_offroad: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_stop_line: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_comfort: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_lane_align: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_vel_align: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_lane_center: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_center_bias: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_velocity: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_reverse: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_timestep: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    reward_overspeed: float = _constrained_field(FINITE_NUMBER_CONSTRAINT)
    map_dir: str = MISSING
    num_maps: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    allow_map_subset: bool = MISSING
    obs_slots_lane_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_boundary_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_partners_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_slots_traffic_controls_n: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    obs_traffic_light_yellow_remaining: bool = MISSING
    obs_dropout_lane: float = _constrained_field(PROBABILITY_CONSTRAINT)
    obs_dropout_boundary: float = _constrained_field(PROBABILITY_CONSTRAINT)
    obs_lane_stride: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    obs_boundary_stride: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    obs_stride_merge_segments: bool = MISSING
    obs_norm_speed_mps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_goal_offset_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_xy_offset_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_veh_length_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_veh_width_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_road_seg_length_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_road_seg_width_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_norm_z_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    eval_perceived_size_margin_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    obs_partner_split_length_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    obs_lane_width_clip_min_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    obs_lane_width_clip_max_m: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    eval_standstill_jerk_deadband_mps3: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    obs_range_road_front_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_road_behind_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_road_side_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_partner_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_range_traffic_control_m: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    partner_blindness_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    partner_blindness_prob_min: float = _constrained_field(PROBABILITY_CONSTRAINT)
    partner_blindness_trigger_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    partner_blindness_duration_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    phantom_braking_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    phantom_braking_trigger_prob: float = _constrained_field(PROBABILITY_CONSTRAINT)
    phantom_braking_duration_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    scripted_pedestrian_ratio: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)

    # Added by benchmark overlays after the base Hydra config is composed.
    eval_mode: bool | int = 0
    max_scenarios_per_batch: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)


@dataclass
class DrivePolicyConfig:
    ego_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    partner_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    lane_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    boundary_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    traffic_control_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    context_input_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    encoder_activation: Activation = MISSING
    encoder_layer_norm: bool = MISSING
    backbone_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    backbone_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    backbone_activation: Activation = MISSING
    backbone_layer_norm: bool = MISSING
    actor_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    actor_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    actor_head_layer_norm: bool = MISSING
    critic_hidden_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    critic_num_layers: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    critic_head_layer_norm: bool = MISSING
    fp32_heads: bool = MISSING
    fused_slot_encoder: bool = False
    action_type: ActionType = MISSING
    continuous_std_min: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    continuous_std_max: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)


@dataclass
class BCAnchorConfig:
    enabled: bool = False
    checkpoint_path: str | None = None
    kl_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=0.1)
    kl_coef_end: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    kl_coef_anneal_steps: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    kl_direction: str = "forward"
    reset_reward_conditioning: bool = True


@dataclass
class TrainingConfig:
    bc_anchor: BCAnchorConfig = field(default_factory=BCAnchorConfig)
    seed: int | None = MISSING
    final_model_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    torch_deterministic: bool = MISSING
    device: str | int = MISSING
    anneal_lr: bool = MISSING
    precision: Precision = MISSING
    tf32: bool = MISSING
    rollout_dtype: RolloutDtype = MISSING
    total_timesteps: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    learning_rate: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    gamma: float = _constrained_field(PROBABILITY_CONSTRAINT)
    gae_lambda: float = _constrained_field(PROBABILITY_CONSTRAINT)
    update_epochs: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    clip_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    vf_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    vf_clip_coef: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    max_grad_norm: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    separate_grad_clip: bool = MISSING
    normalize_rewards: bool = MISSING
    ent_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    ent_coef_anneal: bool = MISSING
    ent_coef_final: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    ent_coef_anneal_start_frac: float = _constrained_field(PROBABILITY_CONSTRAINT)
    use_value_bootstrapping: bool = MISSING
    adam_beta1: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adam_beta2: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adam_eps: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    adam_weight_decay: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    data_dir: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    resume_state_path: str | None = MISSING
    checkpoint_interval: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    snapshot_interval_steps: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT, default=None)
    batch_size: int | str = MISSING
    min_batch_size: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    minibatch_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_minibatch_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    discard_partial_minibatch: bool = MISSING
    bptt_horizon: int | str = MISSING
    compile: bool = MISSING
    compile_mode: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    compile_fullgraph: bool = MISSING
    adv_filter_enabled: bool = MISSING
    adv_filter_ewma_beta: float = _constrained_field(PROBABILITY_CONSTRAINT)
    adv_filter_threshold_scale: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    adv_filter_leak_fraction: float = _constrained_field(PROBABILITY_CONSTRAINT)
    render: bool = MISSING
    render_interval: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    render_num_maps: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    stop_after_epochs: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)


@dataclass
class EvaluationConfig:
    num_agents: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    max_sdc_replay_workers: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    benchmark_config: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    benchmarks: Any = MISSING
    # Per-benchmark env overrides; None keeps the benchmark's own value.
    map_dir: str | None = MISSING
    num_scenarios: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    reward_comfort: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    reward_lane_center: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    dt: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    goal_radius: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    base_max_speed_mps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    goal_regen_mode: GoalRegen | None = MISSING
    goal_source: GoalSource | None = MISSING
    goal_speed: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT)
    min_goal_spacing: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    max_goal_spacing: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT)
    obs_slots_partners_n: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    disable_red_light_infractions: bool | None = MISSING
    disable_stop_sign_infractions: bool | None = MISSING
    output_name: str | None = MISSING
    output_dir_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    scenario_offset: int = _constrained_field(NONNEGATIVE_INT_CONSTRAINT)
    output_subdir: str | None = MISSING
    render_scenarios: bool = MISSING
    keep_zlib_replays: bool = MISSING
    render_filter: Any = MISSING
    max_rendered_failures: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT)
    failure_replay_csv: str | None = MISSING
    capture_observations: bool = MISSING
    # all | infracting: whose observations the replay pages keep (infracting zeroes the other agents' rows)
    capture_observations_agents: str = "all"
    observation_replay_wave_size: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    observation_replay_writer_count: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    action_selection: ActionSelection = MISSING


@dataclass
class FastDSACPERConfig:
    enabled: bool = False
    alpha: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.4)
    beta0: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.4)
    epsilon: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=1e-6)


@dataclass
class FastDSACDemoReplayConfig:
    enabled: bool = False
    path: str | None = None
    demo_ratio: float = 0.5
    demo_ratio_end: float | None = None
    demo_ratio_anneal_steps: int | None = None
    bc_weight: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=0.0)
    bc_q_filter: bool = True
    bc_loss_type: str = "mse"
    storage_device: str = "auto"
    max_transitions: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)


class FastDSACCheckpointFormat(Enum):
    full = "full"
    weights = "weights"


class FastDSACActionDistribution(Enum):
    gaussian = "gaussian"
    tanh_gaussian = "tanh_gaussian"
    tanh_mean_gaussian = "tanh_mean_gaussian"


class FastDSACCriticBackbone(Enum):
    shared = "shared"
    independent = "independent"


@dataclass
class FastDSACConfig:
    action_distribution: FastDSACActionDistribution = FastDSACActionDistribution.gaussian
    rollout_noise_scale_min: float | None = None
    rollout_noise_scale_max: float = 1.0
    rollout_noise_schedule: str = "geometric"
    critic_clip_actions: bool = False
    enabled: bool = False
    actor_hidden_dim: int = _constrained_field(POSITIVE_INT_CONSTRAINT, default=512)
    critic_hidden_dim: int = _constrained_field(POSITIVE_INT_CONSTRAINT, default=1024)
    critic_backbone: FastDSACCriticBackbone = FastDSACCriticBackbone.shared
    critic_obs_embed_dim: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT, default=None)
    critic_action_embed_dim: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT, default=128)
    replay_compact_next_obs: bool = False
    critic_head_layer_norm: bool = False
    compact_heads: bool = False
    actor_q_norm_mode: str | None = None
    actor_q_norm_min_scale: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=1.0)
    actor_kl_coef: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=0.0)
    actor_target_tau: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    two_scale_critic_enabled: bool = False
    two_scale_event_threshold: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=0.25)
    two_scale_dense_bias: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=0.001)
    two_scale_dense_loss_weight: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=1.0)
    backbone_layer_norm: bool = True
    checkpoint_format: FastDSACCheckpointFormat = FastDSACCheckpointFormat.full
    snapshot_interval_steps: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT, default=None)
    log_interval_seconds: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=2.0)
    total_timesteps: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    batch_size: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    buffer_size: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    actor_learning_rate: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    gamma: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.999)
    num_steps: int = _constrained_field(POSITIVE_INT_CONSTRAINT, default=1)
    log_std_min: float = -5.0
    log_std_max: float = 0.0
    log_std_init: float = -2.0
    policy_noise: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    v_min: float = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=-250.0)
    v_max: float = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=250.0)
    utd: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    num_updates: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    learning_starts: int | None = _constrained_field(NONNEGATIVE_INT_CONSTRAINT, default=None)
    actor_update_interval: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    alpha_update_interval: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    target_update_interval: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    target_tau: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    actor_lr: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    critic_lr: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    alpha_lr: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    actor_lr_end: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    critic_lr_end: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    alpha_lr_end: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    bias: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    sigma_ema_decay: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    reward_scale: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    initial_alpha: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    target_entropy: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    target_entropy_end: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    target_entropy_anneal_steps: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    target_entropy_anneal_start_frac: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.0)
    n_step: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    qf_min: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    qf_max: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    per_alpha: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    per_beta: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    per_eps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    per_beta_anneal_steps: int | None = _constrained_field(POSITIVE_INT_CONSTRAINT, default=None)
    actor_max_grad_norm: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    critic_max_grad_norm: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    alpha_max_grad_norm: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    actor_beta1: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    actor_beta2: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    actor_eps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    weight_decay: float | None = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=None)
    actor_weight_decay: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    critic_beta1: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    critic_beta2: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    critic_eps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    critic_weight_decay: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    alpha_beta1: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    alpha_beta2: float | None = _constrained_field(PROBABILITY_CONSTRAINT, default=None)
    alpha_eps: float | None = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=None)
    alpha_weight_decay: float | None = _constrained_field(FINITE_NUMBER_CONSTRAINT, default=None)
    log_std_min_by_action: list[float] | None = None
    log_std_max_by_action: list[float] | None = None
    log_std_init_by_action: list[float] | None = None
    use_per: bool | None = None
    auto_alpha: bool = True
    per: FastDSACPERConfig = field(default_factory=FastDSACPERConfig)
    demo_replay: FastDSACDemoReplayConfig = field(default_factory=FastDSACDemoReplayConfig)
    critic_pal_enabled: bool = False
    critic_pal_alpha: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=0.5)
    critic_pal_min_td: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=1.0)
    critic_pal_max_weight: float = _constrained_field(POSITIVE_NUMBER_CONSTRAINT, default=5.0)
    replay_prescreen_enabled: bool = False
    replay_prescreen_oversample_factor: float = 2.0
    replay_prescreen_leak_fraction: float = 0.05
    replay_prescreen_keep_events: bool = True
    replay_prescreen_event_reward_threshold: float = 0.05
    replay_prescreen_adaptive_utd: bool = False
    replay_prescreen_ema_beta: float = 0.25
    replay_prescreen_threshold_scale: float = 0.05
    replay_prescreen_min_utd_scale: float = 0.25
    critic_td_filter_enabled: bool = False
    critic_td_filter_drop_fraction: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.5)
    critic_td_filter_leak_fraction: float = _constrained_field(PROBABILITY_CONSTRAINT, default=0.0)
    critic_td_filter_keep_events: bool = True
    critic_td_filter_event_reward_threshold: float = _constrained_field(NONNEGATIVE_NUMBER_CONSTRAINT, default=0.05)


@dataclass
class OpenGigaFlowConfig:
    load_model_path: str | None = MISSING
    num_scenarios: int = _constrained_field(POSITIVE_INT_CONSTRAINT)
    wandb: bool = MISSING
    wandb_project: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    wandb_group: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    run_name: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT)
    tb: bool = MISSING
    tag: str | None = MISSING
    policy_name: PolicyName = MISSING
    vec: VectorConfig = MISSING
    env: DriveEnvConfig = MISSING
    policy: DrivePolicyConfig = MISSING
    train: TrainingConfig = MISSING
    eval: EvaluationConfig | None = None

    swanlab: bool = False
    swanlab_project: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT, default="opengigaflow")
    swanlab_group: str = _constrained_field(NONEMPTY_STRING_CONSTRAINT, default="debug")

    fastdsac: FastDSACConfig = field(default_factory=FastDSACConfig)

    # Absent from the YAML; normalization materializes these defaults.
    no_model_upload: bool = False
    git: dict | None = None


def normalize_opengigaflow_config(config, context="load"):
    """Validate config structure and types, then return a normalized plain dictionary."""
    if not isinstance(config, Mapping):
        _raise_config_error(context, "root", "must be a mapping")
    train = config.get("train")
    if isinstance(train, Mapping):
        _validate_value_constraint(
            train.get("snapshot_interval_steps"), NONNEGATIVE_INT_CONSTRAINT, context,
            "train.snapshot_interval_steps",
        )
    fastdsac = config.get("fastdsac")
    if isinstance(fastdsac, Mapping):
        _validate_value_constraint(
            fastdsac.get("snapshot_interval_steps"), NONNEGATIVE_INT_CONSTRAINT, context,
            "fastdsac.snapshot_interval_steps",
        )
    try:
        validated = OmegaConf.merge(OmegaConf.structured(OpenGigaFlowConfig), dict(config))
        missing_keys = sorted(OmegaConf.missing_keys(validated))
        if missing_keys:
            _raise_config_error(context, missing_keys[0], "is required")
        container = OmegaConf.to_container(
            validated,
            resolve=True,
            enum_to_str=True,
            throw_on_missing=True,
        )
    except (OmegaConfBaseException, TypeError, ValueError) as exc:
        error_path = getattr(exc, "full_key", None) or "root"
        error_message = str(exc).splitlines()[0]
        _raise_config_error(context, error_path, error_message)
    return container


def _validate_field_constraints(config, schema, context):
    pending_schemas = [(config, schema, "")]
    for current_config, current_schema, schema_path in pending_schemas:
        if not current_config:
            continue
        for schema_field in fields(current_schema):
            field_name = schema_field.name
            field_path = f"{schema_path}.{field_name}" if schema_path else field_name
            field_value = current_config[field_name]
            constraint_mode = schema_field.metadata.get("constraint_mode")
            if constraint_mode is not None and (field_value is not None or current_schema is not FastDSACConfig):
                _validate_value_constraint(field_value, constraint_mode, context, field_path)
            nested_schema = schema_field.type
            if not is_dataclass(nested_schema):
                nested_schema = next(
                    (candidate for candidate in get_args(nested_schema) if is_dataclass(candidate)),
                    None,
                )
            if nested_schema is not None and field_value is not None:
                pending_schemas.append((field_value, nested_schema, field_path))


def _validate_string_selection(value, context, path):
    """Validate a string or non-empty list of strings used to select inputs."""
    if value is None:
        return
    if isinstance(value, str):
        if not value.strip():
            _raise_config_error(context, path, "must not be empty")
        return
    valid_list = isinstance(value, list) and value and all(isinstance(item, str) and item.strip() for item in value)
    if not valid_list:
        _raise_config_error(context, path, "must be a non-empty string or list of non-empty strings")


def _validate_cross_field_constraints(config, context):
    env = config["env"]
    if env["min_agents_per_env"] > env["max_agents_per_env"]:
        _raise_config_error(context, "env.min_agents_per_env", "must not exceed env.max_agents_per_env")
    if env["num_agents"] < env["min_agents_per_env"]:
        _raise_config_error(context, "env.num_agents", "must be at least env.min_agents_per_env")
    if env["init_step"] >= env["scenario_length"]:
        _raise_config_error(context, "env.init_step", "must be smaller than env.scenario_length")
    if env["min_goal_spacing"] > env["max_goal_spacing"]:
        _raise_config_error(context, "env.min_goal_spacing", "must not exceed env.max_goal_spacing")
    if env["partner_blindness_prob_min"] > env["partner_blindness_prob"]:
        _raise_config_error(context, "env.partner_blindness_prob_min", "must not exceed env.partner_blindness_prob")
    if env["preload_map_cache"] and not env["use_map_cache"]:
        _raise_config_error(context, "env.preload_map_cache", "requires env.use_map_cache to be true")

    if env["reward_randomization"] and not env["reward_conditioning"]:
        _raise_config_error(context, "env.reward_randomization", "requires env.reward_conditioning")
    if env["goal_source"] in ("gt", "gt_map") and env["simulation_mode"] != "replay":
        _raise_config_error(context, "env.goal_source", f"'{env['goal_source']}' is only supported in replay mode")
    if env["stagger_first_episode"] and env["init_step"] + env["init_step_min_horizon"] > env["scenario_length"]:
        _raise_config_error(
            context,
            "env.stagger_first_episode",
            "requires env.init_step + env.init_step_min_horizon <= env.scenario_length",
        )
    if env.get("eval_mode") is not None and (
        not isinstance(env["eval_mode"], (bool, int)) or env["eval_mode"] not in (0, 1)
    ):
        _raise_config_error(context, "env.eval_mode", "must be a boolean or 0/1")
    if env["eval_training_render"] and not env.get("eval_mode"):
        _raise_config_error(context, "env.eval_training_render", "requires env.eval_mode")
    if env["eval_training_render"] and env["simulation_mode"] != "gigaflow":
        _raise_config_error(context, "env.eval_training_render", "is only supported in gigaflow mode")
    single_agent_replay = env["simulation_mode"] == "replay" and env["control_mode"] == "control_sdc_only"
    if env.get("eval_mode") and not single_agent_replay and env["num_agents"] < env["max_agents_per_env"]:
        _raise_config_error(context, "env.num_agents", "must be at least env.max_agents_per_env during evaluation")

    from opengigaflow.ocean.drive import binding

    if env["num_goals"] > binding.MAX_GOALS:
        _raise_config_error(context, "env.num_goals", f"must not exceed {binding.MAX_GOALS}")

    train = config["train"]
    anchor = train["bc_anchor"]
    if anchor["enabled"]:
        if not anchor["checkpoint_path"]:
            _raise_config_error(context, "train.bc_anchor.checkpoint_path", "required when enabled")
        if config["policy"]["action_type"] != "discrete" or config.get("fastdsac", {}).get("enabled"):
            _raise_config_error(context, "train.bc_anchor", "requires discrete PPO")
        if not env["reward_conditioning"]:
            _raise_config_error(context, "train.bc_anchor", "requires reward conditioning observation layout")
        if anchor["kl_direction"] not in ("forward", "reverse"):
            _raise_config_error(context, "train.bc_anchor.kl_direction", "must be forward or reverse")
        if (anchor["kl_coef_end"] is None) != (anchor["kl_coef_anneal_steps"] is None):
            _raise_config_error(context, "train.bc_anchor", "annealing requires both end and steps")
    if train["render_num_maps"] is not None and train["render_num_maps"] > config["env"]["num_maps"]:
        _raise_config_error(context, "train.render_num_maps", "must not exceed env.num_maps")
    if not context.startswith("evaluation") and not config.get("fastdsac", {}).get("enabled", False):
        for field_name in ("batch_size", "bptt_horizon"):
            if train[field_name] != "auto":
                _validate_value_constraint(train[field_name], POSITIVE_INT_CONSTRAINT, context, f"train.{field_name}")
        if train["batch_size"] == "auto" and train["bptt_horizon"] == "auto":
            _raise_config_error(context, "train", "batch_size and bptt_horizon cannot both be 'auto'")
        if (
            train["minibatch_size"] > train["max_minibatch_size"]
            and train["minibatch_size"] % train["max_minibatch_size"] != 0
        ):
            _raise_config_error(
                context,
                "train.minibatch_size",
                "must be divisible by train.max_minibatch_size when it exceeds that value",
            )
        if train["batch_size"] != "auto" and train["batch_size"] < train["minibatch_size"]:
            _raise_config_error(context, "train.batch_size", "must be at least train.minibatch_size")
        effective_minibatch_size = min(train["minibatch_size"], train["max_minibatch_size"])
        total_agents = config["vec"]["num_envs"] * config["env"]["num_agents"]
        if train["bptt_horizon"] != "auto":
            if effective_minibatch_size % train["bptt_horizon"] != 0:
                _raise_config_error(
                    context,
                    "train.minibatch_size",
                    "the effective minibatch size must be divisible by train.bptt_horizon",
                )
            if train["batch_size"] == "auto":
                derived_batch_size = total_agents * train["bptt_horizon"]
                if derived_batch_size < train["minibatch_size"]:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        f"the derived batch_size ({derived_batch_size}) must be at least train.minibatch_size ({train['minibatch_size']})",
                    )
            else:
                segments = train["batch_size"] // train["bptt_horizon"]
                if total_agents > segments:
                    _raise_config_error(
                        context,
                        "train.batch_size",
                        f"total agents ({total_agents}) must be <= segments ({segments}) (batch_size {train['batch_size']} // bptt_horizon {train['bptt_horizon']})",
                    )
        else:
            if train["batch_size"] < total_agents:
                _raise_config_error(
                    context,
                    "train.batch_size",
                    f"batch_size {train['batch_size']} must be at least total agents {total_agents} to automatically derive bptt_horizon",
                )
            horizon = train["batch_size"] // total_agents
            if effective_minibatch_size % horizon != 0:
                _raise_config_error(
                    context,
                    "train.minibatch_size",
                    f"the effective minibatch size ({effective_minibatch_size}) must be divisible by the auto-computed bptt_horizon ({horizon})",
                )
    eval_config = config["eval"]
    if not eval_config:
        if context.startswith("evaluation"):
            _raise_config_error(context, "eval", "a complete eval section is required")
    else:
        _validate_string_selection(eval_config["benchmarks"], context, "eval.benchmarks")
        _validate_string_selection(eval_config["render_filter"], context, "eval.render_filter")
        for field_name in ("map_dir", "output_subdir"):
            if eval_config[field_name] is not None:
                _validate_value_constraint(
                    eval_config[field_name], NONEMPTY_STRING_CONSTRAINT, context, f"eval.{field_name}"
                )
        if eval_config["failure_replay_csv"] is not None and eval_config["render_filter"] is None:
            _raise_config_error(context, "eval.failure_replay_csv", "requires eval.render_filter")
        if eval_config["failure_replay_csv"] is not None and (
            eval_config["render_scenarios"] or env["eval_training_render"]
        ):
            _raise_config_error(
                context,
                "eval.failure_replay_csv",
                "cannot be combined with scenario rendering",
            )

    vector_config = config["vec"]
    if vector_config["num_workers"] != "auto":
        _validate_value_constraint(vector_config["num_workers"], POSITIVE_INT_CONSTRAINT, context, "vec.num_workers")
    if vector_config["batch_size"] not in ("auto", None):
        _validate_value_constraint(vector_config["batch_size"], POSITIVE_INT_CONSTRAINT, context, "vec.batch_size")
    if vector_config["seed"] is not None and vector_config["seed"] > MAX_C_SEED:
        _raise_config_error(context, "vec.seed", f"must not exceed the C RNG maximum {MAX_C_SEED}")


def validate_opengigaflow_config(config, context) -> None:
    _validate_field_constraints(config, OpenGigaFlowConfig, context)
    policy = config.get("policy", {})
    std_min = policy.get("continuous_std_min")
    std_max = policy.get("continuous_std_max")
    if std_min is not None and std_max is not None and std_min > std_max:
        _raise_config_error(context, "policy.continuous_std_min", "must be <= policy.continuous_std_max")
    fastdsac = config.get("fastdsac", {})
    demo = fastdsac.get("demo_replay")
    if demo:
        if not 0 < demo["demo_ratio"] < 1:
            _raise_config_error(context, "fastdsac.demo_replay.demo_ratio", "must be in (0, 1)")
        end, steps = demo["demo_ratio_end"], demo["demo_ratio_anneal_steps"]
        if (end is None) != (steps is None) or (end is not None and not (0 <= end <= demo["demo_ratio"] and steps > 0)):
            _raise_config_error(context, "fastdsac.demo_replay", "requires a valid end ratio and positive anneal steps together")
        if demo["storage_device"] not in ("auto", "cpu", "cuda"):
            _raise_config_error(context, "fastdsac.demo_replay.storage_device", "must be auto, cpu or cuda")
        if demo["bc_loss_type"] not in ("mse", "nll"):
            _raise_config_error(context, "fastdsac.demo_replay.bc_loss_type", "must be mse or nll")
        if demo["enabled"]:
            path = Path(demo["path"]) if demo["path"] else None
            if path is None or not (
                (path.is_file() and path.suffix == ".pt")
                or (path.is_dir() and any(shard.is_file() for shard in path.glob("*.pt")))
            ):
                _raise_config_error(context, "fastdsac.demo_replay.path", "must identify a .pt file or directory of .pt shards")
            if fastdsac["replay_prescreen_enabled"]:
                _raise_config_error(context, "fastdsac.demo_replay", "replay prescreen is unsupported with demo replay")
    if fastdsac.get("enabled"):
        for name in ("actor_hidden_dim", "critic_hidden_dim"):
            width = fastdsac[name]
            if width < 4 or width % 4:
                _raise_config_error(context, f"fastdsac.{name}", "must be at least 4 and divisible by 4")
        if fastdsac["utd"] is not None and fastdsac["num_updates"] is not None:
            _raise_config_error(context, "fastdsac.utd", "cannot be combined with fastdsac.num_updates")
        q_low = fastdsac["v_min"] if fastdsac["qf_min"] is None else fastdsac["qf_min"]
        q_high = fastdsac["v_max"] if fastdsac["qf_max"] is None else fastdsac["qf_max"]
        if q_low >= q_high:
            _raise_config_error(context, "fastdsac.v_min", "Q lower bound must be less than upper bound")
        for legacy, alias, default in (
            ("actor_learning_rate", "actor_lr", None), ("num_steps", "n_step", 3),
            ("v_min", "qf_min", -100.0), ("v_max", "qf_max", 100.0),
        ):
            if fastdsac[alias] is not None and fastdsac[legacy] not in (default, fastdsac[alias]):
                _raise_config_error(context, f"fastdsac.{alias}", f"conflicts with fastdsac.{legacy}")
        if fastdsac["target_tau"] == 0:
            _raise_config_error(context, "fastdsac.target_tau", "must be positive")
        from opengigaflow.fast_dsac import validate_prescreen_settings, validate_rollout_noise_settings
        try:
            validate_rollout_noise_settings(fastdsac)
        except ValueError as error:
            _raise_config_error(context, "fastdsac.rollout_noise", str(error))
        try:
            validate_prescreen_settings(fastdsac)
        except ValueError as error:
            _raise_config_error(context, "fastdsac.replay_prescreen", str(error))
        from opengigaflow.fast_dsac import validate_actor_kl_settings, validate_actor_q_norm_settings
        try:
            validate_actor_q_norm_settings(fastdsac)
            validate_actor_kl_settings(fastdsac)
        except ValueError as error:
            _raise_config_error(context, "fastdsac", str(error))
        if fastdsac["critic_td_filter_drop_fraction"] > 0.95:
            _raise_config_error(context, "fastdsac.critic_td_filter_drop_fraction", "must be in [0.0, 0.95]")
        for opt in ("actor", "critic", "alpha"):
            for name in ("beta1", "beta2", "lr_end", "weight_decay", "max_grad_norm"):
                key = f"{opt}_{name}"
                value = fastdsac[key]
                if value is not None and (value < 0 or (name.startswith("beta") and value >= 1)):
                    _raise_config_error(context, f"fastdsac.{key}", "must be in [0, 1)" if name.startswith("beta") else "must be nonnegative")
        limits = []
        for name in ("min", "max", "init"):
            field_name = f"log_std_{name}"
            per_action = fastdsac[f"{field_name}_by_action"]
            if per_action is not None and len(per_action) != 2:
                _raise_config_error(context, f"fastdsac.{field_name}_by_action", "requires two values (longitudinal, lateral)")
            limits.append(per_action if per_action is not None else [fastdsac[field_name]] * 2)
        for low, high, init in zip(*limits):
            if not (all(math.isfinite(v) for v in (low, high, init)) and low < high and low <= init <= high):
                _raise_config_error(context, "fastdsac.log_std_init", "each finite range must contain its initial value")
    _validate_cross_field_constraints(config, context)


def _validate_map_resources(env, context):
    """Validate an environment's map path and count, returning the available map count."""
    map_dir = env["map_dir"]
    if not isinstance(map_dir, str) or not map_dir:
        _raise_config_error(context, "env.map_dir", "must be a non-empty path")
    if os.path.isfile(map_dir) and map_dir.endswith(".bin"):
        available_maps = 1
    elif os.path.isdir(map_dir):
        available_maps = sum(name.endswith(".bin") for name in os.listdir(map_dir))
    else:
        _raise_config_error(context, "env.map_dir", f"path does not exist: {map_dir}")
    if available_maps == 0:
        _raise_config_error(context, "env.map_dir", "contains no .bin maps")
    if env["num_maps"] > available_maps:
        _raise_config_error(
            context, "env.num_maps", f"requests {env['num_maps']} maps but only {available_maps} are available"
        )
    # Sorted order would silently train on the first files only; benchmark overlays carry no allow_map_subset
    if not env.get("eval_mode") and env.get("allow_map_subset") is False and env["num_maps"] < available_maps:
        _raise_config_error(
            context,
            "env.num_maps",
            f"requests {env['num_maps']} of {available_maps} available maps; set env.num_maps={available_maps} "
            "or env.allow_map_subset=true",
        )
    return available_maps


def opengigaflow_constructor_keys():
    from opengigaflow.ocean.drive.drive import Drive

    return set(inspect.signature(Drive.__init__).parameters) - {"self"}


def normalize_opengigaflow_benchmarks(environment_config, benchmarks, context):
    """Validate benchmark definitions and return normalized copies for merging."""
    if not isinstance(environment_config, Mapping):
        _raise_config_error(context, "env", "must be a mapping")
    accepted_environment_fields = opengigaflow_constructor_keys()
    unknown_environment_fields = set(environment_config) - accepted_environment_fields
    if unknown_environment_fields:
        _raise_config_error(
            context,
            "env",
            f"has unsupported fields: {', '.join(sorted(unknown_environment_fields))}",
        )

    normalized_benchmarks = []
    for benchmark_idx, benchmark in enumerate(benchmarks):
        benchmark_path = f"benchmarks[{benchmark_idx}]"
        if not isinstance(benchmark, Mapping):
            _raise_config_error(context, benchmark_path, "must be a mapping")
        benchmark_name = benchmark.get("name")
        if not isinstance(benchmark_name, str) or not benchmark_name.strip():
            _raise_config_error(context, f"{benchmark_path}.name", "must be a non-empty string")
        benchmark_name = benchmark_name.strip()
        benchmark_path = f"benchmark.{benchmark_name}"

        unknown_benchmark_fields = set(benchmark) - {"name", "seed", "num_scenarios", "env"}
        if unknown_benchmark_fields:
            _raise_config_error(
                context,
                benchmark_path,
                f"has unsupported fields: {', '.join(sorted(unknown_benchmark_fields))}",
            )

        benchmark_environment = benchmark.get("env")
        if not isinstance(benchmark_environment, Mapping):
            _raise_config_error(context, f"{benchmark_path}.env", "must be a mapping")
        unknown_environment_fields = set(benchmark_environment) - accepted_environment_fields
        if unknown_environment_fields:
            _raise_config_error(
                context,
                f"{benchmark_path}.env",
                f"has unsupported fields: {', '.join(sorted(unknown_environment_fields))}",
            )

        simulation_mode = benchmark_environment.get("simulation_mode")
        if simulation_mode not in ("gigaflow", "replay"):
            _raise_config_error(context, f"{benchmark_path}.env.simulation_mode", "must be 'gigaflow' or 'replay'")
        eval_training_render = benchmark_environment.get("eval_training_render", False)
        if not isinstance(eval_training_render, bool):
            _raise_config_error(
                context,
                f"{benchmark_path}.env.eval_training_render",
                "must be a boolean",
            )
        control_mode = benchmark_environment.get("control_mode")
        if control_mode is not None and (not isinstance(control_mode, str) or not control_mode):
            _raise_config_error(context, f"{benchmark_path}.env.control_mode", "must be a non-empty string")
        if control_mode is None and not eval_training_render:
            _raise_config_error(context, f"{benchmark_path}.env.control_mode", "must be a non-empty string")
        if eval_training_render and simulation_mode != "gigaflow":
            _raise_config_error(
                context,
                f"{benchmark_path}.env.eval_training_render",
                "is only supported in gigaflow mode",
            )

        seed = benchmark.get("seed")
        if seed is None:
            _raise_config_error(context, f"{benchmark_path}.seed", "must be a non-negative integer")
        _validate_value_constraint(seed, NONNEGATIVE_INT_CONSTRAINT, context, f"{benchmark_path}.seed")
        if seed > MAX_C_SEED:
            _raise_config_error(context, f"{benchmark_path}.seed", f"must not exceed the C RNG maximum {MAX_C_SEED}")
        num_scenarios = benchmark.get("num_scenarios")
        if num_scenarios is None:
            _raise_config_error(context, f"{benchmark_path}.num_scenarios", "must be a positive integer")
        _validate_value_constraint(
            num_scenarios,
            POSITIVE_INT_CONSTRAINT,
            context,
            f"{benchmark_path}.num_scenarios",
        )
        num_maps = benchmark_environment.get("num_maps")
        if num_maps is None:
            _raise_config_error(context, f"{benchmark_path}.env.num_maps", "must be a positive integer")
        _validate_value_constraint(num_maps, POSITIVE_INT_CONSTRAINT, context, f"{benchmark_path}.env.num_maps")

        max_agents_per_env = benchmark_environment.get("max_agents_per_env")
        single_agent_replay = simulation_mode == "replay" and control_mode == "control_sdc_only"
        if max_agents_per_env is None and not single_agent_replay and not eval_training_render:
            _raise_config_error(context, f"{benchmark_path}.env.max_agents_per_env", "must be a positive integer")
        if max_agents_per_env is not None:
            _validate_value_constraint(
                max_agents_per_env,
                POSITIVE_INT_CONSTRAINT,
                context,
                f"{benchmark_path}.env.max_agents_per_env",
            )
        max_scenarios_per_batch = benchmark_environment.get("max_scenarios_per_batch")
        if max_scenarios_per_batch is not None:
            _validate_value_constraint(
                max_scenarios_per_batch,
                POSITIVE_INT_CONSTRAINT,
                context,
                f"{benchmark_path}.env.max_scenarios_per_batch",
            )

        normalized_environment = copy.deepcopy(dict(benchmark_environment))
        map_dir = normalized_environment.get("map_dir")
        if not isinstance(map_dir, str) or not map_dir:
            _raise_config_error(context, f"{benchmark_path}.env.map_dir", "must be a non-empty path")
        normalized_environment["map_dir"] = os.path.abspath(map_dir)
        if max_agents_per_env is None:
            normalized_environment.pop("max_agents_per_env", None)

        normalized_benchmarks.append(
            {
                "name": benchmark_name,
                "seed": seed,
                "num_scenarios": num_scenarios,
                "env": normalized_environment,
            }
        )
    return normalized_benchmarks


def validate_opengigaflow_resources(config, context):
    """Check final filesystem inputs separately from config semantics."""
    _validate_map_resources(config["env"], context)

    load_model_path = config.get("load_model_path")
    if load_model_path is not None and not os.path.isfile(load_model_path):
        _raise_config_error(context, "load_model_path", f"checkpoint does not exist: {load_model_path}")

    eval_config = config.get("eval")
    if eval_config and eval_config.get("failure_replay_csv"):
        failure_csv = eval_config["failure_replay_csv"]
        if not os.path.isfile(failure_csv):
            _raise_config_error(context, "eval.failure_replay_csv", f"file does not exist: {failure_csv}")
