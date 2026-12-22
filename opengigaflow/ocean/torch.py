import contextlib

from torch import nn
import torch
import torch.nn.functional as F

import opengigaflow.pytorch
from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.fused_slot_encoder import fused_encode_and_pool, fused_encoder_active, validate_fused_encoder

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}
SLOT_COUNT_ATTRIBUTE_BY_ENCODER = {
    "lane_encoder": "obs_slots_lane_kept",
    "boundary_encoder": "obs_slots_boundary_kept",
    "partner_encoder": "obs_slots_partners_n",
    "traffic_control_encoder": "obs_slots_traffic_controls_n",
}


def build_mlp_head(in_features, hidden_size, num_layers, layer_norm, out_features, out_std):
    layers = []
    for _ in range(num_layers):
        layers.append(opengigaflow.pytorch.layer_init(nn.Linear(in_features, hidden_size)))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_size))
        layers.append(nn.ReLU())
        in_features = hidden_size
    layers.append(opengigaflow.pytorch.layer_init(nn.Linear(in_features, out_features), std=out_std))
    return nn.Sequential(*layers)


class DriveBackbone(nn.Module):
    """Ego, context and max-pooled slot encoders feeding one MLP."""

    fused_slot_encoder = False  # class default: tests build instances without __init__

    def _create_encoder(self, in_features, out_size):
        layers = [opengigaflow.pytorch.layer_init(nn.Linear(in_features, out_size))]
        if self.encoder_layer_norm:
            layers.append(nn.LayerNorm(out_size))
        layers.append(self.encoder_act_cls())
        layers.append(opengigaflow.pytorch.layer_init(nn.Linear(out_size, out_size)))
        return nn.Sequential(*layers)

    def _encode_and_pool(self, objects, valid_counts, encoder):
        if self.fused_slot_encoder and fused_encoder_active(objects):
            return fused_encode_and_pool(objects, valid_counts, encoder)

        # Dense encode + masked fill keeps shapes static for torch.compile; padded rows are rare.
        valid_mask = torch.arange(objects.shape[1], device=objects.device) < valid_counts.unsqueeze(1)
        encoded_objects = encoder(objects)
        masked_objects = encoded_objects.masked_fill(~valid_mask.unsqueeze(2), torch.finfo(encoded_objects.dtype).min)
        pooled = masked_objects.max(dim=1).values
        return torch.where(valid_counts.unsqueeze(1) == 0, pooled.new_zeros(()), pooled)

    def __init__(
        self,
        env,
        ego_input_size,
        partner_input_size,
        lane_input_size,
        boundary_input_size,
        traffic_control_input_size,
        context_input_size,
        backbone_hidden_size,
        backbone_num_layers,
        encoder_activation,
        encoder_layer_norm,
        backbone_activation,
        backbone_layer_norm,
        fused_slot_encoder,
    ):
        super().__init__()
        self.encoder_act_cls = ACTIVATIONS[encoder_activation]
        self.encoder_layer_norm = encoder_layer_norm
        self.ego_features_count = env.ego_features
        self.obs_slots_partners_n = env.obs_slots_partners_n
        self.partner_features_count = env.partner_features
        self.obs_slots_lane_kept = env.obs_slots_lane_kept
        self.obs_slots_boundary_kept = env.obs_slots_boundary_kept
        self.lane_features_count = env.lane_features
        self.boundary_features_count = env.boundary_features
        self.obs_slots_traffic_controls_n = env.obs_slots_traffic_controls_n
        self.traffic_control_features_count = env.traffic_control_features
        self.traffic_control_continuous_features = env.traffic_control_features - 2
        self.traffic_control_features_after_onehot = (
            self.traffic_control_continuous_features
            + binding.NUM_TRAFFIC_CONTROL_TYPES
            + binding.NUM_TRAFFIC_CONTROL_STATES
        )
        self.obs_valid_count_features = binding.OBS_VALID_COUNT_FEATURES
        self.context_dim = env.num_reward_coefs + env.goal_dim
        self.observation_block_widths = (
            self.ego_features_count,
            self.context_dim,
            self.obs_slots_partners_n * self.partner_features_count,
            self.obs_slots_lane_kept * self.lane_features_count,
            self.obs_slots_boundary_kept * self.boundary_features_count,
            self.obs_slots_traffic_controls_n * self.traffic_control_features_count,
            self.obs_valid_count_features,
        )
        observation_width = env.single_observation_space.shape[0]
        block_width = sum(self.observation_block_widths)
        if block_width != observation_width:
            raise ValueError(
                f"Drive observation blocks total {block_width}, expected {observation_width} "
                f"from observation space (ego, context, partner, lane, boundary, traffic control, "
                f"counts: {self.observation_block_widths})"
            )

        self.ego_encoder = self._create_encoder(self.ego_features_count, ego_input_size)
        encoders_out = ego_input_size
        if self.obs_slots_lane_kept > 0:
            self.lane_encoder = self._create_encoder(self.lane_features_count, lane_input_size)
            encoders_out += lane_input_size
        if self.obs_slots_boundary_kept > 0:
            self.boundary_encoder = self._create_encoder(self.boundary_features_count, boundary_input_size)
            encoders_out += boundary_input_size
        if self.obs_slots_partners_n > 0:
            self.partner_encoder = self._create_encoder(self.partner_features_count, partner_input_size)
            encoders_out += partner_input_size
        if self.obs_slots_traffic_controls_n > 0:
            self.traffic_control_encoder = self._create_encoder(
                self.traffic_control_features_after_onehot, traffic_control_input_size
            )
            encoders_out += traffic_control_input_size
        if self.context_dim > 0:
            self.context_encoder = self._create_encoder(self.context_dim, context_input_size)
            encoders_out += context_input_size

        self.fused_slot_encoder = fused_slot_encoder
        slot_encoder_names = ("lane_encoder", "boundary_encoder", "partner_encoder", "traffic_control_encoder")
        for encoder_name in slot_encoder_names:
            if fused_slot_encoder and hasattr(self, encoder_name):
                validate_fused_encoder(getattr(self, encoder_name))

        backbone_act_cls = ACTIVATIONS[backbone_activation]
        backbone_layers = []
        bb_in = encoders_out
        for _ in range(backbone_num_layers):
            backbone_layers.append(backbone_act_cls())
            backbone_layers.append(opengigaflow.pytorch.layer_init(nn.Linear(bb_in, backbone_hidden_size)))
            if backbone_layer_norm:
                backbone_layers.append(nn.LayerNorm(backbone_hidden_size))
            bb_in = backbone_hidden_size
        backbone_layers.append(backbone_act_cls())
        self.backbone = nn.Sequential(*backbone_layers)
        self.out_dim = backbone_hidden_size if backbone_num_layers > 0 else encoders_out

    def _slot_observations(self, observations):
        """Column blocks of the flat observations: ego, context, partner, lane, boundary, traffic control, counts."""
        blocks = []
        block_start = 0
        for block_width in self.observation_block_widths:
            blocks.append(observations[:, block_start : block_start + block_width])
            block_start += block_width
        return blocks

    def _one_hot_traffic_controls(self, traffic_control_objects):
        continuous = traffic_control_objects[:, :, : self.traffic_control_continuous_features]
        control_type = traffic_control_objects[:, :, self.traffic_control_continuous_features]
        control_state = traffic_control_objects[:, :, self.traffic_control_continuous_features + 1]
        type_onehot = F.one_hot(control_type.long(), num_classes=binding.NUM_TRAFFIC_CONTROL_TYPES).to(continuous.dtype)
        state_onehot = F.one_hot(control_state.long(), num_classes=binding.NUM_TRAFFIC_CONTROL_STATES).to(
            continuous.dtype
        )
        return torch.cat([continuous, type_onehot, state_onehot], dim=2)

    def forward(self, observations):
        (
            ego_observations,
            context_observations,
            partner_observations,
            lane_observations,
            boundary_observations,
            traffic_control_observations,
            count_observations,
        ) = self._slot_observations(observations)
        lane_counts, boundary_counts, partner_counts, traffic_control_counts = [
            count_observations[:, i].long().clamp_(0, capacity)
            for i, capacity in enumerate(
                (
                    self.obs_slots_lane_kept,
                    self.obs_slots_boundary_kept,
                    self.obs_slots_partners_n,
                    self.obs_slots_traffic_controls_n,
                )
            )
        ]

        feature_list = [self.ego_encoder(ego_observations)]
        if self.obs_slots_lane_kept > 0:
            lane_objects = lane_observations.view(-1, self.obs_slots_lane_kept, self.lane_features_count)
            feature_list.append(self._encode_and_pool(lane_objects, lane_counts, self.lane_encoder))
        if self.obs_slots_boundary_kept > 0:
            boundary_objects = boundary_observations.view(
                -1, self.obs_slots_boundary_kept, self.boundary_features_count
            )
            feature_list.append(self._encode_and_pool(boundary_objects, boundary_counts, self.boundary_encoder))
        if self.obs_slots_partners_n > 0:
            partner_objects = partner_observations.view(-1, self.obs_slots_partners_n, self.partner_features_count)
            feature_list.append(self._encode_and_pool(partner_objects, partner_counts, self.partner_encoder))
        if self.obs_slots_traffic_controls_n > 0:
            traffic_control_objects = self._one_hot_traffic_controls(
                traffic_control_observations.view(
                    -1, self.obs_slots_traffic_controls_n, self.traffic_control_features_count
                )
            )
            feature_list.append(
                self._encode_and_pool(traffic_control_objects, traffic_control_counts, self.traffic_control_encoder)
            )
        if self.context_dim > 0:
            feature_list.append(self.context_encoder(context_observations))
        return self.backbone(torch.cat(feature_list, dim=1))

    def pool_slot_counts(self, observations):
        _, _, partner_observations, lane_observations, boundary_observations, traffic_control_observations, _ = (
            self._slot_observations(observations)
        )
        pools = []
        if self.obs_slots_lane_kept > 0:
            lane_objects = lane_observations.view(-1, self.obs_slots_lane_kept, self.lane_features_count)
            pools.append(("pool_lane", self.lane_encoder, lane_objects))
        if self.obs_slots_boundary_kept > 0:
            boundary_objects = boundary_observations.view(
                -1, self.obs_slots_boundary_kept, self.boundary_features_count
            )
            pools.append(("pool_boundary", self.boundary_encoder, boundary_objects))
        if self.obs_slots_partners_n > 0:
            partner_objects = partner_observations.view(-1, self.obs_slots_partners_n, self.partner_features_count)
            pools.append(("pool_partner", self.partner_encoder, partner_objects))
        if self.obs_slots_traffic_controls_n > 0:
            traffic_control_objects = self._one_hot_traffic_controls(
                traffic_control_observations.view(
                    -1, self.obs_slots_traffic_controls_n, self.traffic_control_features_count
                )
            )
            pools.append(("pool_traffic", self.traffic_control_encoder, traffic_control_objects))

        counts = {}
        for pool_name, encoder, objects in pools:
            winners = encoder(objects).max(dim=1).indices
            slot_counts = torch.zeros(
                observations.shape[0], objects.shape[1], device=observations.device, dtype=torch.int64
            )
            counts[pool_name] = slot_counts.scatter_add(1, winners, torch.ones_like(winners))
        return counts


class Drive(nn.Module):
    def __init__(
        self,
        env,
        ego_input_size: int,
        partner_input_size: int,
        lane_input_size: int,
        boundary_input_size: int,
        traffic_control_input_size: int,
        context_input_size: int,
        backbone_hidden_size: int,
        backbone_num_layers: int,
        actor_hidden_size: int,
        actor_num_layers: int,
        critic_hidden_size: int,
        critic_num_layers: int,
        encoder_activation: str,
        encoder_layer_norm: bool,
        backbone_activation: str,
        backbone_layer_norm: bool,
        action_type: str,
        actor_head_layer_norm: bool = False,
        critic_head_layer_norm: bool = False,
        fp32_heads: bool = False,
        fused_slot_encoder: bool = False,
        continuous_std_min: float | None = None,
        continuous_std_max: float | None = None,
    ):
        super().__init__()

        action_long = torch.tensor(binding.JERK_LONG, dtype=torch.float32)
        action_lat = torch.tensor(binding.JERK_LAT, dtype=torch.float32)

        long_norm = torch.where(
            action_long < 0.0,
            action_long / -action_long[0],
            action_long / action_long[-1],
        )
        lat_norm = action_lat / action_lat[-1]

        # row k: the [-1, 1] (long, lat) of discrete class k = long_idx * num_lat + lat_idx, the env's decode order
        num_lat = lat_norm.numel()
        num_classes = long_norm.numel() * num_lat
        k = torch.arange(num_classes)
        action_table = torch.stack([long_norm[k // num_lat], lat_norm[k % num_lat]], dim=-1)
        self.register_buffer("action_table", action_table, persistent=False)
        # The env decode is piecewise, so expectations must be taken in physical space, not normalized space.
        action_table_physical = torch.stack([action_long[k // num_lat], action_lat[k % num_lat]], dim=-1)
        self.register_buffer("action_table_physical", action_table_physical, persistent=False)
        self.action_long_neg_scale = float(-action_long[0])
        self.action_long_pos_scale = float(action_long[-1])
        self.action_lat_scale = float(action_lat[-1])

        backbone_args = {
            "env": env,
            "ego_input_size": ego_input_size,
            "partner_input_size": partner_input_size,
            "lane_input_size": lane_input_size,
            "boundary_input_size": boundary_input_size,
            "traffic_control_input_size": traffic_control_input_size,
            "context_input_size": context_input_size,
            "backbone_hidden_size": backbone_hidden_size,
            "backbone_num_layers": backbone_num_layers,
            "encoder_activation": encoder_activation,
            "encoder_layer_norm": encoder_layer_norm,
            "backbone_activation": backbone_activation,
            "backbone_layer_norm": backbone_layer_norm,
            "fused_slot_encoder": fused_slot_encoder,
        }
        self.actor_backbone = DriveBackbone(**backbone_args)
        self.critic_backbone = DriveBackbone(**backbone_args)

        self.is_continuous = action_type == "continuous"
        self.action_dim = env.single_action_space.shape[0] if self.is_continuous else num_classes
        actor_output_dim = self.action_dim * 2 if self.is_continuous else self.action_dim
        backbone_out_dim = self.actor_backbone.out_dim
        self.actor_head = build_mlp_head(
            backbone_out_dim, actor_hidden_size, actor_num_layers, actor_head_layer_norm, actor_output_dim, 0.01
        )
        self.critic_head = build_mlp_head(
            backbone_out_dim, critic_hidden_size, critic_num_layers, critic_head_layer_norm, 1, 1
        )
        if (
            continuous_std_min is not None
            and continuous_std_max is not None
            and continuous_std_min > continuous_std_max
        ):
            raise ValueError(
                f"continuous_std_min ({continuous_std_min}) must be <= continuous_std_max ({continuous_std_max})"
            )
        self.continuous_std_min = continuous_std_min
        self.continuous_std_max = continuous_std_max
        self.fp32_heads = fp32_heads

    def forward(self, observations):
        actor_hidden = self.actor_backbone(observations)
        critic_hidden = self.critic_backbone(observations)
        return self._run_heads(actor_hidden, critic_hidden)

    def _run_heads(self, actor_hidden, critic_hidden):
        head_context = contextlib.nullcontext()
        if self.fp32_heads:
            head_context = torch.autocast(device_type=actor_hidden.device.type, enabled=False)
            actor_hidden = actor_hidden.float()
            critic_hidden = critic_hidden.float()
        with head_context:
            if self.is_continuous:
                params = self.actor_head(actor_hidden)
                loc, scale = torch.split(params, self.action_dim, dim=1)
                std = torch.nn.functional.softplus(scale) + 1e-4
                if self.continuous_std_min is not None or self.continuous_std_max is not None:
                    std = torch.clamp(std, min=self.continuous_std_min, max=self.continuous_std_max)
                actions = torch.distributions.Normal(loc, std)
            else:
                actions = self.actor_head(actor_hidden)
            value = self.critic_head(critic_hidden)
        return actions, value

    def forward_eval(self, x):
        return self.forward(x)

    def matmul_flops_per_transition(self):
        """Matmul FLOPs of one observation row through actor and critic: (forward, forward + backward)."""
        forward_flops = 0.0
        backward_flops = 0.0
        for name, module in self.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            network_name, _, layer_path = name.partition(".")
            encoder_name = layer_path.partition(".")[0]
            rows_per_transition = 1
            if encoder_name in SLOT_COUNT_ATTRIBUTE_BY_ENCODER:
                network = getattr(self, network_name)
                rows_per_transition = getattr(network, SLOT_COUNT_ATTRIBUTE_BY_ENCODER[encoder_name])
            weight_count = module.in_features * module.out_features
            layer_flops = opengigaflow.pytorch.FLOPS_PER_MULTIPLY_ADD * rows_per_transition * weight_count
            # observations need no gradient, so an encoder's first layer only computes its weight gradient
            reads_observations = encoder_name.endswith("_encoder") and layer_path.endswith(".0")
            weight_gradient_flops = layer_flops
            input_gradient_flops = 0.0 if reads_observations else layer_flops
            forward_flops += layer_flops
            backward_flops += weight_gradient_flops + input_gradient_flops
        return forward_flops, forward_flops + backward_flops

    def pool_slot_counts(self, observations):
        return self.actor_backbone.pool_slot_counts(observations)

    def discrete_actions_to_continuous(self, actions):
        return self.action_table[actions.long()]

    def discrete_probs_to_continuous_mean(self, probs):
        mean_physical = probs @ self.action_table_physical.to(probs.dtype)
        mean_long = mean_physical[..., 0]
        mean_long_norm = torch.where(
            mean_long < 0.0,
            mean_long / self.action_long_neg_scale,
            mean_long / self.action_long_pos_scale,
        )
        # low-precision matmul can overshoot the [-1, 1] bounds by an epsilon
        return torch.stack([mean_long_norm, mean_physical[..., 1] / self.action_lat_scale], dim=-1).clamp_(-1.0, 1.0)


class FastDSACDriveActor(nn.Module):
    is_continuous = True

    def __init__(self, backbone, head, fp32_heads):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.fp32_heads = fp32_heads

    def forward_features(self, features, *, clip=None, saturation=None, return_distribution=False):
        if self.fp32_heads:
            with torch.autocast(device_type=features.device.type, enabled=False):
                return self.head(features.float(), clip=clip, saturation=saturation, return_distribution=return_distribution)
        return self.head(features, clip=clip, saturation=saturation, return_distribution=return_distribution)

    def forward(self, observations, *, clip=None, saturation=None, return_distribution=False):
        return self.forward_features(self.backbone(observations), clip=clip, saturation=saturation, return_distribution=return_distribution)

    def get_actions(self, observations, is_deterministic=False, *, return_log_prob=True, noise_scale: torch.Tensor | None = None):
        features = self.backbone(observations)
        if self.fp32_heads:
            with torch.autocast(device_type=features.device.type, enabled=False):
                return self.head.get_actions(features.float(), is_deterministic, return_log_prob=return_log_prob, noise_scale=noise_scale)
        return self.head.get_actions(features, is_deterministic, return_log_prob=return_log_prob, noise_scale=noise_scale)

    def distribution_parameters(self, observations):
        features = self.backbone(observations)
        with torch.autocast(device_type=features.device.type, enabled=False) if self.fp32_heads else contextlib.nullcontext():
            return self.head.distribution_parameters(features.float() if self.fp32_heads else features)

    def forward_eval(self, observations):
        mean, std = self.distribution_parameters(observations)
        distribution = torch.distributions.Normal(mean, std)
        if self.head.squashed:
            distribution = opengigaflow.pytorch.TanhNormal(
                distribution, torch.distributions.TanhTransform(cache_size=1)
            )
        return distribution, None

    def pool_slot_counts(self, observations):
        return self.backbone.pool_slot_counts(observations)


def _functional_call_detached(module, *args, **kwargs):
    weights = {name: parameter.detach() for name, parameter in module.named_parameters()}
    return torch.func.functional_call(module, weights, args, kwargs)


def build_fastdsac_critic_encoder(in_features, embed_dim, device=None):
    if not embed_dim:
        return None
    return nn.Sequential(
        opengigaflow.pytorch.layer_init(nn.Linear(in_features, embed_dim)),
        nn.LayerNorm(embed_dim),
        nn.GELU(),
    ).to(device)


class FastDSACDriveCritic(nn.Module):
    def __init__(self, backbone, head, fp32_heads, *, action_encoder=None, obs_encoder=None):
        super().__init__()
        self.backbone = backbone
        self.obs_encoder = obs_encoder
        self.action_encoder = action_encoder
        self.head = head
        self.fp32_heads = fp32_heads

    def forward_features(self, features, actions, *, mean_only=False):
        if self.fp32_heads:
            features, actions = features.float(), actions.float()
        head_context = (
            torch.autocast(device_type=features.device.type, enabled=False)
            if self.fp32_heads
            else contextlib.nullcontext()
        )
        with head_context:
            if mean_only:
                if self.obs_encoder is not None:
                    features = _functional_call_detached(self.obs_encoder, features)
                if self.action_encoder is not None:
                    actions = _functional_call_detached(self.action_encoder, actions)
                return _functional_call_detached(self.head, features, actions, mean_only=True)
            if self.obs_encoder is not None:
                features = self.obs_encoder(features)
            if self.action_encoder is not None:
                actions = self.action_encoder(actions)
            return self.head(features, actions)

    def forward(self, observations, actions):
        return self.forward_features(self.backbone(observations), actions)

    def policy_values(self, observations, actions):
        with torch.no_grad():
            features = self.backbone(observations)
        return self.forward_features(features, actions, mean_only=True)


class FastDSACIndependentCritic(nn.Module):
    def __init__(self, qnet1, qnet2):
        super().__init__()
        self.qnet1 = qnet1
        self.qnet2 = qnet2

    def forward(self, observations, actions):
        return self.qnet1(observations, actions), self.qnet2(observations, actions)

    def policy_values(self, observations, actions):
        return self.qnet1.policy_values(observations, actions), self.qnet2.policy_values(observations, actions)


def fastdsac_matmul_flops(actor, critic, target_critic):
    def backbone_flops(backbone):
        forward = backward = 0
        for name, layer in backbone.named_modules():
            if not isinstance(layer, nn.Linear):
                continue
            encoder_name = name.partition(".")[0]
            slots = getattr(backbone, SLOT_COUNT_ATTRIBUTE_BY_ENCODER[encoder_name]) \
                if encoder_name in SLOT_COUNT_ATTRIBUTE_BY_ENCODER else 1
            flops = opengigaflow.pytorch.FLOPS_PER_MULTIPLY_ADD * slots * layer.in_features * layer.out_features
            forward += flops
            backward += flops if encoder_name.endswith("_encoder") and name.endswith(".0") else 2 * flops
        return forward, backward

    def head_flops(head):
        if head is None:
            return 0.0
        return opengigaflow.pytorch.FLOPS_PER_MULTIPLY_ADD * sum(
            layer.in_features * layer.out_features for layer in head.modules() if isinstance(layer, nn.Linear)
        )

    def action_encoder_backward_flops(encoder):
        if encoder is None:
            return 0.0
        linear_layers = [layer for layer in encoder.modules() if isinstance(layer, nn.Linear)]
        if not linear_layers:
            return 0.0
        # Replay actions need no input gradient during Critic TD updates, so the first Linear only computes dL/dW.
        first = opengigaflow.pytorch.FLOPS_PER_MULTIPLY_ADD * linear_layers[0].in_features * linear_layers[0].out_features
        rest = opengigaflow.pytorch.FLOPS_PER_MULTIPLY_ADD * sum(
            layer.in_features * layer.out_features for layer in linear_layers[1:]
        )
        return first + 2 * rest

    def critic_flops(model):
        branches = (model.qnet1, model.qnet2) if isinstance(model, FastDSACIndependentCritic) else (model,)
        forward = backward = policy_forward_backward = 0
        for branch in branches:
            backbone_forward, backbone_backward = backbone_flops(branch.backbone)
            obs_encoder_forward = head_flops(branch.obs_encoder)
            action_encoder_forward = head_flops(branch.action_encoder)
            head_forward = head_flops(branch.head)
            q_heads = (branch.head.qnet1, branch.head.qnet2) if hasattr(branch.head, "qnet1") else (branch.head,)
            forward += backbone_forward + obs_encoder_forward + action_encoder_forward + head_forward
            backward += (
                backbone_backward
                + 2 * obs_encoder_forward
                + action_encoder_backward_flops(branch.action_encoder)
                + 2 * head_forward
            )
            std_head_forward = sum(
                head_flops(q_head.std) + head_flops(getattr(q_head, "std_dn", None)) for q_head in q_heads
            )
            mean_head_forward = head_forward - std_head_forward
            # In policy_values, backbone and obs_encoder carry no grad; action_encoder and mean Q heads run with
            # detached weights (1x forward + 1x input-grad backward).
            policy_forward_backward += (
                backbone_forward + obs_encoder_forward + 2 * (action_encoder_forward + mean_head_forward)
            )
        return forward, backward, policy_forward_backward

    actor_backbone_forward, actor_backbone_backward = backbone_flops(actor.backbone)
    actor_head_forward = head_flops(actor.head)
    actor_forward = actor_backbone_forward + actor_head_forward
    actor_backward = actor_backbone_backward + 2 * actor_head_forward
    critic_forward, critic_backward, policy_critic_flops = critic_flops(critic)
    target_forward, _, _ = critic_flops(target_critic)

    return (
        actor_forward,
        actor_forward + target_forward + critic_forward + critic_backward,
        actor_forward + actor_backward + policy_critic_flops,
    )


def describe_fastdsac_network(learner):
    def describe(module):
        if module is None:
            return None
        return {
            "linear_layers": [
                (name, layer.in_features, layer.out_features)
                for name, layer in module.named_modules() if isinstance(layer, nn.Linear)
            ],
            "parameters": sum(parameter.numel() for parameter in module.parameters()),
        }

    first_branch = learner.qnet.qnet1 if isinstance(learner.qnet, FastDSACIndependentCritic) else learner.qnet
    return {
        "actor_backbone": describe(learner.actor.backbone),
        "actor_head": describe(learner.actor.head),
        "critic": describe(learner.qnet),
        "critic_obs_encoder": describe(getattr(first_branch, "obs_encoder", None)),
        "critic_action_encoder": describe(getattr(first_branch, "action_encoder", None)),
        "compact_heads": bool(learner.args.compact_heads),
        "critic_head_layer_norm": bool(learner.args.critic_head_layer_norm),
        "critic_backbone": learner.args.critic_backbone,
        "critic_obs_embed_dim": int(learner.args.critic_obs_embed_dim),
        "critic_action_embed_dim": int(learner.args.critic_action_embed_dim),
        "target_critic_parameters": sum(parameter.numel() for parameter in learner.qnet_target.parameters()),
    }


def build_fastdsac_backbone(env, policy_config, device):
    encoder_keys = (
        "ego_input_size", "partner_input_size", "lane_input_size", "boundary_input_size",
        "traffic_control_input_size", "context_input_size", "backbone_hidden_size", "backbone_num_layers",
        "encoder_activation", "encoder_layer_norm", "backbone_activation", "backbone_layer_norm",
        "fused_slot_encoder",
    )
    return DriveBackbone(env, **{key: policy_config[key] for key in encoder_keys}).to(device)


def build_fastdsac_actor(env, policy_config, args, device):
    from opengigaflow.fast_dsac import Actor

    backbone = build_fastdsac_backbone(env, policy_config, device)
    head = Actor(
        backbone.out_dim, env.single_action_space.shape[0], args.num_envs, args.actor_hidden_dim,
        std_min=args.std_min, std_max=args.std_max, log_std_init=args.log_std_init, device=device,
        compact_head=args.compact_heads, action_distribution=args.action_distribution,
    )
    return FastDSACDriveActor(backbone, head, policy_config["fp32_heads"])


def build_fastdsac_drive(env, policy_config, args, device):
    from opengigaflow.fast_dsac import Critic, GaussianQNetwork, build_fastdsac

    n_obs = env.single_observation_space.shape[0]
    n_act = env.single_action_space.shape[0]
    fp32_heads = policy_config["fp32_heads"]

    def actor_factory():
        return build_fastdsac_actor(env, policy_config, args, device)

    def build_critic_branch(head_cls):
        backbone = build_fastdsac_backbone(env, policy_config, device)
        obs_encoder = build_fastdsac_critic_encoder(backbone.out_dim, args.critic_obs_embed_dim, device)
        action_encoder = build_fastdsac_critic_encoder(n_act, args.critic_action_embed_dim, device)
        head_obs_dim = args.critic_obs_embed_dim or backbone.out_dim
        head_act_dim = args.critic_action_embed_dim or n_act
        head = head_cls(
            head_obs_dim, head_act_dim, args.critic_hidden_dim, args.v_min, args.v_max, device,
            compact_head=args.compact_heads, head_layer_norm=args.critic_head_layer_norm,
            two_scale_critic_enabled=args.two_scale_critic_enabled,
        )
        return FastDSACDriveCritic(
            backbone, head, fp32_heads, action_encoder=action_encoder, obs_encoder=obs_encoder
        )

    def critic_factory():
        return build_critic_branch(Critic)

    def independent_critic_factory():
        return FastDSACIndependentCritic(
            build_critic_branch(GaussianQNetwork),
            build_critic_branch(GaussianQNetwork),
        )

    critic_factories = {"shared": critic_factory, "independent": independent_critic_factory}
    return build_fastdsac(
        args, n_obs, n_act, device, actor_factory=actor_factory, critic_factory=critic_factories[args.critic_backbone]
    )
