"""Discrete behavior-cloning anchor for Drive PPO."""
import inspect
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from opengigaflow.ocean.drive import binding
from opengigaflow.ocean.drive.drive import compute_effective_road_obs_count
from opengigaflow.ocean.torch import DriveBackbone, build_mlp_head


def action_table():
    return torch.cartesian_prod(torch.tensor(binding.JERK_LONG), torch.tensor(binding.JERK_LAT))


def discrete_labels(actions):
    long_jerk = actions[:, 0] * torch.where(actions[:, 0] < 0, 15., 4.)
    lat_jerk = actions[:, 1] * 4.
    long_idx = (long_jerk[:, None] - actions.new_tensor(binding.JERK_LONG)).abs().argmin(1)
    lat_idx = (lat_jerk[:, None] - actions.new_tensor(binding.JERK_LAT)).abs().argmin(1)
    return long_idx * len(binding.JERK_LAT) + lat_idx


def observation_layout(config):
    return dict(
        ego_features=binding.EGO_FEATURES,
        num_reward_coefs=binding.NUM_REWARD_COEFS if config['reward_conditioning'] else 0,
        goal_dim=config['num_goals'] * binding.GOAL_FEATURES,
        obs_slots_partners_n=config['obs_slots_partners_n'],
        partner_features=binding.PARTNER_FEATURES + binding.PARTNER_RELATIVE_VELOCITY_FEATURES,
        obs_slots_lane_kept=compute_effective_road_obs_count(config['obs_slots_lane_n'], config['obs_dropout_lane']),
        lane_features=binding.LANE_FEATURES + binding.LANE_SPEED_LIMIT_FEATURES,
        obs_slots_boundary_kept=compute_effective_road_obs_count(config['obs_slots_boundary_n'], config['obs_dropout_boundary']),
        boundary_features=binding.BOUNDARY_FEATURES,
        obs_slots_traffic_controls_n=config['obs_slots_traffic_controls_n'],
        traffic_control_features=binding.TRAFFIC_CONTROL_FEATURES + (
            binding.TRAFFIC_CONTROL_YELLOW_REMAINING_FEATURES if config['obs_traffic_light_yellow_remaining'] else 0),
    )


class DriveDiscreteBCAnchor(nn.Module):
    def __init__(self, policy_config, layout):
        super().__init__()
        backbone_args = {key: policy_config[key] for key in inspect.signature(DriveBackbone).parameters if key != 'env'}
        obs_dim = (layout['ego_features'] + layout['num_reward_coefs'] + layout['goal_dim']
                   + layout['obs_slots_partners_n'] * layout['partner_features']
                   + layout['obs_slots_lane_kept'] * layout['lane_features']
                   + layout['obs_slots_boundary_kept'] * layout['boundary_features']
                   + layout['obs_slots_traffic_controls_n'] * layout['traffic_control_features']
                   + binding.OBS_VALID_COUNT_FEATURES)
        env = SimpleNamespace(**layout, single_observation_space=SimpleNamespace(shape=(obs_dim,)))
        self.backbone = DriveBackbone(env, **backbone_args)
        self.actor_head = build_mlp_head(self.backbone.out_dim, policy_config['actor_hidden_size'],
                                         policy_config['actor_num_layers'], policy_config['actor_head_layer_norm'],
                                         len(action_table()), 0.01)
        self.obs_dim = sum(self.backbone.observation_block_widths)

    def get_action_logits(self, obs):
        return self.actor_head(self.backbone(obs))

    @classmethod
    def load(cls, path, policy, obs_dim, device):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if (checkpoint['obs_dim'] != obs_dim or checkpoint['num_classes'] != policy.action_dim
                or not torch.equal(checkpoint['action_table_physical'], policy.action_table_physical.cpu())):
            raise ValueError('BC anchor observation dimension or physical action table differs from PPO')
        anchor = cls(checkpoint['policy_config'], checkpoint['observation_layout'])
        backbone = policy.actor_backbone
        if (anchor.obs_dim != obs_dim or anchor.backbone.observation_block_widths != backbone.observation_block_widths
                or any(getattr(anchor.backbone, key) != getattr(backbone, key) for key in (
                    'obs_slots_partners_n', 'obs_slots_lane_kept', 'obs_slots_boundary_kept',
                    'obs_slots_traffic_controls_n', 'partner_features_count', 'lane_features_count',
                    'boundary_features_count', 'traffic_control_features_count'))):
            raise ValueError('BC anchor observation layout differs from PPO')
        conditioning = checkpoint['conditioning_slice']
        start, end = conditioning['start'], conditioning['end']
        nominal = torch.as_tensor(conditioning['values'], dtype=torch.float32)
        if (start != binding.EGO_FEATURES or end != start + binding.NUM_REWARD_COEFS
                or nominal.shape != (end - start,) or not nominal.isfinite().all()):
            raise ValueError('Invalid BC anchor conditioning slice')
        anchor.load_state_dict(checkpoint['state_dict'])
        anchor.conditioning_slice = conditioning
        return anchor.to(device).eval().requires_grad_(False)


def reset_conditioning(obs, conditioning):
    result = obs.clone()
    result[..., conditioning['start']:conditioning['end']] = obs.new_tensor(conditioning['values'])
    return result


def kl_coefficient(config, steps):
    if config['kl_coef_end'] is None:
        return config['kl_coef']
    fraction = min(steps / config['kl_coef_anneal_steps'], 1.0)
    return config['kl_coef'] + fraction * (config['kl_coef_end'] - config['kl_coef'])


def anchor_kl(logits, anchor_logits, direction):
    current_lp = logits.float().log_softmax(dim=-1)
    anchor_lp = anchor_logits.detach().float().log_softmax(dim=-1)
    source, target = (current_lp, anchor_lp) if direction == 'forward' else (anchor_lp, current_lp)
    loss = F.kl_div(source, target, reduction='none', log_target=True).sum(dim=-1).mean()
    entropy = -(anchor_lp.exp() * anchor_lp).sum(dim=-1).mean()
    return loss, entropy
