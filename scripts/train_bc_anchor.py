"""Train a discrete Drive BC anchor on existing SDC demonstration shards."""
import argparse
from pathlib import Path
import sys

import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opengigaflow.bc_anchor import DriveDiscreteBCAnchor, action_table, discrete_labels, observation_layout


def episode_split(episode_ids, val_ratio, seed):
    episodes = episode_ids.unique(sorted=True)
    if len(episodes) < 2 or not 0 < val_ratio < 1:
        raise ValueError('Need at least two episodes and 0 < val_ratio < 1')
    order = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))
    val_count = max(1, min(len(episodes) - 1, round(len(episodes) * val_ratio)))
    val = torch.isin(episode_ids, episodes[order[:val_count]])
    return ~val, val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--val-patience', type=int, default=10)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--class-weighted', action='store_true')
    parser.add_argument('--tensorboard-dir')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'opengigaflow/config/opengigaflow.yaml').read_text())
    policy_config = dict(config['policy'], action_type='discrete')
    layout = observation_layout(config['env'])
    model = DriveDiscreteBCAnchor(policy_config, layout).to(args.device)
    files = sorted(args.data_dir.glob('*.pt'))
    if not files:
        raise ValueError(f'No .pt shards in {args.data_dir}')
    observations, actions, episodes = [], [], []
    hours = 0.
    for path in files:
        shard = torch.load(path, map_location='cpu', weights_only=True)
        obs, act, ids = (shard[key] for key in ('observations', 'actions', 'episode_id'))
        if (obs.ndim != 2 or obs.shape[1] != model.obs_dim or act.shape != (len(obs), 2)
                or ids.shape != (len(obs),) or not obs.isfinite().all() or not act.isfinite().all()
                or (act.abs() > 1).any()):
            raise ValueError(f'Invalid demonstration shard {path}')
        observations.append(obs.float())
        actions.append(act.float())
        episodes.append(ids)
        hours += shard['metadata']['total_driving_hours']
    obs, labels, ids = torch.cat(observations), discrete_labels(torch.cat(actions)), torch.cat(episodes)
    train, val = episode_split(ids, args.val_ratio, args.seed)
    start = layout['ego_features']
    end = start + layout['num_reward_coefs']
    nominal = obs[train, start:end][0].clone()
    if not torch.allclose(obs[:, start:end], nominal.expand(len(obs), -1), atol=1e-5, rtol=0):
        raise ValueError('Demonstrations contain inconsistent reward conditioning')
    conditioning = dict(start=start, end=end, values=nominal.tolist())
    counts = torch.bincount(labels[train], minlength=len(action_table()))
    print('All class counts:', torch.bincount(labels, minlength=len(counts)).tolist(), flush=True)
    print('Train class counts:', counts.tolist(), flush=True)
    weights = None
    if args.class_weighted:
        weights = torch.where(counts > 0, counts.float().reciprocal(), 0.).to(args.device)
    train_loader = DataLoader(TensorDataset(obs[train], labels[train]), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(obs[val], labels[val]), batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_epochs)
    writer = None
    if args.tensorboard_dir:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(args.tensorboard_dir)
    output = args.output or Path('models/bc_anchors') / f'{args.data_dir.name}.pt'
    output.parent.mkdir(parents=True, exist_ok=True)
    best_loss, stale = float('inf'), 0
    for epoch in range(1, args.max_epochs + 1):
        model.train()
        train_loss = 0.
        for inputs, targets in train_loader:
            logits = model.get_action_logits(inputs.to(args.device))
            loss = F.cross_entropy(logits, targets.to(args.device), weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(inputs)
        scheduler.step()
        model.eval()
        val_loss, correct = 0., 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                targets = targets.to(args.device)
                logits = model.get_action_logits(inputs.to(args.device))
                val_loss += F.cross_entropy(logits, targets, reduction='sum').item()
                correct += (logits.argmax(-1) == targets).sum().item()
        val_loss /= len(val_loader.dataset)
        accuracy = correct / len(val_loader.dataset)
        train_loss /= len(train_loader.dataset)
        print(f'epoch={epoch} train_loss={train_loss:.6f} val_loss={val_loss:.6f} val_acc={accuracy:.6f}', flush=True)
        if writer:
            for key, value in dict(train_loss=train_loss, val_loss=val_loss, val_acc=accuracy).items():
                writer.add_scalar(key, value, epoch)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            torch.save(dict(state_dict=model.state_dict(), policy_config=policy_config,
                            observation_layout=layout, obs_dim=model.obs_dim, num_classes=len(counts),
                            action_table_physical=action_table(), conditioning_slice=conditioning,
                            data_summary=dict(driving_hours=hours, transitions=len(obs), best_val_loss=val_loss,
                                              best_val_acc=accuracy, best_epoch=epoch)), output)
        else:
            stale += 1
            if stale >= args.val_patience:
                break
    if writer:
        writer.close()
    print(f'Best anchor saved to {output}', flush=True)


if __name__ == '__main__':
    main()
