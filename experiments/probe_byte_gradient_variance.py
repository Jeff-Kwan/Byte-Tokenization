"""Measure conditional byte-gradient variation over sampled segmentations on train windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.experiment import autocast, book_windows, models, open_bytes, windows
from model.route_dedup import first_occurrences


def parameter_group(name):
    if name.startswith(('embedding.', 'stages.0.')):
        return 'fine'
    if name.startswith('stages.1.'):
        return 'coarse'
    if name.startswith(('pooling.', 'pool_norms.')):
        return 'pooling'
    return name.split('.')[0]


def byte_gradients(model):
    groups = {}
    for name, parameter in model.named_parameters():
        if not name.startswith('gates.') and parameter.grad is not None:
            groups.setdefault(parameter_group(name), []).append(parameter.grad.detach().float().flatten().cpu())
    return {key: torch.cat(parts) for key, parts in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--initialization', action='store_true')
    parser.add_argument('--batches', type=int, default=3)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.run)
    config = argparse.Namespace(**json.loads((root/'config.json').read_text()))
    config.compile = True
    config.deduplicate_routes = False
    config.single_route_ntp = False
    torch.manual_seed(config.seed)
    name = '-'.join(map(str, config.layers_per_scale[0]))
    device = torch.device('cuda')
    model = models(config, device)[name].train()
    if not args.initialization:
        model.load_state_dict(torch.load(root/'weights.pt', map_location=device, weights_only=True)[name])
    data = open_bytes(config.data, 'train')
    candidates = list(book_windows(config.data, 'train', len(data), config.length, drop_tails=True))
    rng = np.random.default_rng(config.seed + 100)
    torch.manual_seed(config.seed + 100)
    report = dict(run=str(root), initialization=args.initialization, split='train',
                  batch=config.batch_size, length=config.length, group=config.group_size,
                  precision='bf16 autocast', batches=[])
    for _ in range(args.batches):
        starts = rng.choice(candidates, config.batch_size, replace=False).tolist()
        tokens = windows(data, starts, config.length, device)
        with torch.no_grad(), autocast(device):
            fine = model.stages[0](model.embedding(tokens))[:, None]
            probs = model.gates[0](fine).squeeze(-1).float().sigmoid()
            actions = torch.rand(config.batch_size, config.group_size, config.length, device=device) < probs
        first = first_occurrences(actions)
        unique = (first == torch.arange(config.group_size, device=device)).sum(1).tolist()
        gradients = {}
        losses = []
        for slot in range(config.group_size):
            model.zero_grad(set_to_none=True)
            with autocast(device):
                result = model(tokens, 1, actions=(actions[:, slot:slot+1],))
            result['byte_loss'].backward()
            losses.append(result['byte_loss'].item())
            for group, value in byte_gradients(model).items():
                gradients.setdefault(group, []).append(value)
            del result
        model.zero_grad(set_to_none=True)
        with autocast(device):
            result = model(tokens, 1, actions=(actions[:, :1],))
        result['byte_loss'].backward()
        repeated = byte_gradients(model)
        repeated['all'] = torch.cat(list(repeated.values()))
        del result
        model.zero_grad(set_to_none=True)
        with autocast(device):
            result = model(tokens, config.group_size, actions=(actions,))
        result['byte_loss'].backward()
        full_gradients = byte_gradients(model)
        full_gradients['all'] = torch.cat(list(full_gradients.values()))
        del result
        stats = {}
        gradients['all'] = [torch.cat([g[i] for g in gradients.values()]) for i in range(config.group_size)]
        for group, samples in gradients.items():
            g = torch.stack(samples).double()
            mean = g.mean(0)
            mean_sq = mean.square().sum()
            variance = (g-mean).square().sum(1).mean()
            norms = g.norm(dim=1)
            cosine = (g @ mean) / (norms * mean.norm()).clamp_min(1e-30)
            stats[group] = dict(mean_gradient_norm=mean.norm().item(),
                               repeated_route_relative_l2=((g[0]-repeated[group].double()).norm()/g[0].norm().clamp_min(1e-30)).item(),
                               mean_vs_full_group_relative_l2=((mean-full_gradients[group].double()).norm()/mean.norm().clamp_min(1e-30)).item(),
                               mean_route_gradient_norm=norms.mean().item(),
                               rms_deviation_to_mean_norm=(variance/mean_sq.clamp_min(1e-30)).sqrt().item(),
                               mean_cosine_to_group_gradient=cosine.mean().item(),
                               min_cosine_to_group_gradient=cosine.min().item())
        report['batches'].append(dict(starts=starts, unique_routes_per_window=unique, byte_nll=losses, gradients=stats))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
