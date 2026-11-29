"""Paired frozen-checkpoint pooling ablations and valid-patch vector statistics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from experiments.experiment import autocast, book_windows, models, open_bytes, windows
from model.pooling import interval_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--windows', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    root = Path(args.run)
    config = argparse.Namespace(**json.loads((root/'config.json').read_text()))
    config.compile = False
    torch.manual_seed(args.seed)
    data = open_bytes(config.data, config.eval_split)
    lengths = book_windows(config.data, config.eval_split, len(data), config.length)
    candidates = [s for s, n in lengths.items() if n == config.length]
    starts = np.random.default_rng(args.seed).choice(candidates, min(args.windows, len(candidates)), replace=False).tolist()
    name = '-'.join(map(str, config.layers_per_scale[0]))
    model = models(config, torch.device('cuda'))[name].eval()
    model.load_state_dict(torch.load(root/'weights.pt', map_location='cuda', weights_only=True)[name])
    pool = model.pooling[0]
    eta = pool.eta.item()
    stats = {}
    raw_losses = {key: [] for key in ('full', 'no_mean', 'mean_only')}

    def observe(module, inputs, output):
        hidden, ends = inputs
        values = module.value(hidden)
        mean = module.mean(values, ends).float()
        attention = interval_attention(module.attention(values), values, ends).float() * module.eta.float()
        full = mean + attention
        span = ends.diff(dim=-1)
        for label, valid in [('all', span > 0), ('multi_byte', span > 1), ('single_byte', span == 1)]:
            m, a, f = mean[valid], attention[valid], full[valid]
            if not len(m):
                continue
            mn, an, fn = m.norm(dim=-1), a.norm(dim=-1), f.norm(dim=-1)
            cosine = F.cosine_similarity(m, a, dim=-1)
            direction_change = (F.normalize(f, dim=-1) - F.normalize(a, dim=-1)).norm(dim=-1)
            fields = dict(mean_norm=mn, weighted_attention_norm=an, mean_to_attention_ratio=mn/an.clamp_min(1e-20),
                          mean_to_full_ratio=mn/fn.clamp_min(1e-20), cosine_mean_attention=cosine,
                          normalized_direction_change=direction_change)
            group = stats.setdefault(label, dict(patches=0, sums={}))
            group['patches'] += len(m)
            for key, v in fields.items():
                group['sums'][key] = group['sums'].get(key, 0.) + v.double().sum().item()

    with torch.no_grad():
        for start in starts:
            tokens = windows(data, [start], config.length, torch.device('cuda'))
            hook = pool.register_forward_hook(observe)
            with autocast(torch.device('cuda')):
                result = model(tokens, config.group_size)
            hook.remove()
            actions = result['actions']
            raw_losses['full'].append(result['byte_loss'].item())
            del result
            hook = pool.mean.register_forward_hook(lambda module, inputs, out: torch.zeros_like(out))
            with autocast(torch.device('cuda')):
                result = model(tokens, config.group_size, actions=actions)
            raw_losses['no_mean'].append(result['byte_loss'].item())
            del result
            hook.remove()
            pool.eta.zero_()
            with autocast(torch.device('cuda')):
                result = model(tokens, config.group_size, actions=actions)
            raw_losses['mean_only'].append(result['byte_loss'].item())
            del result
            pool.eta.fill_(eta)
    report = dict(run=str(root), seed=args.seed, windows=len(starts), starts=starts, bytes=len(starts)*config.length,
                  trajectories=config.group_size, precision='bf16 autocast', eta=eta,
                  statistics={key: dict(patches=value['patches'], **{k:v/value['patches'] for k,v in value['sums'].items()})
                              for key,value in stats.items()}, modes={})
    for mode, losses in raw_losses.items():
        nll = float(np.mean(losses))
        differences = np.array(losses) - raw_losses['full']
        report['modes'][mode] = dict(nll=nll, ppl=float(np.exp(nll)), delta_nll=float(differences.mean()),
                                    window_nll=losses)
    (root/'pooling-contribution.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
