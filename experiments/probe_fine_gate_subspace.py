"""Describe centered fine-state covariance before and after removing a linear gate direction."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from experiments.experiment import models, open_bytes, book_windows, windows, autocast


def spectrum(covariance):
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0).flip(0)
    variance = eigenvalues.sum()
    mass = eigenvalues / variance.clamp_min(1e-30)
    return dict(total_variance=float(variance), eigenvalues=eigenvalues.tolist(),
                entropy_effective_rank=float((-(mass * mass.clamp_min(1e-30).log()).sum()).exp()),
                participation_rank=float(1 / mass.square().sum()),
                dimensions_90pct=int(torch.searchsorted(mass.cumsum(0), .90)) + 1,
                dimensions_95pct=int(torch.searchsorted(mass.cumsum(0), .95)) + 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--windows', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = Path(args.run)
    config = argparse.Namespace(**json.loads((run / 'config.json').read_text()))
    config.compile = False
    config.fused_regions = False
    device = torch.device('cuda')
    name, model = next(iter(models(config, device).items()))
    checkpoint = run / 'weights.pt'
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)[name])
    model.eval()
    gate = model.gates[0]
    if not isinstance(gate, torch.nn.Linear):
        raise ValueError('This probe requires a direct linear emission gate')
    direction = gate.weight.detach().cpu().double().flatten()
    direction /= direction.norm()
    projector = torch.eye(direction.numel(), dtype=torch.float64) - direction.outer(direction)
    data = open_bytes(config.data, 'validation')
    candidates = list(book_windows(config.data, 'validation', len(data), config.length, drop_tails=True))
    starts = np.random.default_rng(20261201).choice(candidates, args.windows, replace=False).tolist()
    sums = []; seconds = []; per_window = []
    groups = {key: [] for key in ('emit', 'skip')}
    with torch.inference_mode():
        for start in starts:
            tokens = windows(data, [start], config.length, device)
            with autocast(device):
                hidden = model.stages[0](model.embedding(tokens))
            h = hidden.flatten(0, 1).cpu().double()
            decision = (h @ gate.weight.detach().cpu().double().flatten() + float(gate.bias.detach())) >= 0
            for key, mask in [('emit', decision), ('skip', ~decision)]:
                values = h[mask]
                groups[key].append((len(values), values.sum(0), values.T @ values))
            center = h - h.mean(0)
            covariance = center.T @ center / len(h)
            orthogonal = projector @ covariance @ projector
            fraction = float(direction @ covariance @ direction / covariance.trace())
            per_window.append(dict(start=start, removed_variance_fraction=fraction,
                                   full=spectrum(covariance), orthogonal=spectrum(orthogonal)))
            sums.append(h.sum(0)); seconds.append(h.T @ h)
    count = args.windows * config.length
    mean = sum(sums) / count
    covariance = sum(seconds) / count - mean.outer(mean)
    orthogonal = projector @ covariance @ projector
    along = direction @ covariance @ direction
    torch.testing.assert_close(covariance.trace(), orthogonal.trace() + along)
    mean_energy = mean.square().sum()
    energy = covariance.trace() + mean_energy
    report = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  split='validation', starts=starts, bytes=count, width=len(direction),
                  arithmetic='BF16 forward, CPU float64 covariance; population centered across sampled bytes',
                  gate_weight_norm=float(gate.weight.float().norm()), gate_bias=float(gate.bias.detach()),
                  centered_variance_removed_fraction=float(along / covariance.trace()),
                  centered_variance_retained_fraction=float(orthogonal.trace() / covariance.trace()),
                  uncentered_energy_removed_fraction=float((along + mean.dot(direction).square()) / energy),
                  mean_squared_norm=float(energy), mean_vector_squared_norm=float(mean_energy),
                  full=spectrum(covariance), orthogonal=spectrum(orthogonal), per_window=per_window)
    report['decision_groups'] = {}
    for key, parts in groups.items():
        n = sum(x[0] for x in parts)
        if not n:
            report['decision_groups'][key] = dict(count=0)
            continue
        mu = sum(x[1] for x in parts) / n
        cov = sum(x[2] for x in parts) / n - mu.outer(mu)
        ortho = projector @ cov @ projector
        along = direction @ cov @ direction
        report['decision_groups'][key] = dict(count=n, fraction=n/count,
            along_variance=float(along), orthogonal_variance=float(ortho.trace()),
            retained_variance_fraction=float(ortho.trace()/cov.trace()),
            mean_along=float(mu @ direction), full=spectrum(cov), orthogonal=spectrum(ortho))
    report['group_centering'] = 'Each decision group is centered independently; assignment uses the linear logit >= 0.'
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'per_window'}, indent=2))


if __name__ == '__main__':
    main()
