"""Matched-window checkpoint timeline using the fine encoder and emission gate only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.analyze_emissions import render
from experiments.experiment import autocast, models, open_bytes, windows


def lexical_flags(raw):
    def word(x):
        return ((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
    a, b = raw[:-1], raw[1:]
    wa, wb = word(a), word(b)
    sa, sb = [np.isin(x, list(b' \t\n\r\v\f')) for x in (a, b)]
    return dict(word_end=wa & ~wb, word_start=~wa & wb, inside_word=wa & wb,
                after_space=sa, before_space=sb, before_newline=b == 10,
                after_punctuation=~wa & ~sa)


def mask_summary(masks, flags):
    marked = masks[..., :-1]
    total = int(marked.sum())
    return dict(emissions=total, positions=marked.size,
                categories={k: int((marked & v).sum()) for k, v in flags.items()})


def confidence(logits):
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(-np.abs(z))
    entropy = np.log1p(e) + np.abs(z) * e / (1 + e)
    p = torch.from_numpy(np.asarray(logits)).sigmoid().numpy()
    return dict(entropy_nats=float(entropy.mean()), confident_fraction=float(((p < .01) | (p > .99)).mean()),
                uncertain_fraction=float(((p >= .01) & (p <= .99)).mean()),
                mean_abs_logit=float(np.abs(z).mean()), logit_quantiles=np.quantile(z, [.01, .1, .5, .9, .99]).tolist(),
                emission_probability=float(p.mean()),
                expected_pairwise_disagreements=float((2 * p.astype(float) * (1-p.astype(float))).sum(-1).mean()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--output')
    ap.add_argument('--windows', type=int, default=32)
    ap.add_argument('--seed', type=int, default=1234)
    args = ap.parse_args()
    root = Path(args.run)
    assert (root/'evaluation.json').exists(), 'Wait for final validation before analysis'
    out = Path(args.output) if args.output else root/'checkpoint-analysis/timeline'
    out.mkdir(parents=True, exist_ok=False)
    config = argparse.Namespace(**json.loads((root/'config.json').read_text()))
    config.compile = False
    data = open_bytes(config.data, config.eval_split)
    bounds = np.load(Path(config.data)/f'{config.eval_split}_offsets.npy')
    eligible = [i for i in range(len(bounds)-1) if bounds[i+1]-bounds[i] >= config.length]
    if len(eligible) < args.windows:
        raise ValueError('Insufficient distinct books with full windows')
    rng = np.random.default_rng(args.seed)
    books = rng.choice(eligible, args.windows, replace=False)
    starts = [int(bounds[i]) + int(rng.integers(0, (bounds[i+1]-bounds[i])//config.length))*config.length for i in books]
    raw = [np.array(data[s:s+config.length]) for s in starts]
    flags = [lexical_flags(x) for x in raw]
    checkpoints = [(0, None)] + sorted((int(p.stem.split('-')[-1]), p) for p in root.glob('weights-step-*.pt')) + [(config.steps, root/'weights.pt')]
    manifest = dict(run=str(root), config_sha256=sha(root/'config.json'), source_sha256={str(p):sha(p) for p in [Path(__file__), Path('model/emission.py'), Path('model/attention_hierarchy.py')]},
                    split=config.eval_split, books=books.tolist(), starts=starts, length=config.length, group=config.group_size,
                    seeds=[args.seed+i for i in range(3)], precision='bf16 autocast', checkpoints=[dict(step=s,path=str(p) if p else None,sha256=sha(p) if p else None) for s,p in checkpoints])
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    torch.manual_seed(config.seed)
    model = models(config, torch.device('cuda'))['2-2'].eval()
    torch.set_num_threads(1)  # Seeded initialization has already completed.
    previous = None
    reports = []
    for step, path in checkpoints:
        if path:
            model.load_state_dict(torch.load(path, map_location='cuda', weights_only=True)['2-2'])
        logits, fine_norms, gate_hidden_norms = [], [], []
        with torch.no_grad():
            for start in starts:
                tokens = windows(data, [start], config.length, torch.device('cuda'))
                with autocast(torch.device('cuda')):
                    fine = model.stages[0](model.embedding(tokens))[:, None]
                    hidden = model.gates[0][:-1](fine)
                    z = model.gates[0][-1](hidden).squeeze()
                logits.append(z.float().cpu().numpy())
                fine_norms.append(float(fine.float().norm(dim=-1).mean()))
                gate_hidden_norms.append(float(hidden.float().norm(dim=-1).mean()))
        z = np.stack(logits)
        p = torch.from_numpy(z).sigmoid().numpy()
        threshold = p >= .5
        report = dict(step=step, **confidence(z), fine_norm=float(np.mean(fine_norms)), gate_hidden_norm=float(np.mean(gate_hidden_norms)),
                      gate_output_weight_norm=float(model.gates[0][-1].weight.norm()), gate_output_bias=float(model.gates[0][-1].bias),
                      gate_norm_scale=float(model.gates[0][0].weight.norm()), threshold_emission=float(threshold.mean()))
        if previous is not None:
            report.update(boundary_change_fraction=float((threshold != (previous >= .5)).mean()), probability_change=float(np.abs(p-previous).mean()))
        records = {mode:[] for mode in ['sampled','threshold','random','shuffled']}
        unique, lengths, disagree, samples, passages = [], [], [], [], []
        for seed in manifest['seeds']:
            gen = np.random.default_rng(seed)
            masks_at_seed = []
            for i in range(args.windows):
                u = gen.random((config.group_size, config.length), dtype=np.float32)
                masks = u < p[i]
                masks_at_seed.append(masks)
                random = u < p[i].mean()
                order = gen.permutation(config.length-1)
                shuffled = np.concatenate((masks[:, :-1][:, order], masks[:, -1:]), axis=-1)
                for mode, m in [('sampled',masks), ('threshold',threshold[i:i+1]), ('random',random), ('shuffled',shuffled)]:
                    records[mode].append(mask_summary(m, flags[i]))
                unique.append(len(np.unique(np.packbits(masks, axis=-1), axis=0)))
                disagree.append(float((masks != threshold[i]).mean()))
                lengths.extend(np.diff(np.flatnonzero(m)+1, prepend=0) for m in masks)
                if seed == manifest['seeds'][0] and i < 4:
                    passages.append(dict(start=starts[i], context_bytes=8192, sampled=render(raw[i][8192:],masks[0,8192:],256),threshold=render(raw[i][8192:],threshold[i,8192:],256)))
            samples.append(np.stack(masks_at_seed))
        report['unique_routes_mean'] = float(np.mean(unique))
        report['unique_routes_by_seed_window'] = np.array(unique).reshape(3,-1).tolist()
        report['sample_threshold_disagreement'] = float(np.mean(disagree))
        patch = np.concatenate(lengths)
        report['patch_bytes'] = dict(mean=float(patch.mean()) if patch.size else None, p90=float(np.quantile(patch,.9)) if patch.size else None)
        report['placement'] = {}
        for mode, rec in records.items():
            emissions = sum(r['emissions'] for r in rec)
            report['placement'][mode] = dict(emissions=emissions, categories={})
            for key in flags[0]:
                chance = float(np.mean([f[key].mean() for f in flags]))
                observed = sum(r['categories'][key] for r in rec)/emissions if emissions else None
                report['placement'][mode]['categories'][key] = dict(chance=chance,observed=observed,lift=observed/chance if observed is not None and chance else None)
        report['passages'] = passages
        np.savez_compressed(out/f'step-{step}-raw.npz', logits=z, masks=np.stack(samples), threshold=threshold)
        reports.append(report)
        (out/'timeline.json').write_text(json.dumps(reports,indent=2,allow_nan=False)+'\n')
        previous = p
        print(json.dumps({k:v for k,v in report.items() if k not in ['placement','passages','unique_routes_by_seed_window']}),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3,1,figsize=(10,10),sharex=True,layout='constrained')
    x = [r['step'] for r in reports]
    for key,label in [('confident_fraction','p < .01 or p > .99'),('threshold_emission','Emission rate (threshold)')]:
        axes[0].plot(x,[r[key] for r in reports],marker='.',label=label)
    axes[0].set_ylabel('Fraction');axes[0].legend()
    axes[1].plot(x,[r['unique_routes_mean'] for r in reports],marker='.',color='#cc6b18',label='Unique G8 routes/window')
    other = axes[1].twinx();other.plot(x,[r['expected_pairwise_disagreements'] for r in reports],color='#2463aa',linestyle='--')
    axes[1].set_ylabel('Unique routes');other.set_ylabel('Expected disagreeing bytes / pair');axes[1].legend()
    for key in ['word_end','word_start','inside_word','after_space']:
        axes[2].plot(x,[r['placement']['sampled']['categories'][key]['lift'] for r in reports],marker='.',label=key)
    axes[2].axhline(1,color='grey',linestyle=':');axes[2].set_ylabel('Lexical alignment lift');axes[2].set_xlabel('Training step');axes[2].legend(ncol=2)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('PG19 [2,2] — matched-window emission timeline\n32 validation books · G8 · three paired sampling seeds')
    fig.savefig(out/'timeline.png',dpi=160)


if __name__ == '__main__':
    main()
