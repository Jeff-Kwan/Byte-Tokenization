"""Summarize queued three-scale diagnostics without GPU work or training."""
import argparse
import json
from pathlib import Path


def read_report(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='runs/multiscale-preparation')
    root = Path(parser.parse_args().root)
    lines = [
        '# Three-scale preparation checks', '',
        'B16 × 16384 / G5; widths 32/64/128, [1,1,2]+[1,1], FiLM, attention-only pooling.',
        'No full multiscale training. Timing covers 500 real steps after 320 warmups.',
        'Cold compilation/capture is separate. A fallback-only capacity pass does not',
        'establish capacity for a captured dense selected region.', '',
        '| Middle / top | Advisory capacity status | Stress reward replay | Capacity peak GiB | Mean / median / P95 ms | GPU util | Profile reserved GiB |',
        '|---|---|---|---:|---:|---:|---:|',
    ]
    results = []
    for middle in ('swa', 'global-rope'):
        for top in ('swa', 'global-rope'):
            name = f'{middle}-{top}'
            preflight = root / f'{name}-preflight/report.json'
            dense = root / f'{name}-dense-replay-preflight/report.json'
            if dense.exists():
                preflight = dense
            capacity = read_report(preflight)
            profile = read_report(root / f'{name}-profile/report.json')
            status = capacity.get('status', 'pending')
            if status == 'passed' and not capacity.get('stress_selected_replay_verified',capacity.get('dense_selected_replay_verified', False)):
                status = 'stress capture pending'
            peak = max((x['peak_reserved_GiB'] for x in capacity.get('phases', [])), default=None)
            dense_reward = 'yes' if capacity.get('stress_reward_replay_verified',capacity.get('dense_reward_replay_verified')) else 'fallback' if status == 'passed' else 'pending'
            timing, gpu, memory = 'pending', '—', '—'
            phases = profile.get('phases', [])
            if len(phases) > 1:
                x = phases[1]
                timing = f"{x['mean_wall_ms']:.2f} / {x['median_stream_ms']:.2f} / {x['p95_stream_ms']:.2f}"
                gpu = f"{x['gpu_utilization']:.1f}%" if x['gpu_utilization'] is not None else 'unmeasured'
                memory = f"{x['peak_reserved_GiB']:.2f}"
            if profile.get('status') in ('error', 'oom'):
                timing += f" ({profile['status']})"
            peak_text = f'{peak:.2f}' if peak is not None else '—'
            lines.append(f'| {middle} / {top} | {status} | {dense_reward} | {peak_text} | {timing} | {gpu} | {memory} |')
            results.append(dict(middle=middle, top=top, capacity_status=status,
                                preflight=capacity, profile=profile))
    lines += [
        '', 'Selected training graphs retain bounded residency. Reward graphs own copied costs and permit safe eviction.',
        'The dense reward fallback preserves the requested batch, group, precision and objective.',
        'Credit tests verify predictive REINFORCE; mean(p)^2 remains a direct conditional regularizer.',
        'See execution/README.md and docs/METHOD.md for current controls and assumptions.',
    ]
    (root / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')
    (root / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
