"""Byte NLL by bytes after/before emission and fractional completed-patch age."""
import csv
import json
import numpy as np
from analysis.probe_data import probe_parser, probe_data


def summarize(costs, actions, bins=10, max_age=32, *, seed=1234, bootstrap=2000):
    """Byte-weighted bins; equal-patch paired change; window-cluster bootstrap.

    cost[j] predicts byte j from j-1. Forward: [left,right); backward:
    (left,right]; fractional: both endpoints plus separate interior bins.
    O(bytes + patches) vectorized work per window; no per-patch Python loop.
    """
    costs, actions = np.asarray(costs), np.asarray(actions)
    if costs.ndim != 2 or costs.shape != actions.shape or actions.dtype != np.bool_:
        raise ValueError('costs and boolean emissions must be aligned [windows, bytes] arrays')
    if bins < 1 or max_age < 0 or bootstrap < 1 or not np.isfinite(costs).all():
        raise ValueError('invalid bin settings or nonfinite costs')
    counts = np.zeros((2, max_age+1), dtype=np.int64)
    totals = np.zeros((2, max_age+1), dtype=np.float64)
    fc = np.zeros(bins+2, dtype=np.int64)
    fs = np.zeros(bins+2, dtype=np.float64)
    paired, length_arrays = [], []
    for cost, mask in zip(costs, actions):
        edges = np.flatnonzero(mask)
        left, right = edges[:-1], edges[1:]
        keep = left > 0  # Exclude artificial first-byte uniform prior.
        left, right = left[keep], right[keep]
        length = right-left
        length_arrays.append(length)
        if not len(length):
            paired.append((0., 0, 0., 0.))
            continue
        positions = np.arange(left[0], right[-1])
        patch = np.searchsorted(left, positions, side='right')-1
        age = positions-left[patch]
        keep = age <= max_age
        counts[0] += np.bincount(age[keep], minlength=max_age+1)
        totals[0] += np.bincount(age[keep], weights=cost[positions[keep]], minlength=max_age+1)
        before_positions = positions+1
        patch_before = np.searchsorted(right, before_positions, side='left')
        before = right[patch_before]-before_positions
        keep = before <= max_age
        counts[1] += np.bincount(before[keep], minlength=max_age+1)
        totals[1] += np.bincount(before[keep], weights=cost[before_positions[keep]], minlength=max_age+1)
        fc[0] += len(left); fs[0] += cost[left].sum(dtype=np.float64)
        fc[-1] += len(right); fs[-1] += cost[right].sum(dtype=np.float64)
        interior = age > 0
        idx = age[interior]*bins//length[patch[interior]]+1
        fc += np.bincount(idx, minlength=bins+2)
        fs += np.bincount(idx, weights=cost[positions[interior]], minlength=bins+2)
        valid = length >= 4
        lo, hi, third = left[valid], right[valid], (length[valid]-1)//3
        prefix = np.r_[0., cost.cumsum(dtype=np.float64)]
        early = (prefix[lo+1+third]-prefix[lo+1])/third
        late = (prefix[hi]-prefix[hi-third])/third
        paired.append(((late-early).sum(), len(lo), early.sum(), late.sum()))
    lengths = np.concatenate(length_arrays) if length_arrays else np.empty(0)
    paired = np.asarray(paired, dtype=np.float64).reshape(-1, 4)
    n = int(paired[:,1].sum())
    ci = None
    if n:
        rng = np.random.default_rng(seed)
        sample = paired[rng.integers(len(paired), size=(bootstrap, len(paired)))].sum(1)
        sample = sample[sample[:,1] > 0]
        ci = np.quantile(sample[:,0]/sample[:,1], [.025, .975]).tolist()
    def rows(c, s, x):
        return [dict(age=float(a), count=int(k), nll=float(t/k) if k else None)
                for a,k,t in zip(x,c,s)]
    return dict(patches=int(len(lengths)), mean_patch_length=float(lengths.mean()) if len(lengths) else None,
        after=rows(counts[0],totals[0],np.arange(max_age+1)),
        before=rows(counts[1],totals[1],-np.arange(max_age+1)),
        fractional=rows(fc,fs,np.r_[0,(np.arange(bins)+.5)/bins,1]),
        paired_late_minus_early=dict(nll=float(paired[:,0].sum()/n) if n else None,
            early_nll=float(paired[:,2].sum()/n) if n else None,
            late_nll=float(paired[:,3].sum()/n) if n else None, ci95=ci, patches=n,
            definition='Equal patch weight; length>=4; last interior third minus first interior third; window-bootstrap CI.'))


def write_results(report, output, plot_max_age, min_count):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (output/'patch-age.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'bins.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=('model','alignment','age','count','nll'));writer.writeheader()
        for label,z in report['models'].items():
            for kind in ('after','before','fractional'):
                for row in z[kind]:writer.writerow(dict(model=label,alignment=kind,**row))
    fig,axes=plt.subplots(1,3,figsize=(17,4.7))
    for label,z in report['models'].items():
        for ax,kind in zip(axes,('after','before','fractional')):
            rows=[r for r in z[kind] if r['count']>=min_count and r['nll'] is not None
                  and (kind=='fractional' or abs(r['age'])<=plot_max_age)]
            if rows:ax.plot([r['age'] for r in rows],[r['nll'] for r in rows],marker='o',ms=3,label=label)
    axes[0].set_xlabel('Bytes after emission (0 = emission byte)')
    axes[1].set_xlabel('Bytes before next emission (0 = emission byte)');axes[1].set_xlim(-plot_max_age,0)
    axes[2].set_xlabel('Fractional patch age (0 = emission, 1 = next emission)')
    for ax in axes:
        ax.set_ylabel('Mean byte NLL (nats)');ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend()
    fig.suptitle(f"{report['window_count']} shared validation windows · completed patches")
    fig.tight_layout();fig.savefig(output/'patch-age.png',dpi=180);fig.savefig(output/'patch-age.svg');plt.close(fig)
    lines=['# Within-patch age performance','',report['alignment'],'',
        'Integer bins use byte weighting. The paired change compares first/last interior thirds of the same patches, with equal patch weight; incomplete edge patches and artificial first-byte priors are omitted. Fractional endpoints are separate from interior bins. Sparse tails and different patch-length mixtures must be interpreted using bin counts. These are associations under each learned policy, not causal fusion interventions.','',
        '| Model | Complete patches | Paired patches | Early NLL | Late NLL | Change | 95% CI |','|---|---:|---:|---:|---:|---:|---|']
    def number(x):return 'n/a' if x is None else f'{x:.4f}'
    for label,z in report['models'].items():
        p=z['paired_late_minus_early'];lines.append(f"| {label} | {z['patches']} | {p['patches']} | {number(p['early_nll'])} | {number(p['late_nll'])} | {number(p['nll'])} | {p['ci95']} |")
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=probe_parser(__doc__)
    parser.add_argument('--bins',type=int,default=10)
    parser.add_argument('--max-age',type=int,default=32)
    parser.add_argument('--plot-max-age',type=int,default=16)
    parser.add_argument('--min-count',type=int,default=100)
    parser.add_argument('--bootstrap',type=int,default=2000)
    parser.add_argument('--bootstrap-seed',type=int,help='bootstrap resampling seed (default collection seed)')
    args=parser.parse_args()
    if args.bins<1 or args.max_age<0 or args.bootstrap<1 or args.plot_max_age<1 or args.min_count<1:
        parser.error('positive bin/bootstrap/plot settings and nonnegative max age required')
    meta,raw,data=probe_data(args)
    report=dict(window_count=meta['window_count'],window_length=meta['window_length'],provenance=meta,
        alignment='NLL at byte j predicts byte j from j-1; emission at j first affects prediction of j+1.',models={})
    for label,z in data.items():
        report['models'][label]=summarize(z['costs'],z['emissions'],args.bins,args.max_age,seed=meta['seed'] if args.bootstrap_seed is None else args.bootstrap_seed,bootstrap=args.bootstrap)
        report['models'][label].update(byte_nll=float(z['costs'][:,1:].mean()) if raw.shape[1]>1 else None,
                                      emission_rate=float(z['emissions'].sum()/z.get('eligible',np.ones(raw.shape,dtype=bool)).sum()) if z.get('eligible',np.ones(raw.shape,dtype=bool)).any() else None,
                                      byte_equivalent_emission_rate=float(z['emissions'].mean()))
    write_results(report,args.output,args.plot_max_age,args.min_count)
    print(args.output/'REPORT.md')


if __name__=='__main__':main()
