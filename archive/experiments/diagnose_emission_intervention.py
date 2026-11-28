"""Frozen paired emit/skip interventions with common remaining boundaries."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.experiment import models, open_bytes, windows, autocast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--windows', type=int, default=32)
    parser.add_argument('--pairs', type=int, default=16)
    parser.add_argument('--horizon', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    run = Path(args.run)
    out = run / 'emission-interventions'
    out.mkdir(exist_ok=True)
    config = argparse.Namespace(**json.loads((run / 'config.json').read_text()))
    config.compile = False
    saves = [line for line in (run / 'console.log').read_text().splitlines() if line.startswith('Saved weights.pt at step ')]
    checkpoint_step = int(saves[-1].split()[-1]) if saves else None
    device = torch.device('cuda')
    model = models(config, device)['0-2']
    model.load_state_dict(torch.load(run / 'weights.pt', map_location=device, weights_only=True)['0-2'])
    model.eval()
    # Keep route layout identical for paired kernels; avoid differences caused
    # solely by packed physical offsets. Right padding does not affect causal outputs.
    model.pack_coarse = False
    assert len(model.gates) == 1 and config.layers_per_scale == [[0, 2]]
    data = open_bytes(config.data, 'validation')
    bounds = np.load(Path(config.data) / 'validation_offsets.npy')
    rng = np.random.default_rng(args.seed)
    eligible_books = np.flatnonzero(np.diff(bounds) >= config.length)
    books = rng.choice(eligible_books, size=args.windows, replace=False)
    torch.manual_seed(args.seed + 3)
    differences, nulls, firsts, seconds, positions, probs, prefix_errors = [], [], [], [], [], [], []
    starts = []
    begin = time.time()
    with torch.no_grad():
        for wi, book in enumerate(books):
            start = int(rng.integers(bounds[book], bounds[book+1]-config.length+1))
            starts.append(start)
            tokens = windows(data, [start], config.length, device)
            with autocast(device):
                hidden = model.stem(model.embedding(tokens))[:, None]
                probability = model.gates[0](hidden).squeeze(-1).float().sigmoid()
            sampled = torch.rand(1, args.pairs, config.length, device=device) < probability
            t = rng.integers(1024, config.length-args.horizon, size=args.pairs)
            replay = sampled.repeat_interleave(2, dim=1)
            for i, at in enumerate(t):
                replay[0, 2*i, at] = True
                replay[0, 2*i+1, at] = False
            assert ((replay[:, ::2] != replay[:, 1::2]).sum(-1) == 1).all()
            # An identical pair detects numerical effects unrelated to intervention.
            replay = torch.cat((replay, sampled[:, :1].expand(-1, 2, -1)), dim=1)
            with autocast(device):
                result = model(tokens, replay.size(1), actions=(replay,))
            assert torch.equal(result['actions'][0], replay)
            costs = result['byte_costs'][0].float().cpu().numpy()
            sample_cpu = sampled[0].cpu().numpy()
            delta, control, next1, next2, errs = [], [], [], [], []
            for i, at in enumerate(t):
                delta.append(costs[2*i+1, at+1:at+args.horizon+1]-costs[2*i, at+1:at+args.horizon+1])
                control.append(costs[-1, at+1:at+args.horizon+1]-costs[-2, at+1:at+args.horizon+1])
                # No loss up through byte t can depend on the decision after t.
                errs.append(float(np.max(np.abs(costs[2*i+1, :at+1]-costs[2*i, :at+1]))))
                later = np.flatnonzero(sample_cpu[i, at+1:]) + 1
                next1.append(int(later[0]) if len(later) else args.horizon+1)
                next2.append(int(later[1]) if len(later)>1 else args.horizon+1)
            differences.append(delta); nulls.append(control); firsts.append(next1); seconds.append(next2)
            positions.append(t); probs.append(probability[0, 0, torch.as_tensor(t, device=device)].cpu().numpy());prefix_errors.append(errs)
            del result, costs
            print(json.dumps(dict(windows=wi+1,pairs=(wi+1)*args.pairs,seconds=time.time()-begin,prefix_max=max(errs))),flush=True)
    delta=np.array(differences);null=np.array(nulls);first=np.array(firsts);second=np.array(seconds)
    np.savez_compressed(out/'paired-losses.npz',delta=delta,null=null,first=first,second=second,positions=positions,probabilities=probs,books=books,starts=starts,prefix_errors=prefix_errors)
    # Resample books, preserving all interventions within each book.
    boot=np.random.default_rng(args.seed+9).integers(0,args.windows,(2000,args.windows))
    def summarize(values):
        by_book=np.asarray(values).mean(axis=1)
        sampled=by_book[boot].mean(axis=1)
        return dict(mean=float(by_book.mean()),ci95=np.quantile(sampled,[.025,.975]).tolist())
    bands=[(1,1),(2,4),(5,8),(9,16),(17,32),(33,64),(65,128),(129,256),(257,512),(513,1024),(1025,2048),(2049,args.horizon)]
    band_stats=[dict(start=a,end=b,**summarize(delta[:,:,a-1:b].mean(-1))) for a,b in bands]
    distance=np.arange(1,args.horizon+1)[None,None,:]
    masks={'before_next_shared_prediction':distance<=first[:,:,None],
           'after_next_shared_prediction':distance>first[:,:,None],
           'after_second_shared_and_decoder':distance>second[:,:,None]+config.kernel_size-1}
    phases={name:dict(total=summarize((delta*mask).sum(-1)),mean_per_byte=summarize((delta*mask).sum(-1)/mask.sum(-1).clip(1))) for name,mask in masks.items()}
    cumulative={str(end):summarize(delta[:,:,:end].sum(-1)) for end in [1,4,8,16,32,64,128,256,512,1024,2048,args.horizon]}
    report=dict(checkpoint=f'weights.pt, last saved step {checkpoint_step}',books=args.windows,interventions=args.windows*args.pairs,horizon=args.horizon,precision='bfloat16 autocast; padded causal coarse execution',seed=args.seed,positive_means='emitting lowers loss; nats',prefix_max=float(np.max(prefix_errors)),null_max=float(abs(null).max()),null_mean=float(null.mean()),next_shared_emission_median=float(np.median(first)),second_shared_emission_median=float(np.median(second)),gate_probability_mean=float(np.mean(probs)),bands=band_stats,cumulative=cumulative,phases=phases)
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    x=np.sqrt([r['start']*r['end'] for r in band_stats]);y=np.array([r['mean'] for r in band_stats]);ci=np.array([r['ci95'] for r in band_stats])
    axes[0].errorbar(x,y,yerr=np.maximum(0,np.stack([y-ci[:,0],ci[:,1]-y])),fmt='o-',capsize=3)
    axes[0].set(xscale='log',xlabel='Bytes after intervention (log scale)',ylabel='Skip loss − emit loss (nats/byte)',title='Distance-binned paired effect')
    x=np.array(list(map(int,cumulative)));y=np.array([r['mean'] for r in cumulative.values()]);ci=np.array([r['ci95'] for r in cumulative.values()])
    axes[1].plot(x,y,'o-');axes[1].fill_between(x,ci[:,0],ci[:,1],alpha=.2)
    axes[1].set(xscale='log',xlabel='Follow-up horizon (bytes)',ylabel='Cumulative skip − emit loss (nats)',title='Cumulative benefit of one emission')
    for ax in axes:ax.axhline(0,color='gray',lw=.8);ax.grid(alpha=.2)
    fig.suptitle(f'PG19 step {checkpoint_step:,}: {args.windows*args.pairs} paired interventions, {args.windows} books; 95% book-bootstrap intervals')
    fig.savefig(out/'loss-by-distance.png',dpi=180)
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
