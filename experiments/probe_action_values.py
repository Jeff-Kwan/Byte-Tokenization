"""On-policy conditional Monte Carlo utilities on a fixed validation subset."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models, open_bytes, windows, autocast
from model.routed import _discounted_suffix


def summarize(x):
    x=x.double().flatten()
    if not x.numel():return None
    return dict(n=x.numel(),mean=float(x.mean()),std=float(x.std()),
                quantiles=dict(zip(['p01','p10','p25','p50','p75','p90','p99'],
                    x.quantile(torch.tensor([.01,.1,.25,.5,.75,.9,.99],dtype=x.dtype)).tolist())))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True);p.add_argument('--output',required=True)
    p.add_argument('--windows',type=int,default=4);p.add_argument('--groups',type=int,default=8)
    p.add_argument('--reuse-on-policy',action='store_true')
    args=p.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=args.reuse_on_policy)
    root=Path(args.run);c=argparse.Namespace(**json.loads((root/'config.json').read_text()))
    c.compile=False;c.fused_regions=False
    torch.set_num_threads(1);torch.manual_seed(c.seed)
    name,model=next(iter(models(c,torch.device('cuda')).items()));model.eval()
    # Fixed subset sampled independently of checkpoint or resulting utilities.
    data=open_bytes(c.data,'validation')
    starts=np.random.default_rng(9001).integers(0,len(data)-c.length+1,size=args.windows).tolist()
    report=dict(run=str(root),split='validation',starts=starts,length=c.length,group_size=c.group_size,
                groups=args.groups,discount=c.routing_decay,beta=1.,models={})
    arrays={}
    if args.reuse_on_policy:
        report=json.loads((out/'report.json').read_text())
        arrays=dict(np.load(out/'estimates.npz'))
    for label in ([] if args.reuse_on_policy else ['initial','trained']):
        if label=='trained':model.load_state_dict(torch.load(root/'weights.pt',weights_only=True,map_location='cuda')[name])
        rows=[];nll=[];emission=[]
        for wi,start in enumerate(starts):
            tokens=windows(data,[start],c.length,torch.device('cuda'))
            with autocast(torch.device('cuda')):
                fine=model.stages[0](model.embedding(tokens))[:,None]
                prob=model.gates[0](fine).squeeze().float().sigmoid().cpu()[:-1]
            costs=[];actions=[]
            for group in range(args.groups):
                torch.manual_seed(9010+wi*args.groups+group)
                with autocast(torch.device('cuda')):r=model(tokens,c.group_size)
                costs.append(r['byte_costs'][0].cpu());actions.append(r['actions'][0][0].cpu())
                nll.append(float(r['byte_loss']));emission.append(float(r['actions'][0].float().mean()))
                del r
            costs=torch.cat(costs).double();actions=torch.cat(actions)[:,:-1]
            # Shared anchor cancels; double precision for analysis targets.
            returns=-_discounted_suffix((costs-costs[:1])[:,1:],c.routing_decay)
            def estimate(a,r):
                n1=a.sum(0);n0=(~a).sum(0)
                u=(r*a).sum(0)/n1.clamp_min(1)-(r*~a).sum(0)/n0.clamp_min(1)
                return u,(n1>0)&(n0>0),torch.minimum(n1,n0)
            u,valid,minority=estimate(actions,returns)
            half=len(actions)//2
            u0,v0,_=estimate(actions[:half],returns[:half]);u1,v1,_=estimate(actions[half:],returns[half:])
            rows.append(dict(utility=u,valid=valid,minority=minority,probability=prob,
                             half0=u0,half1=u1,both=v0&v1))
            print(label,wi,'coverage',float(valid.float().mean()),flush=True)
        merged={k:torch.cat([r[k] for r in rows]) for k in rows[0]}
        u=merged['utility'];v=merged['valid'];both=merged['both'];pr=u.sigmoid()
        corr=float(torch.corrcoef(torch.stack([merged['half0'][both],merged['half1'][both]]))[0,1]) if both.sum()>1 else None
        report['models'][label]=dict(nll=float(np.mean(nll)),ppl=float(np.exp(np.mean(nll))),
            emission_rate=float(np.mean(emission)),comparison_coverage=float(v.double().mean()),
            minority_ge5_coverage=float((merged['minority']>=5).double().mean()),utility=summarize(u[v]),
            perfect_probability=summarize(pr[v]),current_probability_all=summarize(merged['probability']),
            current_probability_compared=summarize(merged['probability'][v]),
            positive_utility_fraction=float((u[v]>0).double().mean()),
            confident_perfect_fraction=float(((pr[v]<.01)|(pr[v]>.99)).double().mean()),
            split_half_coverage=float(both.double().mean()),split_half_correlation=corr,
            split_half_sign_agreement=float(((merged['half0'][both]>0)==(merged['half1'][both]>0)).double().mean()))
        for k,t in merged.items():arrays[label+'_'+k]=t.numpy()
    # Controlled paired flips cover saturated decisions without importance weights.
    for label in ['initial','trained']:
        torch.manual_seed(c.seed)
        name,model=next(iter(models(c,torch.device('cuda')).items()));model.eval()
        if label=='trained':model.load_state_dict(torch.load(root/'weights.pt',weights_only=True,map_location='cuda')[name])
        flips=[]
        for wi,start in enumerate(starts):
            tokens=windows(data,[start],c.length,torch.device('cuda'))
            torch.manual_seed(12000+wi)
            with autocast(torch.device('cuda')):
                sampled=model(tokens,c.group_size)
            base=sampled['actions'][0][:,:1].clone()
            del sampled
            positions=np.random.default_rng(13000+wi).choice(c.length-1,16,replace=False)
            for offset in range(0,len(positions),4):
                points=positions[offset:offset+4]
                masks=base.expand(1,c.group_size,c.length).clone()
                for j,t in enumerate(points):masks[0,j+1,t]=~masks[0,j+1,t]
                with autocast(torch.device('cuda')):r=model(tokens,c.group_size,actions=(masks,))
                costs=r['byte_costs'][0].double().cpu()
                for j,t in enumerate(points):
                    # Negative cost difference gives reward difference; orient emit-skip.
                    difference=(costs[j+1,t+1:]-costs[0,t+1:])
                    orientation=1. if bool(base[0,0,t]) else -1.
                    weights=c.routing_decay**torch.arange(len(difference),dtype=torch.float64)
                    utility=float(orientation*(difference*weights).sum())
                    flips.append(dict(window=wi,position=int(t),original_emit=bool(base[0,0,t]),
                                      utility=utility,probability=float(torch.tensor(utility).sigmoid())))
                del r
        report[label+'_paired_flips']=dict(count=len(flips),utility=summarize(torch.tensor([r['utility'] for r in flips])),
            perfect_probability=summarize(torch.tensor([r['probability'] for r in flips])),examples=flips)
    np.savez_compressed(out/'estimates.npz',**arrays)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for label in ['initial','trained']:
        v=arrays[label+'_valid'];u=arrays[label+'_utility'][v]
        if not len(u):continue
        axes[0].hist(np.clip(u,-10,10),bins=80,density=True,histtype='step',label=label)
        axes[1].hist(1/(1+np.exp(-np.clip(u,-700,700))),bins=50,density=True,histtype='step',label=label)
    axes[0].set(xlabel='Estimated utility (display clipped to ±10)',ylabel='Density')
    axes[1].set(xlabel='Hypothetical probability at beta=1',ylabel='Density')
    for ax in axes:ax.legend()
    fig.suptitle('On-policy Monte Carlo estimates; positions with both actions only')
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for label in ['initial','trained']:
        examples=report[label+'_paired_flips']['examples']
        u=np.array([r['utility'] for r in examples]);pr=np.array([r['probability'] for r in examples])
        axes[0].hist(u,bins=np.linspace(-35,35,36),histtype='step',label=label)
        axes[1].hist(pr,bins=np.linspace(0,1,21),histtype='step',label=label)
    axes[0].set(xlabel='Paired emit-minus-skip utility',ylabel='Count')
    axes[1].set(xlabel='Hypothetical probability at beta=1',ylabel='Count')
    for ax in axes:ax.legend()
    fig.suptitle('64 matched positions; other boundaries fixed; gamma=0.999')
    fig.tight_layout();fig.savefig(out/'paired-flips.png',dpi=160)
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
