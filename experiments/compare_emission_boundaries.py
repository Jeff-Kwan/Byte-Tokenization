"""Matched validation boundary distributions, for the active two-scale hierarchy."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,open_bytes,book_windows,windows,autocast
from experiments.analyze_emissions import render


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--runs',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--windows',type=int,default=16);p.add_argument('--seed',type=int,default=1234);a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    report={'seed':a.seed,'split':'validation','models':[]};starts=None
    for run in a.runs:
        r=Path(run);c=argparse.Namespace(**json.loads((r/'config.json').read_text()));c.compile=False
        torch.manual_seed(a.seed);model=next(iter(models(c,torch.device('cuda')).values())).eval();key='-'.join(map(str,c.layers_per_scale[0]));checkpoint=r/'weights.pt';model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)[key])
        data=open_bytes(c.data,'validation')
        if starts is None:
            full=[s for s,n in book_windows(c.data,'validation',len(data),c.length).items() if n==c.length];starts=np.random.default_rng(a.seed).choice(full,min(a.windows,len(full)),replace=False).tolist();report.update(starts=starts,length=c.length)
        accum=[dict(emits=0,positions=0,eligible=0,counts={},opportunities={},lengths=[],passage=None,mask=None) for _ in model.gates]
        with torch.no_grad():
            for start in starts:
                tokens=windows(data,[start],c.length,torch.device('cuda'))
                with autocast(torch.device('cuda')):result=model(tokens,c.group_size)
                raw=tokens[0].cpu().numpy();prev,nxt=raw[:-1],raw[1:]
                word=lambda x:((x>=48)&(x<=57))|((x>=65)&(x<=90))|((x>=97)&(x<=122))
                space=lambda x:np.isin(x,list(b' \t\n\r\v\f'))
                pw,fw=word(prev),word(nxt);ps,fs=space(prev),space(nxt)
                flags=dict(word_start=~pw&fw,word_end=pw&~fw,inside_word=pw&fw,after_space=ps,before_space=fs,after_punctuation=~pw&~ps)
                for level,z in enumerate(accum):
                    masks=result['actions'][level][0].cpu().numpy();eligible=result['eligible'][level][0].cpu().numpy();marked=masks[:,:-1]
                    z['emits']+=int(marked.sum());z['positions']+=marked.size;z['eligible']+=int(eligible[:,:-1].sum())
                    for k,f in flags.items():z['counts'][k]=z['counts'].get(k,0)+int((marked&f).sum());z['opportunities'][k]=z['opportunities'].get(k,0)+int(f.sum())*len(masks)
                    for mask in masks:z['lengths'].extend(np.diff(np.flatnonzero(mask)+1,prepend=0).tolist())
                    if z['passage'] is None:z['passage']=render(tokens[0].cpu(),masks[0],400);z['mask']=masks[0,:240].astype(int).tolist()
                del result
        rows=[]
        for level,z in enumerate(accum):
            lengths=np.array(z.pop('lengths'));counts=z.pop('counts');opp=z.pop('opportunities');hist=np.bincount(lengths).tolist() if lengths.size else []
            z.update(level=level+1,byte_rate=z['emits']/z['positions'],eligible_rate=z['emits']/max(z['eligible'],1),mean_bytes=float(lengths.mean()) if lengths.size else None,median_bytes=float(np.median(lengths)) if lengths.size else None,p90_bytes=float(np.quantile(lengths,.9)) if lengths.size else None,histogram=hist,categories={k:dict(share=counts[k]/max(z['emits'],1),lift=(counts[k]/max(z['emits'],1))/(opp[k]/z['positions'])) for k in counts});rows.append(z)
        report['models'].append(dict(run=run,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),gates=rows));(out/'report.json').write_text(json.dumps(report,indent=2));print(run,'done',flush=True);del model
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(len(report['models'])+1,1,figsize=(15,9),gridspec_kw={'height_ratios':[1]*len(report['models'])+[3]})
    for ax,m in zip(axes,report['models']):
        for gate in m['gates']:
            xs=np.flatnonzero(gate['mask']);ax.vlines(xs,gate['level']-.3,gate['level']+.3,label=f"level {gate['level']}")
        ax.set_xlim(0,240);ax.set_yticks(range(1,len(m['gates'])+1));ax.set_ylabel(Path(m['run']).name.split('-g5')[0],rotation=0,ha='right',fontsize=8)
    axes[-2].set_xlabel('Byte position in the same validation passage')
    for m in report['models']:
        for g in m['gates']:
            h=np.array(g['histogram']);axes[-1].plot(np.arange(1,len(h)),h[1:]/max(h.sum(),1),label=Path(m['run']).name.split('-g5')[0]+f" L{g['level']}")
    axes[-1].set(xscale='log',yscale='log',xlabel='Completed patch length (bytes)',ylabel='Fraction of patches');axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'boundaries.png',dpi=160)

if __name__=='__main__':main()
