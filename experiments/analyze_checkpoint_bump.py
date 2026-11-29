"""Localize the transient emission uncertainty near step20k from saved logits."""
import argparse,json,hashlib,collections
from pathlib import Path
import numpy as np
import torch
from experiments.analyze_checkpoint_timeline import lexical_flags
from experiments.experiment import open_bytes
from experiments.checkpoint_study import write


def unique(m):return len({row.tobytes() for row in np.packbits(m,axis=-1)})


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True);a=ap.parse_args()
    root=Path(a.run);timeline=root/'checkpoint-analysis/timeline';out=root/'checkpoint-analysis/bump'
    manifest=json.loads((timeline/'manifest.json').read_text());config=argparse.Namespace(**json.loads((root/'config.json').read_text()));data=open_bytes(config.data,config.eval_split)
    z={};p={}
    for step in [0,500,5000,10000,15000,20000,25000,30000,config.steps]:
        with np.load(timeline/f'step-{step}-raw.npz') as f:z[step]=f['logits'].copy()
        p[step]=torch.from_numpy(z[step]).sigmoid().numpy()
    variance={s:2*v.astype(float)*(1-v.astype(float)) for s,v in p.items()}
    excess=np.maximum(0,variance[20000]-np.maximum(variance[15000],variance[25000]))
    transient=((p[20000]>=.01)&(p[20000]<=.99))&((p[15000]<.01)|(p[15000]>.99))&((p[25000]<.01)|(p[25000]>.99))
    flips=(p[15000]>=.5)!=(p[20000]>=.5);back=(p[20000]>=.5)!=(p[25000]>=.5)
    tags={};examples=[];books=[];allflags=[];pairs=collections.Counter();unicode_mass=collections.Counter()
    subsets={k:np.zeros_like(transient) for k in ['between_spaces','leading_E2_before_80','other']}
    for i,start in enumerate(manifest['starts']):
        raw=np.array(data[start:start+config.length]);flags=lexical_flags(raw)
        flags.update(current_upper=(raw[:-1]>=65)&(raw[:-1]<=90),next_upper=(raw[1:]>=65)&(raw[1:]<=90),current_digit=(raw[:-1]>=48)&(raw[:-1]<=57),non_ascii=(raw[:-1]>=128)|(raw[1:]>=128))
        flags.update(inside_utf8_character=(raw[1:] & 192)==128,
                     after_utf8_character=(raw[:-1]>=128)&((raw[1:] & 192)!=128),
                     between_ascii_spaces=(raw[:-1]==32)&(raw[1:]==32),
                     newline_before_indent=(raw[:-1]==10)&(raw[1:]==32))
        allflags.append(flags)
        selected=transient[i,:-1];mass=excess[i,:-1]
        subsets['between_spaces'][i,:-1]=selected&flags['between_ascii_spaces']
        subsets['leading_E2_before_80'][i,:-1]=selected&(raw[:-1]==226)&(raw[1:]==128)
        subsets['other'][i,:-1]=selected&~(subsets['between_spaces'][i,:-1]|subsets['leading_E2_before_80'][i,:-1])
        for key,flag in flags.items():
            r=tags.setdefault(key,dict(positions=0,transient=0,excess_mass=0.))
            r['positions']+=int(flag.sum());r['transient']+=int((flag&selected).sum());r['excess_mass']+=float(mass[flag].sum())
        for t in np.flatnonzero(selected):pairs[f'{int(raw[t]):02x}|{int(raw[t+1]):02x}']+=1
        for t in np.flatnonzero(excess[i]>.001):
            char_start=int(t)
            while char_start>0 and (int(raw[char_start]) & 192)==128:char_start-=1
            char_end=char_start+1
            while char_end<len(raw) and (int(raw[char_end]) & 192)==128:char_end+=1
            character=bytes(raw[char_start:char_end]).decode('utf8','replace')
            unicode_mass[character]+=float(excess[i,t])
            left=t
            while left>0 and chr(int(raw[left-1])).isascii() and chr(int(raw[left-1])).isalnum():left-=1
            right=t+1
            while right<len(raw) and chr(int(raw[right])).isascii() and chr(int(raw[right])).isalnum():right+=1
            examples.append(dict(book=i,offset=int(t),absolute_offset=int(start+t),word=bytes(raw[left:right]).decode('utf8','replace'),
                previous_byte=int(raw[t]),following_byte=int(raw[t+1]) if t+1<len(raw) else None,
                context=bytes(raw[max(0,t-30):t+31]).decode('utf8','replace'),
                probability={str(s):float(p[s][i,t]) for s in p},logit={str(s):float(z[s][i,t]) for s in z},
                excess=float(excess[i,t]),threshold_flip=bool(flips[i,t]),returns_by25k=bool(flips[i,t] and back[i,t]),
                character=character,byte_within_character=int(t-char_start+1),character_bytes=int(char_end-char_start),
                categories=[k for k,v in flags.items() if t<len(v) and v[t]]))
        books.append(dict(book=i,transient_positions=int(transient[i].sum()),flips15to20=int(flips[i].sum()),flips20to25=int(back[i].sum()),
                          uncertainty20=float(variance[20000][i].sum()),excess_mass=float(excess[i].sum())))
    total_mass=float(excess.sum());counts=int(transient.sum());classified=int(transient[:,:-1].sum());n=transient.shape[0]*(config.length-1)
    for r in tags.values():
        r['chance_fraction']=r['positions']/n;r['transient_fraction']=r['transient']/classified if classified else None
        r['lift']=r['transient_fraction']/r['chance_fraction'] if classified and r['chance_fraction'] else None
        r['excess_mass_fraction']=r['excess_mass']/total_mass
    ordering=np.argsort(excess.ravel())[::-1];cumulative=np.cumsum(excess.ravel()[ordering]);concentration={}
    for fraction in [.5,.9,.99]:concentration[str(fraction)]=int(np.searchsorted(cumulative,total_mass*fraction)+1)
    examples.sort(key=lambda x:x['excess'],reverse=True)
    # Counterfactual route sampling: replace top uncertain decisions by mean neighbor-checkpoint probability.
    controls=[]
    for count in [0,10,50,100,500,1000,config.length*32]:
        changed=p[20000].copy();ix=ordering[:count]
        changed.ravel()[ix]=((p[15000].astype(float)+p[25000].astype(float))/2).ravel()[ix]
        byseed=[]
        for seed in manifest['seeds']:
            gen=np.random.default_rng(seed);bybook=[]
            for i in range(32):
                u=gen.random((8,config.length),dtype=np.float32);gen.permutation(config.length-1)
                bybook.append(unique(u<changed[i]))
            byseed.append(bybook)
        controls.append(dict(replaced_positions=min(count,p[20000].size),unique_by_seed_book=byseed,mean_unique=float(np.mean(byseed))))
    transitions=dict(transient_positions=counts,classified_transient_positions=classified,last_byte_transient_positions=int(transient[:,-1].sum()),threshold_flips_15_20=int(flips.sum()),threshold_flips_20_25=int(back.sum()),
                     flipped_and_returned=int((flips&back).sum()),confident15_and25_same_side=int((transient&((p[15000]>=.5)==(p[25000]>=.5))).sum()))
    write(out/'bump.json',dict(transitions=transitions,categories=tags,excess_mass_concentration=concentration,books=books,route_replacement_controls=controls,examples=examples[:300],
          transient_byte_pairs=pairs.most_common(),character_excess_mass=unicode_mass.most_common(),
          caveat='Overlapping lexical categories; probability replacement is a sampling counterfactual, not a model or PPL intervention. Corpus/seed are fixed.'))
    write(out/'provenance.json',dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),timeline_manifest=manifest))
    np.savez_compressed(out/'positions.npz',transient=transient,flips15_20=flips,flips20_25=back,excess_variance=excess)
    subset_timeline={}
    for name,selection in subsets.items():
        subset_timeline[name]=dict(count=int(selection.sum()),steps={})
        for step in p:
            values=p[step][selection];absolute=np.abs(z[step][selection].astype(float));e=np.exp(-absolute)
            subset_timeline[name]['steps'][str(step)]=dict(mean_probability=float(values.mean()),
                confident_fraction=float(((values<.01)|(values>.99)).mean()),mean_entropy=float((np.log1p(e)+absolute*e/(1+e)).mean()))
    write(out/'subset-timeline.json',subset_timeline)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,layout='constrained')
    for name,record in subset_timeline.items():
        steps=list(p);data=record['steps'];label=f"{name} (n={record['count']})"
        axes[0].plot(steps,[data[str(s)]['mean_probability'] for s in steps],marker='.',label=label)
        axes[1].plot(steps,[data[str(s)]['mean_entropy'] for s in steps],marker='.',label=label)
    axes[0].set_ylabel('Mean emission probability');axes[0].legend();axes[1].set_ylabel('Mean Bernoulli entropy (nats)');axes[1].set_xlabel('Training step')
    for ax in axes:ax.grid(alpha=.2);ax.axvspan(15000,25000,color='grey',alpha=.1)
    fig.suptitle('Decisions transiently uncertain at20k, confident at15k and25k\nSubset selected retrospectively; descriptive, not independent validation')
    fig.savefig(out/'decision-subsets.png',dpi=160)
    print(json.dumps(dict(transitions=transitions,concentration=concentration,controls=[(r['replaced_positions'],r['mean_unique']) for r in controls])),flush=True)


if __name__=='__main__':main()
