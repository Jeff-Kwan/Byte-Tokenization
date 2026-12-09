"""Emission behavior: boundary placement, gate confidence, patch lengths and examples."""
import itertools
import json
import numpy as np
from analysis.probe_data import probe_parser, probe_data


def word(x):
    """Explicit English-oriented ASCII alphanumeric word convention."""
    return ((x>=48)&(x<=57))|((x>=65)&(x<=90))|((x>=97)&(x<=122))


def ratio(n,d):return float(n/d) if d else None


def render(raw,mask):
    """A separator follows the emitted byte; preserve whitespace and open suffix."""
    raw=np.asarray(raw,dtype=np.uint8)
    return '|'.join(bytes(part).decode('utf8','replace') for part in
        np.split(raw,np.flatnonzero(mask)+1)).replace('\n','\\n').replace('\r','\\r')


def gate_confidence(probabilities, emissions, eligible=None):
    """Modal Bernoulli confidence, split by observed emission decision.

    Uses eligible placement positions (all but the last window byte). Missing
    probabilities in an older cache are unavailable, never inferred from masks.
    """
    if probabilities is None:
        return None
    p=np.asarray(probabilities,dtype=np.float64)
    if p.shape!=emissions.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('gate probabilities must be finite aligned arrays in [0,1]')
    available = np.ones(emissions.shape, dtype=bool) if eligible is None else np.asarray(eligible)
    if available.shape != emissions.shape or available.dtype != np.bool_:
        raise ValueError('eligibility must be boolean and aligned with emissions')
    p=p[:,:-1];mask=emissions[:,:-1];available=available[:,:-1]
    confidence=np.maximum(p,1-p)
    tiny=np.finfo(p.dtype).tiny
    entropy=-(p*np.log2(np.maximum(p,tiny))+(1-p)*np.log2(np.maximum(1-p,tiny)))
    groups={}
    for name,keep in (('all',available),('emit',mask & available),('skip',~mask & available)):
        values=confidence[keep]
        groups[name]=dict(positions=int(values.size),
            mean_probability=float(p[keep].mean()) if values.size else None,
            mean_confidence=float(values.mean()) if values.size else None,
            median_confidence=float(np.median(values)) if values.size else None,
            mean_entropy_bits=float(entropy[keep].mean()) if values.size else None,
            **{f'fraction_confidence_ge_{label}':float((values>=threshold).mean()) if values.size else None
               for label,threshold in (('90pct',.9),('99pct',.99),('99_9pct',.999))})
    return groups


def summarize(raw, data, *, offset_range=3, example_bytes=220, examples=3):
    raw=np.asarray(raw)
    if raw.ndim!=2 or not raw.size or offset_range<0 or example_bytes<1 or examples<0:
        raise ValueError('nonempty [windows, bytes] tokens and valid analysis limits required')
    for z in data.values():
        if z['emissions'].shape!=raw.shape or z['emissions'].dtype!=np.bool_ or z['costs'].shape!=raw.shape:
            raise ValueError('unaligned costs/emission arrays')
        eligible = z.get('eligible')
        if eligible is not None and (eligible.shape != raw.shape or eligible.dtype != np.bool_ or np.any(z['emissions'] & ~eligible)):
            raise ValueError('invalid eligibility for emissions')
    prev,nxt=raw[:,:-1],raw[:,1:]
    pw,nw=word(prev),word(nxt)
    space=np.isin(prev,list(b' \t\n\r\v\f'));next_space=np.isin(nxt,list(b' \t\n\r\v\f'))
    vowels=np.isin(prev,list(b'aeiouAEIOU'))
    prior=np.pad(word(raw[:,:-2]),((0,0),(1,0))) if raw.shape[1]>1 else pw
    flags=dict(after_whitespace=space,before_whitespace=next_space,
        before_word=~pw&nw,after_word=pw&~nw,inside_word=pw&nw,
        after_first_word_character=pw&nw&~prior,
        after_vowel=vowels,after_consonant=pw&~vowels&~((prev>=48)&(prev<=57)),
        after_ascii_punctuation=(prev>=33)&(prev<=126)&~pw)
    if prev.shape[1]:flags['after_first_word_character'][:,0]=False
    result=dict(windows=len(raw),bytes=int(raw.size),
        cut_convention='A cut follows the emitted byte: raw[j]|raw[j+1]. ASCII alphanumeric word runs; categories overlap.',
        denominator='Emission rates and conditional character rates use eligible native decisions projected to bytes, excluding the final byte; absent upper decisions are unavailable. Word split statistics use all complete ASCII words, excluding single-character words.',models={},pairs={})
    masks={name:z['emissions'][:,:-1] for name,z in data.items()}
    for name,z in data.items():
        mask=masks[name]
        eligible=z.get('eligible',np.ones(raw.shape,dtype=bool))[:,:-1]
        n=int(mask.sum());rate=ratio(n,int(eligible.sum()));cats={}
        opp=np.bincount(prev[eligible],minlength=256)
        for category,f in flags.items():
            at=int((mask&f).sum());op=int((f & eligible).sum());conditional=ratio(at,op)
            cats[category]=dict(emissions=at,share=ratio(at,n),opportunities=op,
                emission_probability=conditional,lift=conditional/rate if rate and conditional is not None else None)
        histogram=np.bincount(prev[mask],minlength=256)
        rates=np.divide(histogram,opp,out=np.zeros(256),where=opp>0)
        length_arrays=[];words=split=first_only=0;word_lengths={}
        for row,m in zip(raw,z['emissions']):
            length_arrays.append(np.diff(np.flatnonzero(m)))
            w=word(row);lo=np.flatnonzero(w&~np.r_[False,w[:-1]]);hi=np.flatnonzero(w&~np.r_[w[1:],False])+1
            keep=(lo>0)&(hi<len(row))&(hi-lo>=2);lo,hi=lo[keep],hi[keep]
            prefix=np.r_[0,np.cumsum(m,dtype=np.int64)]
            internal=prefix[hi-1]-prefix[lo]
            cut=internal>0;words+=len(lo);split+=int(cut.sum());first_only+=int((m[lo]&(internal==1)).sum())
            counts=np.bincount(hi-lo);divided=np.bincount(hi-lo,weights=cut,minlength=len(counts))
            for k in np.flatnonzero(counts):
                before=word_lengths.get(int(k),(0,0));word_lengths[int(k)]=(before[0]+int(counts[k]),before[1]+int(divided[k]))
        lengths=np.concatenate(length_arrays)
        result['models'][name]=dict(emissions=n,rate=rate,byte_equivalent_emission_rate=ratio(n,mask.size),eligible_positions=int(eligible.sum()),categories=cats,
            gate_confidence=gate_confidence(z.get('probabilities'),z['emissions'],z.get('eligible')),
            per_byte_emission_probability={str(i):dict(character=repr(chr(i)),occurrences=int(opp[i]),emissions=int(histogram[i]),probability=float(rates[i])) for i in np.flatnonzero(opp)},
            fraction_positions_with_near_fixed_character_rate=ratio(opp[(rates<.01)|(rates>.99)].sum(),opp.sum()),
            top_emission_bytes=[dict(byte=int(i),character=repr(chr(i)),share=float(histogram[i]/n)) for i in np.argsort(histogram)[::-1][:16] if histogram[i]] if n else [],
            mean_patch_length=float(lengths.mean()) if lengths.size else None,
            median_patch_length=float(np.median(lengths)) if lengths.size else None,
            p90_patch_length=float(np.quantile(lengths,.9)) if lengths.size else None,
            patch_length_histogram=np.bincount(lengths).tolist(),eligible_words=int(words),
            word_split_fraction=ratio(split,words),first_character_only_split_fraction=ratio(first_only,words),
            word_length_split_counts=word_lengths,
            emission_byte_nll=float(z['costs'][:,1:-1][mask[:,1:]].mean()) if mask[:,1:].any() else None,
            next_byte_after_emission_nll=float(z['costs'][:,1:][mask].mean()) if n else None)
    for left,right in itertools.combinations(data,2):
        x,y=masks[left],masks[right];both=int((x&y).sum());nx,ny=int(x.sum()),int(y.sum());shifts={}
        for k in range(-offset_range,offset_range+1):
            if k>0:xx,yy=x[:,:-k],y[:,k:]
            elif k<0:xx,yy=x[:,-k:],y[:,:k]
            else:xx,yy=x,y
            shifts[k]=dict(share_of_left_boundaries_matching_right_at_offset=ratio((xx&yy).sum(),xx.sum()))
        result['pairs'][left+' vs '+right]=dict(intersection=both,jaccard=ratio(both,nx+ny-both),
            f1=ratio(2*both,nx+ny),share_of_left=ratio(both,nx),share_of_right=ratio(both,ny),offset_matches=shifts)
    # Text-only selection; never choose excerpts to emphasize a model's boundaries.
    candidates=[]
    size=min(example_bytes,raw.shape[1])
    for wi,row in enumerate(raw):
        for start in range(0,len(row)-size+1,max(1,size)):
            chunk=row[start:start+size]
            if np.mean((chunk>=32)&(chunk<=126))>.95 and np.mean(word(chunk))>.6:
                candidates.append((wi,start))
                if len(candidates)>=examples:break
        if len(candidates)>=examples:break
    if not candidates and examples:candidates=[(0,0)]
    result['examples']=[dict(window=wi,window_offset=start,raw=bytes(raw[wi,start:start+size]).decode('utf8','replace'),
        models={name:render(raw[wi,start:start+size],z['emissions'][wi,start:start+size]) for name,z in data.items()}) for wi,start in candidates[:examples]]
    return result


def write_results(report,output):
    import csv
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (output/'emission-behavior.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (output/'categories.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=('model','category','emissions','share','opportunities','emission_probability','lift'));writer.writeheader()
        for label,z in report['models'].items():
            for category,row in z['categories'].items():writer.writerow(dict(model=label,category=category,**row))
    with (output/'gate-confidence.csv').open('w') as file:
        fields=('model','group','positions','mean_probability','mean_confidence','median_confidence',
                'mean_entropy_bits','fraction_confidence_ge_90pct','fraction_confidence_ge_99pct','fraction_confidence_ge_99_9pct')
        writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
        for label,z in report['models'].items():
            for group,row in (z['gate_confidence'] or {}).items():
                writer.writerow(dict(model=label,group=group,**row))
    chars=list(b' \n.,-abcdefghijklmnopqrstuvwxyz')
    labels=['space','\\n','.',',','-']+list('abcdefghijklmnopqrstuvwxyz')
    values=np.array([[100*z['per_byte_emission_probability'].get(str(c),{'probability':np.nan})['probability'] for c in chars] for z in report['models'].values()])
    fig,ax=plt.subplots(figsize=(15,max(2.5,len(values)*.65+1)))
    image=ax.imshow(values,aspect='auto',vmin=0,vmax=100,cmap='viridis')
    ax.set_yticks(range(len(values)),list(report['models']));ax.set_xticks(range(len(labels)),labels)
    ax.set_xlabel('Current byte: boundary follows this byte');ax.set_title('Observed conditional emission rate')
    fig.colorbar(image,ax=ax,label='Emission rate (%)');fig.tight_layout()
    fig.savefig(output/'boundary-characters.png',dpi=180);fig.savefig(output/'boundary-characters.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for label,z in report['models'].items():
        h=np.array(z['patch_length_histogram'],dtype=float)
        if h.sum():ax.plot(np.arange(len(h)),h/h.sum(),label=label)
    ax.set_xlim(1,32);ax.set_xlabel('Completed patch length (bytes)');ax.set_ylabel('Fraction of patches');ax.grid(alpha=.25)
    if ax.get_legend_handles_labels()[0]:ax.legend()
    fig.tight_layout();fig.savefig(output/'patch-lengths.png',dpi=180);plt.close(fig)
    def pct(x):return 'n/a' if x is None else f'{100*x:.2f}%'
    def number(x):return 'n/a' if x is None else f'{x:.2f}'
    lines=['# Emission behavior','',report['cut_convention'],'',report['denominator'],'',
        '| Model | Native emission | Byte-equivalent emission | Cuts after whitespace | Cuts inside words | Words split | Mean/median/P90 bytes |','|---|---:|---:|---:|---:|---:|---|']
    for name,z in report['models'].items():
        c=z['categories'];lines.append(f"| {name} | {pct(z['rate'])} | {pct(z['byte_equivalent_emission_rate'])} | {pct(c['after_whitespace']['share'])} | {pct(c['inside_word']['share'])} | {pct(z['word_split_fraction'])} | {number(z['mean_patch_length'])}/{number(z['median_patch_length'])}/{number(z['p90_patch_length'])} |")
    lines+=['','## Gate confidence','',
        'Confidence = max(p, 1-p); entropy is Bernoulli entropy in bits. Only eligible native decisions, projected to bytes, are included; unavailable upper decisions are excluded.',
        '', '| Model | Decisions | Positions | Mean p | Mean confidence | Entropy bits | Confidence >=99% |',
        '|---|---|---:|---:|---:|---:|---:|']
    for name,z in report['models'].items():
        if z['gate_confidence'] is None:
            lines.append(f'| {name} | unavailable (cache has no probabilities) | | | | | |')
        for group,row in (z['gate_confidence'] or {}).items():
            lines.append(f"| {name} | {group} | {row['positions']} | {pct(row['mean_probability'])} | {pct(row['mean_confidence'])} | {number(row['mean_entropy_bits'])} | {pct(row['fraction_confidence_ge_99pct'])} |")
    lines+=['','## Matched boundary overlap','','| Pair | F1 | Jaccard |','|---|---:|---:|']
    for pair,z in report['pairs'].items():lines.append(f"| {pair} | {number(z['f1'])} | {number(z['jaccard'])} |")
    for e in report['examples']:
        lines+=['','## Example', '',e['raw'],'']
        for name,text in e['models'].items():lines +=[name,'```text',text,'```','']
    lines+=['','Character rates describe thresholded decisions; confidence statistics use gate probabilities, not recovered logits. Older caches without probabilities require recollection for confidence. Empty denominators are null. ASCII word categories overlap; Unicode word parsing is not implied. Models choose their own boundaries, so comparisons do not isolate a causal architecture effect.']
    (output/'BOUNDARIES.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=probe_parser(__doc__)
    parser.add_argument('--offset-range',type=int,default=3)
    parser.add_argument('--example-bytes',type=int,default=220)
    parser.add_argument('--examples',type=int,default=3)
    args=parser.parse_args()
    if args.offset_range<0 or args.example_bytes<1 or args.examples<0:
        parser.error('nonnegative offsets/example count and positive excerpt size required')
    meta,raw,data=probe_data(args)
    report=summarize(raw,data,offset_range=args.offset_range,example_bytes=args.example_bytes,examples=args.examples)
    report['provenance']=meta
    for e in report['examples']:e['source_offset']=meta['starts'][e['window']]+e['window_offset']
    write_results(report,args.output)
    print(args.output/'BOUNDARIES.md')


if __name__=='__main__':main()
