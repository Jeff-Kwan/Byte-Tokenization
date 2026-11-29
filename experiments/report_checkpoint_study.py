"""Aggregate the frozen-checkpoint study without running models."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.checkpoint_study import write


def avg(values):
    values=[x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def paired_ci(books,seed=4455):
    books=np.asarray(books,dtype=float)
    rng=np.random.default_rng(seed)
    sample=books[rng.integers(0,len(books),(5000,len(books)))].mean(1)
    return dict(mean=float(books.mean()),ci95=np.quantile(sample,[.025,.975]).tolist(),books=len(books))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);a=parser.parse_args()
    root=Path(a.run)/'checkpoint-analysis';sampling=json.loads((root/'sampling.json').read_text());out=root/'report';out.mkdir(exist_ok=True)
    gradients=[]
    for p in (root/'gradients').glob('step-*.json'):
        if 'partial' in p.name:continue
        r=json.loads(p.read_text());bs=r['batches'];g={}
        for name in bs[0]['groups']:
            g[name]=dict(fast_relative_l2=avg([x['relative_l2'] for b in bs for x in b['groups'][name]['fast_vs_original']]),
                        fast_cosine=avg([x['cosine'] for b in bs for x in b['groups'][name]['fast_vs_original']]),
                        ntp_relative_l2=avg([x['relative_l2'] for b in bs for x in b['groups'][name]['ntp_slot_vs_full']]),
                        average8_control=avg([b['groups'][name]['mean_slots_vs_full']['relative_l2'] for b in bs]),
                        repeat_control=avg([b['groups'][name]['repeat_slot_control']['relative_l2'] for b in bs]),
                        full_sum_control=avg([b['groups'][name]['full_sum_control']['relative_l2'] for b in bs]),
                        predictive_rl_norm=avg([b['groups'][name]['predictive_vs_modulated']['norm'] for b in bs]),
                        modulated_rl_norm=avg([b['groups'][name]['predictive_vs_modulated']['reference_norm'] for b in bs]),
                        modulation_change_norm=avg([b['groups'][name]['modulation_change']['norm'] for b in bs]),
                        modulation_cosine_to_predictive=avg([b['groups'][name]['modulation_change']['cosine'] for b in bs]),
                        decomposition_max_abs_residual=max(b['groups'][name]['reconstruction_error'] for b in bs))
        gradients.append(dict(step=r['step'],groups=g,split_execution_control=bs[0]['actual_split_replay_vs_explicit_slot0'],cost_control=bs[0]['split_cost_max_abs_difference']))
    gradients.sort(key=lambda r:r['step']);assert len(gradients)==23
    fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True,layout='constrained');x=[r['step'] for r in gradients]
    for name in ['all','fine','coarse','pooling']:
        axes[0].plot(x,[100*r['groups'][name]['fast_relative_l2'] for r in gradients],marker='.',label=name)
    axes[0].set_ylabel('Fast vs original gradient\nrelative L2 (%)');axes[0].legend(ncol=4)
    for name in ['fine','gates']:
        axes[1].plot(x,[r['groups'][name]['predictive_rl_norm'] for r in gradients],label=name+' predictive')
        axes[1].plot(x,[r['groups'][name]['modulation_change_norm'] for r in gradients],ls='--',label=name+' efficiency change')
    axes[1].set_yscale('symlog',linthresh=1e-9);axes[1].set_ylabel('RL gradient norm');axes[1].legend(ncol=2)
    axes[2].plot(x,[100*r['groups']['all']['average8_control'] for r in gradients],label='Mean of8 route gradients vs full byte backward')
    axes[2].plot(x,[100*r['split_execution_control']['relative_l2'] for r in gradients],label='Actual split/replay vs explicit slot0 objective')
    axes[2].set_ylabel('Numerical controls (%)');axes[2].set_xlabel('Training step');axes[2].legend()
    for ax in axes:ax.grid(alpha=.2);ax.axvspan(15000,25000,alpha=.1,color='grey')
    fig.suptitle('Frozen-weight gradient comparison — three matched B8/L32768/G8 training batches')
    fig.savefig(out/'gradients.png',dpi=160);plt.close(fig)
    anchors=sampling['compatibility'];matrices={};native={}
    for experiment in ['policy_transfer','weight_swap']:
        cells={}
        for donor in anchors:
            for receiver in anchors:
                r=json.loads((root/'compatibility'/f'{experiment}-{donor}-{receiver}.json').read_text());cells[donor,receiver]=r
        matrices[experiment]={}
        for mode in ['threshold','sampled','shuffled_threshold','shuffled_sampled','ablate_threshold']:
            matrix=np.array([[cells[d,r]['modes'][mode]['nll'] for r in anchors] for d in anchors])
            base='threshold' if 'threshold' in mode else 'sampled'
            delta=matrix-np.array([cells[r,r]['modes'][base]['nll'] for r in anchors])[None]
            matrices[experiment][mode]=dict(nll=matrix.tolist(),excess_nll_vs_receiver_native=delta.tolist())
        native[experiment]={}
        receiver=anchors[-1]
        for donor in anchors:
            c=cells[donor,receiver]['modes'];base=cells[receiver,receiver]['modes']
            v=np.array(c['sampled']['nll_by_seed_book']).mean(0)-np.array(base['sampled']['nll_by_seed_book']).mean(0)
            native[experiment][str(donor)]=dict(sampled_excess_nll=paired_ci(v),sampled_ppl=c['sampled']['ppl'],
                native_ppl=base['sampled']['ppl'],ablation_excess_nll=c['ablate_threshold']['nll']-c['threshold']['nll'],
                shuffled_excess_nll=c['shuffled_sampled']['nll']-c['sampled']['nll'])
    for mode in ['threshold','sampled']:
        fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for ax,experiment in zip(axes,['policy_transfer','weight_swap']):
            delta=np.array(matrices[experiment][mode]['excess_nll_vs_receiver_native']);bound=max(float(np.abs(delta).max()),1e-6)
            im=ax.imshow(delta,cmap='RdBu_r',vmin=-bound,vmax=bound)
            ax.set_xticks(range(len(anchors)),[str(x) for x in anchors],rotation=45);ax.set_yticks(range(len(anchors)),[str(x) for x in anchors]);ax.set_xlabel('Receiving predictor step');ax.set_ylabel('Boundary / upstream donor step');ax.set_title(experiment.replace('_',' '))
            for i in range(len(anchors)):
                for j in range(len(anchors)):ax.text(j,i,f'{delta[i,j]:.4f}',ha='center',va='center',fontsize=8,color='white' if abs(delta[i,j])>.55*bound else 'black')
            fig.colorbar(im,ax=ax,label='Excess NLL vs receiver native')
        fig.suptitle(f'Checkpoint compatibility: {mode}; each panel has its own color scale')
        fig.savefig(out/f'compatibility-{mode}.png',dpi=160);plt.close(fig)
    cross=[]
    for earlier,later in sampling['cross_gate_pairs']:
        r=json.loads((root/'cross-gate'/f'{earlier}-{later}.json').read_text());summary={}
        for key in r['book_metrics'][0]:
            rows=[b[key] for b in r['book_metrics']];n=sum(b['bump_subset']['count'] for b in rows)
            summary[key]=dict(mean_abs_logit=avg([b['mean_abs_logit'] for b in rows]),
                disagreement_with_new=avg([b['disagreement_with_new'] for b in rows]),
                bump_probability=sum(b['bump_subset']['mean_probability']*b['bump_subset']['count'] for b in rows if b['bump_subset']['count'])/n,
                bump_confident_fraction=sum(b['bump_subset']['confident_fraction']*b['bump_subset']['count'] for b in rows if b['bump_subset']['count'])/n)
        cross.append(dict(earlier=earlier,later=later,conditions=summary))
    intervention=[];horizons=['1-128','129-512','513-2048','2049-8192']
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True,layout='constrained')
    for step in sampling['interventions']:
        r=json.loads((root/'interventions'/f'step-{step}.json').read_text());modes={}
        curves=np.load(root/'interventions'/f'step-{step}-curves.npz')['emit_advantage'].reshape(128,4,8192)
        for mode in ['threshold','sampled']:
            selected=[(p,c) for p in r['positions'] for c in p['conditions'] if c['mode']==mode]
            row=dict(horizons={},strata={},pre_max=max(c['pre_max_difference'] for p,c in selected),
                    identical_max=max(c['identical_max_difference'] for p,c in selected),ablation_max=max(c['ablation_max_difference'] for p,c in selected),
                    beyond_receptive_bound_max= max([c['beyond_receptive_bound_max_abs'] for p,c in selected if c.get('beyond_receptive_bound_max_abs') is not None] or [0]))
            for horizon in horizons:
                bybook=[np.mean([c['horizons'][horizon]['emit_advantage_mean_nll'] for p,c in selected if p['book_index']==i]) for i in range(16)]
                row['horizons'][horizon]=paired_ci(bybook)
            for stratum in set(p['stratum'] for p in r['positions']):
                row['strata'][stratum]={h:avg([c['horizons'][h]['emit_advantage_mean_nll'] for p,c in selected if p['stratum']==stratum]) for h in horizons}
            row['shift_mean_nll']={h:avg([c['horizons'][h]['shift_mean_nll'] for p,c in selected]) for h in horizons}
            modecurves=curves[:,0] if mode=='threshold' else curves[:,1:].mean(1)
            discounted=(modecurves*np.power(.999,np.arange(8192))[None]).sum(1)
            row['discounted_emit_advantage']=paired_ci(discounted.reshape(16,8).mean(1))
            row['discounted_by_stratum']={s:float(discounted[[i for i,p in enumerate(r['positions']) if p['stratum']==s]].mean()) for s in row['strata']}
            row['discounted_stratum_books']={s:[float(discounted[[i for i,p in enumerate(r['positions']) if p['stratum']==s and p['book_index']==book]].mean()) for book in range(16)] for s in row['strata']}
            row['discounted_stratum_ci']={s:paired_ci(v) for s,v in row['discounted_stratum_books'].items()}
            modes[mode]=row
        numerical=dict(layout_controls=r['index_shift_layout_controls'],fp32=[c['fp32_control'] for p in r['positions'] for c in p['conditions'] if 'fp32_control' in c])
        intervention.append(dict(step=step,modes=modes,numerical=numerical))
        for ax,stratum in [(axes[0],'confident_word_start'),(axes[1],'confident_inside_word')]:
            chosen=[i for i,p in enumerate(r['positions']) if p['stratum']==stratum]
            curve=curves[chosen,1:].mean((0,1))
            # Cumulative NLL has an interpretable plateau when the local effect ends.
            ax.plot(np.arange(1,8193),np.cumsum(curve),label=str(step));ax.set_ylabel('Cumulative NLL_skip − NLL_emit');ax.grid(alpha=.2)
    axes[0].set_title('Word-start positions: final gate confidently emits')
    axes[1].set_title('Inside-word positions: final gate confidently skips')
    axes[0].legend(ncol=6);axes[1].set_xlabel('Bytes after intervention; far-field bf16 tails require numerical controls')
    fig.suptitle('Paired emission intervention — positive values favor emit\n16 books; fixed final-defined strata; three common sampling seeds')
    fig.savefig(out/'interventions.png',dpi=160,bbox_inches='tight');plt.close(fig)
    pressure=[]
    for step in sampling['routing_strata']:
        r=json.loads((root/'routing-strata'/f'step-{step}.json').read_text())
        pressure.append(dict(step=step,strata={name:{key:avg([b['strata'][name][key] for b in r['batches']]) for key in ['predictive_ascent','modulated_ascent','modulation_change','decisions']} for name in r['batches'][0]['strata']}))
    execution=[json.loads((root/'execution-controls'/f'step-{s}.json').read_text()) for s in [0,500,15000,20000,25000,anchors[-1]]]
    early=next(r for r in intervention if r['step']==500)
    growth={mode:{s:paired_ci(np.array(intervention[-1]['modes'][mode]['discounted_stratum_books'][s])-np.array(early['modes'][mode]['discounted_stratum_books'][s])) for s in early['modes'][mode]['strata']} for mode in ['sampled','threshold']}
    write(out/'summary.json',dict(gradients=gradients,compatibility=matrices,final_receiver=native,cross_gate=cross,interventions=intervention,routing_strata=pressure,execution_controls=execution,discounted_effect_growth_500_to_final=growth,
          caveats=['Frozen weights from fast-training trajectory; no historical optimizer moments.',
          'Policy transfer separates placement from feature-coordinate compatibility; weight swaps also change fine skip/readout compatibility.',
          'Threshold initialization has no native emissions, so an inserted coarse token can persist without later boundaries; not evidence of semantic memory.',
          'Long-horizon bf16 differences require comparison to the index-shift and fp32 controls.',
          'One training seed, sampled validation books; confidence intervals resample books, not bytes.']))
    lines=['# Checkpoint investigations: results','', 'All analyses are frozen-checkpoint probes. No fitting, parameter updates, or new training. See manifests and source snapshots for controls.','', '## Gradient comparison','', '| Step | Fast vs original relative L2 % | Cosine | Mean8 numerical control % | Actual split/replay control % |','|---:|---:|---:|---:|---:|']
    for r in gradients:
        g=r['groups']['all'];lines.append(f"| {r['step']} | {100*g['fast_relative_l2']:.4f} | {g['fast_cosine']:.8f} | {100*g['average8_control']:.4f} | {100*r['split_execution_control']['relative_l2']:.4f} |")
    lines += ['', '## Compatibility with the final predictor','', '| Experiment | Donor | PPL | Excess NLL (book bootstrap95%) | Shuffling penalty NLL |','|---|---:|---:|---:|---:|']
    for exp,values in native.items():
        for donor,r in values.items():
            c=r['sampled_excess_nll'];lines.append(f"| {exp} | {donor} | {r['sampled_ppl']:.4f} | {c['mean']:.6f} [{c['ci95'][0]:.6f}, {c['ci95'][1]:.6f}] | {r['shuffled_excess_nll']:.4f} |")
    lines += ['', '## Emission intervention: sampled policies','', 'Positive mean NLL_skip−NLL_emit favors emitting. These selected positions include confident emit/skip, least-confident, punctuation, and uniform strata; they are not a random estimate of every possible decision.','', '| Step | 1–128 | 129–512 | 513–2048 | 2049–8192 |','|---:|---:|---:|---:|---:|']
    for r in intervention:lines.append('| '+str(r['step'])+' | '+' | '.join(f"{r['modes']['sampled']['horizons'][h]['mean']:.7f}" for h in horizons)+' |')
    lines += ['', '## Interpretation limits','', 'Gradient differences include estimator variation and bf16 execution effects; numerical controls establish their scale, not long-run optimizer equivalence. Historical AdamW states are unavailable. Cross-time feature-coordinate mismatch can break weight swaps while boundary policies remain compatible. The coarse stack has a255-token receptive field at patch resolution, but byte horizons depend on future emission spacing; retained coarse context can persist when no further emissions occur. Long-distance aggregate effects alone do not establish semantics. See fp32 and index-shift controls before interpreting numerical tails.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Study report',out/'REPORT.md',flush=True)


if __name__=='__main__':main()
