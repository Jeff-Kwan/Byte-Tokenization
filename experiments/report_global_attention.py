"""Summarize global-attention measurements without repeating GPU work."""
import argparse,json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',default='runs/global-attention');a=p.parse_args();root=Path(a.root)
    sections=[]
    for sub in ('block-sweep','width-sweep'):
        file=root/sub/'results.json'
        if not file.exists():continue
        rows=json.loads(file.read_text())
        corrections={}
        for name in ('cudnn-fine-corrected.json','cudnn-coarse-corrected.json'):
            corrected=root/name
            if corrected.exists():
                r=json.loads(corrected.read_text());corrections[(r['kind'],r['width'],r['length'])]=r
        rows=[corrections.get((r.get('kind'),r.get('width'),r.get('length')),r) for r in rows]
        table=['| Backend | B | Length | Width | Blocks | Mode | Mean / median / P95 ms | Allocated / reserved GiB |',
               '|---|---:|---:|---:|---:|---|---:|---:|']
        for r in rows:
            if r['status']=='omitted':continue
            if 'out of resource' in r.get('error',''):r=dict(r,status='kernel shared-memory limit')
            elif 'Num hidden_dim' in r.get('error',''):r=dict(r,status='cuDNN head dimension unsupported')
            values=f"{r['mean_ms']:.3f} / {r['median_ms']:.3f} / {r['p95_ms']:.3f}" if r['status']=='ok' else r['status']
            mem=f"{r['allocated_GiB']:.3f} / {r['reserved_GiB']:.3f}" if r['status']=='ok' else '—'
            table.append(f"| {r['kind']} | {r.get('batch','—')} | {r.get('length','—')} | {r.get('width','—')} | {r.get('depth','—')} | {'training' if r.get('grad') else 'reward'} | {values} | {mem} |")
        sections.append('## '+sub+'\n\n'+'\n'.join(table))
    check=root/'compatibility/report.json'
    if check.exists():
        result=json.loads(check.read_text());fixed=root/'hierarchy-fixed/report.json'
        if fixed.exists():
            rerun=json.loads(fixed.read_text());result['hierarchy']=rerun.get('hierarchy');result['status']=rerun['status']
            if rerun['status']=='passed':result.pop('error',None)
        sections.append('## Compatibility\n\nStatus: '+result['status']+'.')
        for c in result.get('cases',[]):
            g=[r for r in c['steps'] if r['grad']]
            sections.append(f"{c['kind']}: {c['compilations']} compiled variants; {c['retained_train_graphs']} retained training shapes; max output error {max(r['output_abs_error'] for r in c['steps']):.6g}; max gradient error {max(r['gradient_abs_error'] for r in g):.6g}; max relative parameter difference {max(r['parameter_relative_error'] for r in g):.6g}; max first-moment difference {max(r['moment_abs_error'] for r in g):.6g}.")
        if 'error' in result:sections.append(result['error'])
        if result.get('hierarchy'):sections.append('Small G5 hierarchy: '+result['hierarchy']['status']+'; production replay/cache stats are in report.json. This is not a full-size capacity check.')
    intro='''# Causal global attention versus SWA

RTX5090, BF16 autocast / FP32 parameters and residuals, two heads, MLP ratio4.
Fixed resident random data, seed5678. All cases whole-stack compiled and replayed;
20 warmups and100 timed steps. Training includes input gradients, backward and
AdamW outside replay (LR0, decay0.1); rewards are no-grad forward only. Setup is
excluded. Rows are isolated blocks/stacks, not end-to-end NTP training. Allocated
and reserved memory include inputs, gradients, optimizer state and retained pools.

SWA uses window512/ALiBi; global-alibi is global Flex retaining ALiBi. global-none
and sdpa-none compare identical no-bias global attention through Flex versus
forced Flash. sdpa-cudnn forces cuDNN; sdpa-rope uses Flash with RoPE.
Positional variants are architecture controls, not identical training semantics.
No math fallback or microbatching. Absolute short-step wall times include host
and optimizer overhead; a single100-step sample is not a repeated estimate.
Kernel/backend choices can vary by shape; do not infer a universal winner.

'''
    (root/'REPORT.md').write_text(intro+'\n\n'.join(sections)+'\n')
    print(root/'REPORT.md')


if __name__=='__main__':main()
