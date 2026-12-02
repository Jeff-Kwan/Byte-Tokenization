"""Isolated fixed-shape SWA-block training-step sweep using native compiled regions."""
from execution import memory_metrics

import argparse
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def case(args):
    import torch
    from torch import nn
    from model.attention_hierarchy import LocalAttentionBlock
    from model.fused_regions import enable_fused_regions
    from experiments.region_graph import capture_region

    torch.set_num_threads(1)
    torch.manual_seed(5678)
    class LayerLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = LocalAttentionBlock(args.dim, args.heads, args.window, mlp_ratio=4)
        def forward(self, x, target):
            return (self.block(x).float() - target).square().mean()

    report = dict(dim=args.dim, heads=args.heads, head_dim=args.dim//args.heads,
                  window=args.window, batch_size=8, length=32768, warmup_steps=20,
                  measured_steps=100, replay=True, compiled_regions=True,
                  dtype='BF16 autocast; FP32 parameters/residual stream', input_grad=True,
                  loss='mean squared error against fixed synthetic target',
                  optimizer='AdamW lr=0, weight_decay=0.01 (moments updated; weights frozen)',
                  torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(), status='running')
    start=time.perf_counter()
    try:
        model=enable_fused_regions(LayerLoss().cuda().train())
        report['parameters']=sum(p.numel() for p in model.parameters())
        x=torch.randn(8,32768,args.dim,device='cuda',requires_grad=True)
        target=torch.randn_like(x,requires_grad=False)
        model.block.attention.prepare(32768,x.device)
        replay=capture_region(model,(x,target))
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.,weight_decay=.01)
        def step():
            optimizer.zero_grad(set_to_none=True);x.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=replay(x,target)
            loss.backward();optimizer.step()
            return loss
        for _ in range(20):loss=step()
        torch.cuda.synchronize()
        report['preparation_and_warmup_seconds']=time.perf_counter()-start
        memory_metrics.reset_peak_memory_stats()
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(100)]
        began=time.perf_counter()
        for a,b in events:
            a.record();loss=step();b.record()
        torch.cuda.synchronize()
        report['mean_wall_ms']=(time.perf_counter()-began)*10
        ms=[a.elapsed_time(b) for a,b in events]
        report.update(status='ok',mean_stream_ms=statistics.mean(ms),median_stream_ms=statistics.median(ms),
                      p95_stream_ms=sorted(ms)[94],min_stream_ms=min(ms),max_stream_ms=max(ms),
                      peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                      peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                      loss=float(loss.detach()),steps_per_second=1000/report['mean_wall_ms'])
    except Exception as error:
        message=str(error)
        status='oom' if isinstance(error,torch.OutOfMemoryError) else 'unsupported' if 'must be at least 16' in message else 'error'
        report.update(status=status,error_type=type(error).__name__,error=message[:12000])
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='error'}),flush=True)
    return 0 if report['status'] in ('ok','unsupported','oom') else 1


def generate_report(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(output);rows=json.loads((out/'results.json').read_text())
    lookup={(r['dim'],r['heads'],r['window']):r for r in rows};windows=[128,256,512,1024]
    text='''# SWA block performance sweep

    RTX 5090; batch 8, sequence length 32768; one ALiBi LocalAttentionBlock,
    including QKV/output projections, two RMSNorms, residuals, and 4x SiLU MLP.
    BF16 autocast with FP32 parameters/residual stream; input gradients included.
    Uses the production dynamic compiled FlexAttention and native compiled
    RMSNorm/MLP regions, plus fixed-shape forward/backward CUDA replay via
    capture_region. It does not compile the entire block into one new kernel.
    AdamW is outside replay, matching the baseline arrangement.

    Exactly 20 complete optimizer warmup steps and 100 measured steps per case.
    PyTorch graph capture internally warms 2 times before those 20 steps; kernel
    compilation, mask creation, capture, and optimizer-state initialization are
    excluded from steady-state timing. LR=0 freezes weights/workload; AdamW moments
    and parameter-update kernels still run. Fixed random resident input and target,
    seed 5678, scalar mean-squared-error loss; no data loader, embedding, LM head,
    routing, loss logging, or checkpoint overhead. CPU threads=1. Each configuration
    runs in its own process to avoid graph-pool/compiler-cache contamination.

    Mean wall time covers all 100 steps with one synchronization at the end;
    per-step CUDA-event statistics include stream-idle gaps caused by host dispatch,
    not just active kernel time. Peak allocated/reserved memory includes live input,
    target, gradients, optimizer state, and graph allocations after warmup.
    These are isolated block training steps, not complete language-model training.
    A single short 100-step timing window is not a repeated statistical estimate.
    No microbatching or hidden dimension padding/substitution is used.

    ## Mean training-step milliseconds

    | Width | Heads | Head dim | Window 128 | 256 | 512 | 1024 |
    |---:|---:|---:|---:|---:|---:|---:|
    '''
    for dim in [32,64,128]:
     for heads in [2,4]:
      vals=[]
      for w in windows:
       r=lookup.get((dim,heads,w));vals.append('Pending' if r is None else f"{r['mean_wall_ms']:.3f}" if r['status']=='ok' else r['status'])
      text+=f'| {dim} | {heads} | {dim//heads} | '+' | '.join(vals)+' |\n'
    text+='\n## Peak allocated GiB\n\n| Width | Heads | Window 128 | 256 | 512 | 1024 |\n|---:|---:|---:|---:|---:|---:|\n'
    for dim in [32,64,128]:
     for heads in [2,4]:
      vals=[]
      for w in windows:
       r=lookup.get((dim,heads,w));vals.append('Pending' if r is None else f"{r['peak_allocated_GiB']:.3f}" if r['status']=='ok' else r['status'])
      text+=f'| {dim} | {heads} | '+' | '.join(vals)+' |\n'
    text+='''
    The current FlexAttention backend cannot lower head dimension 8 (width32/heads4).
    Those exact configurations are attempted and recorded as unsupported rather than
    silently padded or replaced. Other failures/OOMs, if any, are recorded explicitly.
    Raw JSON contains stream median/P95, reserved memory, hardware/software versions,
    and cold preparation cost. Individual logs retain backend errors. results.json
    contains all attempted cases; benchmark_swa_layer.py reproduces the sweep.
    '''
    repeats=[]
    for file in sorted(out.glob('repeat-*.json')):
        repeat=json.loads(file.read_text());repeats.append(repeat)
    if repeats:
        text+='\n## Targeted repeats of noisy cases\n\nSame 20 warmup / 100 measurement protocol; originals preserved above.\n\n| Width | Heads | Window | Original mean ms | Repeat mean ms | Repeat median/P95 ms |\n|---:|---:|---:|---:|---:|---:|\n'
        for repeat in repeats:
            key=(repeat['dim'],repeat['heads'],repeat['window']);original=lookup[key]
            text+=f"| {key[0]} | {key[1]} | {key[2]} | {original['mean_wall_ms']:.3f} | {repeat['mean_wall_ms']:.3f} | {repeat['median_stream_ms']:.3f} / {repeat['p95_stream_ms']:.3f} |\n"
    text=text.replace('\n    ', '\n')
    (out/'FINDINGS.md').write_text(text)
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True)
    for dim in [32,64,128]:
     for heads in [2,4]:
      valid=[lookup[(dim,heads,w)] for w in windows if (dim,heads,w) in lookup and lookup[(dim,heads,w)]['status']=='ok']
      if not valid:continue
      label=f'd={dim}, heads={heads}'
      for ax,metric in zip(axes,['mean_wall_ms','peak_allocated_GiB']):ax.plot([r['window'] for r in valid],[r[metric] for r in valid],marker='o',linestyle='-' if heads==2 else '--',label=label)
    for repeat in repeats:
        axes[0].scatter([repeat['window']],[repeat['mean_wall_ms']],marker='*',s=150,color='black',zorder=5,label=f"repeat d={repeat['dim']}, h={repeat['heads']}")
    axes[0].set(ylabel='Mean forward/backward/AdamW step (ms)');axes[1].set(ylabel='Peak allocated memory (GiB)')
    for ax in axes:ax.set(xlabel='SWA window size',xticks=windows);ax.grid(alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.suptitle('One compiled SWA block · B8 × 32768 · 20 warmup + 100 measured steps');fig.tight_layout(rect=(0,.15,1,.95));fig.savefig(out/'sweep.png',dpi=170)
    print(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',action='store_true')
    p.add_argument('--report-only',action='store_true')
    p.add_argument('--dim',type=int,choices=[32,64,128])
    p.add_argument('--heads',type=int,choices=[2,4])
    p.add_argument('--window',type=int,choices=[128,256,512,1024])
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.report_only:
        generate_report(a.output)
        return 0
    if a.case:
        if None in (a.dim,a.heads,a.window):p.error('case needs dimension, heads and window')
        return case(a)
    output=Path(a.output);output.mkdir(parents=True,exist_ok=True)
    results=[]
    # Separate processes prevent compiler cache limits and retained graph pools
    # from contaminating later configurations or memory measurements.
    for dim,heads,window in itertools.product([32,64,128],[2,4],[128,256,512,1024]):
        stem=f'd{dim}-h{heads}-w{window}';result=output/(stem+'.json')
        if not result.exists():
            with (output/(stem+'.log')).open('w') as log:
                completed=subprocess.run([sys.executable,'-u','-m','experiments.benchmark_swa_layer','--case',
                    '--dim',str(dim),'--heads',str(heads),'--window',str(window),'--output',str(result)],stdout=log,stderr=subprocess.STDOUT)
            if not result.exists():
                result.write_text(json.dumps(dict(dim=dim,heads=heads,window=window,status='process_failed',exit_code=completed.returncode)))
        r=json.loads(result.read_text());results.append(r)
        print(stem,r['status'],r.get('mean_wall_ms'),r.get('peak_allocated_GiB'),flush=True)
        (output/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    generate_report(output)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
