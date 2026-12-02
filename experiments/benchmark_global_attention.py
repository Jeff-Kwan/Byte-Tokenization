"""Global-vs-windowed block benchmark; isolated processes, exact requested shapes."""
from execution import memory_metrics

import argparse,json,statistics,subprocess,sys,time
from pathlib import Path


def block(kind,width,depth=1):
    from torch import nn
    from model.attention_hierarchy import LocalAttentionBlock
    from model.global_attention import GlobalAttention
    from model.local_attention import ALiBiLocalAttention
    layers=[]
    for _ in range(depth):
        layer=LocalAttentionBlock(width,2,512,4)
        if kind.startswith('sdpa'):layer.attention=GlobalAttention(width,2,'rope' if kind=='sdpa-rope' else 'none',backend='cudnn' if kind=='sdpa-cudnn' else 'auto')
        elif kind=='global-alibi':layer.attention=ALiBiLocalAttention(width,2,2**30)
        elif kind=='global-none':
            from model.local_attention import LocalAttention
            layer.attention=LocalAttention(width,2,2**30,position_encoding='none')
        layers.append(layer)
    return nn.Sequential(*layers)


def case(a):
    import torch
    from torch import nn
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from contextlib import nullcontext
    from experiments.region_graph import capture_region,attention_resources
    torch.set_num_threads(1);torch.manual_seed(5678)
    row=dict(kind=a.kind,batch=a.batch,length=a.length,width=a.width,depth=a.depth,grad=not a.reward,
             warmup=20,steps=a.steps,regional=a.regional,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
             precision='BF16 autocast / FP32 weights and residuals',status='starting',
             backend_selection='explicit-aten-cudnn' if a.kind=='sdpa-cudnn' else 'context-flash' if a.kind.startswith('sdpa') else 'flex')
    try:
        class Loss(nn.Module):
            def __init__(self):super().__init__();self.layers=block(a.kind,a.width,a.depth)
            def forward(self,x):return self.layers(x).float().square().mean()
        m=Loss().cuda();x=torch.randn(a.batch,a.length,a.width,device='cuda',requires_grad=not a.reward)
        resources=attention_resources([m],a.length,x.device)
        start=time.perf_counter()
        if a.regional:
            from model.fused_regions import enable_fused_regions
            compiled=enable_fused_regions(m)
        else:
            compiled=torch.compile(m,fullgraph=True,dynamic=True)
        backend=sdpa_kernel(SDPBackend.CUDNN_ATTENTION if a.kind=='sdpa-cudnn' else SDPBackend.FLASH_ATTENTION) if a.kind.startswith('sdpa') else nullcontext()
        with backend:
            if not a.reward:
                replay=capture_region(compiled,(x,))
                opt=torch.optim.AdamW(m.parameters(),lr=0.,weight_decay=.1)
                def step():
                    opt.zero_grad(set_to_none=True);x.grad=None
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=replay(x)
                    loss.backward();opt.step()
            else:
                def forward():
                    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):return compiled(x)
                stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):forward()
                torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):output=forward()
                def step():graph.replay()
            for _ in range(20):step()
            torch.cuda.synchronize();row['setup_seconds']=time.perf_counter()-start
            row['setup_peak_allocated_GiB']=memory_metrics.max_memory_allocated()/2**30
            row['setup_peak_reserved_GiB']=memory_metrics.max_memory_reserved()/2**30
            memory_metrics.reset_peak_memory_stats()
            events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(a.steps)]
            start=time.perf_counter()
            for s,e in events:s.record();step();e.record()
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            timings=[s.elapsed_time(e) for s,e in events]
            row.update(status='ok',mean_ms=elapsed*1000/a.steps,median_ms=statistics.median(timings),p95_ms=sorted(timings)[int(.95*(a.steps-1))],
                       allocated_GiB=memory_metrics.max_memory_allocated()/2**30,reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                       flash_forced=a.kind.startswith('sdpa') and a.kind!='sdpa-cudnn',forced_backend='cudnn' if a.kind=='sdpa-cudnn' else 'flash' if a.kind.startswith('sdpa') else 'flex')
            if (a.width==32 and a.kind in ('global-none','sdpa-none','sdpa-cudnn')) or a.kind=='sdpa-cudnn':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                    step();torch.cuda.synchronize()
                events=prof.key_averages()
                row['profile_top_ops']=[dict(name=e.key,calls=e.count,self_device_us=e.self_device_time_total) for e in sorted(events,key=lambda e:e.self_device_time_total,reverse=True)[:12]]

    except Exception as e:
        row.update(status='kernel_resource_limit' if 'out of resource' in str(e) else 'oom' if isinstance(e,torch.OutOfMemoryError) else 'error',error=repr(e),
                   failure_peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                   failure_peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30)
    Path(a.output).write_text(json.dumps(row,indent=2)+'\n');print(json.dumps(row),flush=True)
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',action='store_true');p.add_argument('--regional',action='store_true');p.add_argument('--steps',type=int,default=100);p.add_argument('--extended',action='store_true');p.add_argument('--output',required=True)
    p.add_argument('--kind',choices=['swa','global-alibi','global-none','sdpa-none','sdpa-rope','sdpa-cudnn']);p.add_argument('--batch',type=int);p.add_argument('--length',type=int);p.add_argument('--width',type=int);p.add_argument('--depth',type=int,default=1);p.add_argument('--reward',action='store_true');a=p.parse_args()
    if a.case:case(a);return
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rows=[]
    # Fine byte layer, two-layer coarse selected route, and four reward routes.
    shapes=[(16,16384,32,1,False)]+[(16,n,64,2,False) for n in (1024,4096,16384)]+[(64,n,64,2,True) for n in (4096,16384)]
    if a.extended:
        shapes=[(16,16384,32,1,False),(16,4096,64,2,False)]+[(16,4096,d,2,False) for d in (128,256,512)]
    for b,n,d,depth,reward in shapes:
        kinds=(('global-none','sdpa-none','sdpa-cudnn') if d==32 else ('global-none','sdpa-cudnn') if d==64 else ('swa','global-none','sdpa-none','sdpa-cudnn')) if a.extended else ('swa','sdpa-none') if reward else ('swa','global-alibi','sdpa-none','sdpa-rope')
        for kind in kinds:
            name=f'{kind}-b{b}-n{n}-d{d}-l{depth}'+('-reward' if reward else '')
            file=out/(name+'.json')
            cmd=[sys.executable,'-u','-m','experiments.benchmark_global_attention','--case','--kind',kind,'--batch',str(b),'--length',str(n),'--width',str(d),'--depth',str(depth),'--output',str(file)]
            if reward:cmd+=['--reward']
            with (out/(name+'.log')).open('w') as log:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
            row=json.loads(file.read_text()) if file.exists() else dict(status='process_failed',exit_code=r.returncode,name=name)
            rows.append(row);(out/'results.json').write_text(json.dumps(rows,indent=2)+'\n');print(name,row.get('status'),row.get('mean_ms'),flush=True)


if __name__=='__main__':main()
