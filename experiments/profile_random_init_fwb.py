"""Fixed-weight, warmed forward/backward comparison at the current PG19 shapes."""
import argparse
import copy
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from experiments.hierarchy_readiness import config, runtime
from experiments.experiment import models, open_bytes, book_windows, windows
from experiments.compiled_baseline import compile_baseline
from experiments.benchmark_optimized_pg19 import NvmlSampler, window_average


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['baseline','hierarchy'])
    parser.add_argument('--output',required=True)
    a=parser.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(5678)
    c=config();device=torch.device('cuda');baseline=a.model=='baseline'
    if baseline:
        c.layers_per_scale=[[4]];c.layer_widths=[32,64,64,32];c.post_fine_layers=0
        c.compile=False;c.fused_regions=False;c.coarse_width=None
    _,model=next(iter(models(c,device).items()));model.train()
    initial={n:p.detach().clone() for n,p in model.named_parameters()}
    data=open_bytes(c.data,'train')
    valid=list(book_windows(c.data,'train',len(data),c.length,drop_tails=True))
    starts=np.random.default_rng(c.seed).permutation(valid)[:c.batch_size].tolist()
    tokens=windows(data,starts,c.length,device)
    graph=None;tracing=False
    def tag(s):return torch.profiler.record_function(s) if tracing else nullcontext()
    if baseline:
        compiled=compile_baseline(model,c.length)
        def body():
            model.zero_grad(set_to_none=False)
            with torch.autocast('cuda',dtype=torch.bfloat16):r=compiled(tokens,1)
            r['loss'].backward()
            return r['byte_loss']
        current=torch.cuda.current_stream(device);warm=torch.cuda.Stream(device=device);warm.wait_stream(current)
        with torch.cuda.stream(warm):
            for _ in range(3):body()
        current.wait_stream(warm);current.synchronize()
        # Fixed shape and parameters: preserve resources throughout replay.
        from experiments.region_graph import attention_resources
        resources=attention_resources([model],c.length,tokens.device)
        replay=torch.cuda.CUDAGraph()
        with torch.cuda.graph(replay):last=body()
        def step():
            with tag('baseline_forward_backward_replay'):replay.replay()
            return last
    else:
        graph=runtime(model,c)
        def step():
            with tag('zero_grad'):model.zero_grad(set_to_none=True)
            with tag('hierarchy_forward'),torch.autocast('cuda',dtype=torch.bfloat16):r=model(tokens,c.group_size,stage_backbone=graph)
            with tag('hierarchy_backward'):r['loss'].backward()
            loss=r['byte_loss'].detach();del r
            with tag('step_boundary'):graph.step_boundary()
            return loss
    report=dict(model=a.model,config=vars(c),batch=c.batch_size,length=c.length,group=1 if baseline else c.group_size,
        frozen_random_init=True,optimizer=False,input='resident fixed PG19 training windows',starts=starts,
        seed=c.seed,parameters=sum(p.numel() for p in model.parameters()),gpu=torch.cuda.get_device_name(),torch=torch.__version__)
    for _ in range(320):last=step()
    torch.cuda.synchronize();began=time.perf_counter()
    while time.perf_counter()-began<2.:last=step()
    torch.cuda.synchronize()
    before=copy.deepcopy(graph.stats()) if graph else None
    sampler=NvmlSampler(interval=.05);sampler.start();torch.cuda.reset_peak_memory_stats()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(500)]
    began=time.perf_counter()
    for start,end in events:start.record();last=step();end.record()
    torch.cuda.synchronize();ended=time.perf_counter();sampler.close()
    ms=[s.elapsed_time(e) for s,e in events]
    report.update(steps=500,mean_wall_ms=(ended-began)*2,median_stream_ms=statistics.median(ms),p95_stream_ms=float(np.quantile(ms,.95)),
        gpu_utilization=window_average(sampler.samples,began,ended),peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,byte_nll=float(last),replay_before=before,replay_after=graph.stats() if graph else None)
    assert all(torch.equal(initial[n],p) for n,p in model.named_parameters()),'weights changed'
    report['weights_unchanged']=True
    if graph:
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            fine=model.stages[0](model.embedding(tokens))[:,None]
            p=model.gates[0](fine).squeeze(-1).sigmoid()
        report['initial_mean_p']=float(p.mean())
    tracing=True
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(20):step()
    prof.export_chrome_trace(str(out/'trace.json'))
    (out/'gpu-table.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=50))
    (out/'cpu-table.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=30))
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','replay_before','replay_after')}),flush=True)


if __name__=='__main__':main()
