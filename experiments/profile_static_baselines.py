"""Controlled static baseline timing, utilization and launch tracing (no fitting)."""
import argparse,json,time,statistics,os
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,open_bytes,book_windows,windows,cosine_lr,set_learning_rate,Metrics,save_weights
from experiments.compiled_baseline import compile_baseline
from experiments.input_pipeline import PinnedWindowLoader
from experiments.microbatch import backward_microbatch
from experiments.benchmark_optimized_pg19 import NvmlSampler,window_average


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',choices=['mixed','4','6'],default='mixed')
    p.add_argument('--mode',choices=['default','reduce-overhead'],default='default')
    p.add_argument('--fused-optimizer',action='store_true')
    p.add_argument('--step-replay',action='store_true')
    p.add_argument('--realistic-loop',action='store_true')
    p.add_argument('--input',choices=['resident','pinned'],default='resident')
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--trace-steps',type=int,default=0)
    p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(5678)
    c=json.loads(Path('runs/pg19-16k/baseline-32-64-64-32-w512-1epoch/config.json').read_text())
    c.update(layer_widths=[32,64,64,32] if a.layout=='mixed' else None,
        layers_per_scale=[[4 if a.layout=='mixed' else int(a.layout)]],attention_window=512 if a.layout=='mixed' else 128,
        compile=False,fused_regions=False)
    device=torch.device('cuda');name,model=next(iter(models(argparse.Namespace(**c),device).items()));model.train()
    if a.layout=='mixed':
        model.load_state_dict(torch.load(Path(c['output'])/'weights.pt',map_location=device,weights_only=True)[name])
    data=open_bytes(c['data'],'train');starts=list(book_windows(c['data'],'train',len(data),16384,drop_tails=True))
    order=np.random.default_rng(5678).permutation(starts)
    starts=np.random.default_rng(5678).choice(starts,16,replace=False).tolist()
    tokens=windows(data,starts,16384,device)
    loader=PinnedWindowLoader(data,16,16384,device) if a.input=='pinned' else None
    compiled=compile_baseline(model,16384,mode=a.mode)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.,weight_decay=.1,fused=True if (a.fused_optimizer or a.step_replay) else None,capturable=a.step_replay)
    for group in optimizer.param_groups:group["lr_multiplier"]=1.
    if a.realistic_loop and (not a.step_replay or not loader):
        raise ValueError("realistic-loop requires complete-step replay and pinned input")
    measuring=False;measured_step=0
    if a.realistic_loop:(out/"checkpoints").mkdir()
    engine=None
    if a.step_replay:
        from experiments.static_baseline_step import StaticBaselineStep
        engine=StaticBaselineStep(model,compiled,optimizer,tokens)
    from contextlib import nullcontext
    tracing=False
    def tag(label):return torch.profiler.record_function(label) if tracing else nullcontext()
    def step():
        nonlocal measured_step
        live_starts=starts
        if a.realistic_loop and measuring:
            measured_step+=1
            live_starts=order[(measured_step-1)*16:measured_step*16].tolist()
            set_learning_rate(optimizer,cosine_lr(measured_step,42793,.001,.0001))
        if a.mode=='reduce-overhead':torch.compiler.cudagraph_mark_step_begin()
        with tag('input'):
            batch=loader.load(live_starts) if loader else tokens
        if engine is not None:
            with tag('complete_step_replay'):result=engine(batch)
            if a.realistic_loop and measuring:
                if measured_step==1 or measured_step%100==0:
                    metrics=Metrics(argparse.Namespace(**c),details=False);metrics.add(result,batch)
                    with (out/'training.jsonl').open('a') as log:log.write(json.dumps(dict(step=measured_step,model=metrics.summary()))+'\n')
            if loader:loader.mark_consumed()
            if a.realistic_loop and measuring and measured_step%250==0:
                save_weights(out/'checkpoints',{name:model})
            return result['byte_loss']
        with tag('zero_grad'):optimizer.zero_grad(set_to_none=True)
        with tag('forward'),torch.autocast('cuda',dtype=torch.bfloat16):result=compiled(batch,1)
        with tag('backward'):backward_microbatch(result['loss'],model,weight=1.,more_microbatches=False)
        if loader:loader.mark_consumed()
        loss=result['byte_loss'];del result
        with tag('optimizer'):optimizer.step()
        return loss
    report=dict(arguments=vars(a),config=c,starts=starts,torch=torch.__version__,gpu=torch.cuda.get_device_name(),parameters=sum(p.numel() for p in model.parameters()),status='warming')
    try:
        for _ in range(20):last=step()
        torch.cuda.synchronize()
        # Stabilize the driver's rolling utilization/clock window before timing.
        began=time.perf_counter();extra=0
        while time.perf_counter()-began<2.:
            last=step();extra+=1
        torch.cuda.synchronize()
        report['warmup_steps']=20+extra
        if a.realistic_loop:
            for state in optimizer.state.values():
                for value in state.values():
                    if isinstance(value,torch.Tensor):value.zero_()
        measuring=True
        sampler=NvmlSampler(interval=.05);sampler.start()
        torch.cuda.reset_peak_memory_stats()
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(a.steps)]
        ticks=os.sysconf('SC_CLK_TCK')
        def cpu_time():
            st=Path('/proc/self/stat').read_text().split();return (int(st[13])+int(st[14]))/ticks
        cpu0=cpu_time();began=time.perf_counter()
        for start,end in events:start.record();last=step();end.record()
        torch.cuda.synchronize();ended=time.perf_counter();cpu1=cpu_time();sampler.close()
        ms=[s.elapsed_time(e) for s,e in events]
        report.update(status='ok',mean_wall_ms=(ended-began)*1000/a.steps,median_stream_ms=statistics.median(ms),p95_stream_ms=sorted(ms)[int(.95*len(ms))-1],
            gpu_utilization=window_average(sampler.samples,began,ended),memory_utilization=window_average(sampler.samples,began,ended,'memory'),
            cpu_percent=(cpu1-cpu0)/(ended-began)*100,peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,loss=float(last),samples=sampler.samples)
        measuring=False
        grads={n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in model.named_parameters()}
        # Fresh matched optimizer states permit a nonzero-update equivalence
        # check despite different clock-stabilization warmup counts.
        check_opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.1,fused=True if (a.fused_optimizer or a.step_replay) else None)
        for _ in range(2):check_opt.step()
        snapshot=dict(gradients=grads,updated_parameters={n:p.detach().cpu().clone() for n,p in model.named_parameters()},
            moments={n:{k:v.detach().cpu().clone() for k,v in check_opt.state[p].items()} for n,p in model.named_parameters()})
        torch.save(snapshot,out/'equivalence.pt')
        if a.trace_steps:
            tracing=True
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(a.trace_steps):step()
            prof.export_chrome_trace(str(out/'trace.json'))
            (out/'cpu-table.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=40))
            (out/'cuda-table.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        if loader:loader.close()
    except Exception as error:
        import traceback
        report.update(status='error',error=repr(error),traceback=traceback.format_exc())
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('samples','config','traceback')}),flush=True)


if __name__=='__main__':main()
