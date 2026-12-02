"""Checks and profiles for prepared three-scale PG19 models; never full training."""
from execution import memory_metrics

import argparse,json,time,statistics,traceback
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,make_optimizer,open_bytes,book_windows,cosine_lr,set_learning_rate
from experiments.hierarchy_readiness import runtime
from experiments.input_pipeline import PinnedWindowLoader
from experiments.profiling import NvmlSampler,window_average
from experiments.memory_preflight import stress_phases,failure_status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('check',choices=['preflight','profile']);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--profile-steps',type=int,default=500);p.add_argument('--trace-steps',type=int,default=5)
    p.add_argument('--stress-rate',type=float,default=.6,help='advisory per-stage preflight emission rate')
    a=p.parse_args();c=argparse.Namespace(**json.loads(Path(a.config).read_text()))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    result=dict(status='starting',check=a.check,config=vars(c),phases=[],dense_capture_hold=80,stress_rate=a.stress_rate)
    (out/'config.json').write_text(json.dumps(vars(c),indent=2)+'\n')
    graph=loader=sampler=None;step_number=0;last_loss=None
    try:
        torch.set_num_threads(c.cpu_threads);torch.manual_seed(c.seed)
        model=next(iter(models(c,torch.device('cuda')).values()));model.train();graph=runtime(model,c)
        optimizer=make_optimizer(model,c.lr,c.gate_lr_multiplier,c.tokenizer_lr_multiplier,weight_decay=c.weight_decay)
        stream=open_bytes(c.data,'train');valid=list(book_windows(c.data,'train',len(stream),c.length,drop_tails=True))
        order=np.random.default_rng(c.seed).permutation(valid);loader=PinnedWindowLoader(stream,c.batch_size,c.length,'cuda')
        generator=torch.Generator(device='cuda').manual_seed(c.seed+17)
        uniforms=[torch.rand(c.batch_size,c.group_size,c.length,device='cuda',generator=generator) for _ in range(2)]
        log=(out/'steps.jsonl').open('w',buffering=1)
        def step(rates):
            nonlocal step_number,last_loss
            step_number+=1
            first=((step_number-1)*c.batch_size)%(len(order)//c.batch_size*c.batch_size)
            starts=order[first:first+c.batch_size].tolist() if rates is None else order[:c.batch_size].tolist()
            tokens=loader.load(starts);optimizer.zero_grad(set_to_none=True)
            lr=cosine_lr(step_number,len(valid)//c.batch_size,c.lr,c.min_lr) if c.cosine else c.lr
            set_learning_rate(optimizer,lr)
            masks=None
            if rates is not None:
                lo=uniforms[0]<rates[0];hi=(uniforms[1]<rates[1])&lo;masks=(lo,hi)
            with torch.autocast('cuda',dtype=torch.bfloat16):r=model(tokens,c.group_size,actions=masks,stage_backbone=graph)
            r['loss'].backward();optimizer.step();last_loss=r['loss'].detach()
            if step_number==1 or step_number%c.log_every==0:
                gates=[float(v.sum()/e.sum().clamp_min(1)) for v,e in zip(r['probabilities'],r['eligible'])]
                log.write(json.dumps(dict(step=step_number,loss=float(r['loss'].detach()),ntp=float(r['ntp_loss'].detach()),
                    emissions=gates,unique=r['unique_routes'],replay=graph.stats()))+'\n')
            del r;graph.step_boundary();loader.mark_consumed()
        if a.check=='preflight':
            schedule=[((rate,rate),count) for rate,count in stress_phases(a.stress_rate)]
            schedule.append(((a.stress_rate,0.),80))
        else:schedule=[(None,320),(None,a.profile_steps)]
        for rates,count in schedule:
            result['active_phase']=dict(rates=rates,steps=count)
            measured=a.check=='profile' and bool(result['phases'])
            if measured:sampler=NvmlSampler(interval=.05);sampler.start()
            torch.cuda.synchronize();memory_metrics.reset_peak_memory_stats();start=time.perf_counter()
            events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(count)]
            for begin,end in events:begin.record();step(rates);end.record()
            torch.cuda.synchronize();stop=time.perf_counter()
            if not bool(torch.isfinite(last_loss)):raise FloatingPointError('nonfinite loss in checked phase')
            samples=[]
            if sampler:sampler.close();samples=sampler.samples;sampler=None
            ms=[begin.elapsed_time(end) for begin,end in events]
            row=dict(rates=rates,steps=count,mean_wall_ms=(stop-start)*1000/count,
                     median_stream_ms=statistics.median(ms),p95_stream_ms=float(np.quantile(ms,.95)),
                     peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                     peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                     gpu_utilization=window_average(samples,start,stop) if samples else None,replay=graph.stats())
            result['phases'].append(row);result['status']='running'
            (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(row),flush=True)
        if a.check=='profile' and a.trace_steps:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(a.trace_steps):step(None)
            prof.export_chrome_trace(str(out/'trace.json'))
            (out/'cpu.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=30))
            (out/'gpu.txt').write_text(prof.key_averages().table(sort_by='self_device_time_total',row_limit=30))
        if a.check=='preflight':
            target=[int(np.ceil(c.length*a.stress_rate)),int(np.ceil(c.length*a.stress_rate**2))]
            for kind in ('selected','reward'):
                verified=any(all(x>=y for x,y in zip(cap,target))
                    for phase in result['phases'] for cap in phase['replay']['nested'][kind]['capacities'])
                result[f'stress_{kind}_replay_verified']=verified
                if a.stress_rate==1:result[f'dense_{kind}_replay_verified']=verified
            if not result['stress_selected_replay_verified']:
                result['warning']='Stress selected replay was not admitted; warmed capacity coverage is incomplete.'
                print(result['warning'],flush=True)
        result['status']='passed';log.close()
        if result.get('warning'):result['status']='warning_replay_coverage'
    except Exception as e:
        result.update(status=failure_status(e,a.check),error=repr(e),
                      traceback=traceback.format_exc(),failed_step=step_number)
        if result['status']=='warning_oom':
            result['warning']='Advisory memory-headroom check failed; not a launch blocker. Actual training OOMs remain errors.'
            print(result['warning'],flush=True)
        traceback.print_exc()
        if isinstance(e,torch.OutOfMemoryError):(out/'oom-memory.txt').write_text(torch.cuda.memory_summary())
    finally:
        if sampler:sampler.close()
        (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['status']!='passed' and not result['status'].startswith('warning_'):raise SystemExit(1)
    if result['status']=='warning_oom':return
    # Release completed training graphs only after all forward/backward work.
    if graph:graph.clear()
    if loader:loader.close()


if __name__=='__main__':main()
