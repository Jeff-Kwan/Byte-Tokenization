"""Prepared checks for the new PG19 hierarchy. GPU work requires an explicit command."""
from execution import memory_metrics

import argparse,json,time,statistics,traceback
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import (models,make_optimizer,open_bytes,book_windows,windows,
    cosine_lr,set_learning_rate,Metrics,save_weights)
from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.input_pipeline import PinnedWindowLoader
from experiments.profiling import NvmlSampler,window_average
from experiments.memory_preflight import stress_phases,failure_status

CONFIG=Path(__file__).resolve().parents[1]/'configs/pg19-hierarchy-128d.json'


def config():
    from experiments.config import load_config
    c=load_config(CONFIG)
    c.data=str((CONFIG.parents[1]/c.data).resolve())
    return c


def runtime(model,c):
    return AttentionBackboneGraphs(model,c.coarse_graph_cache,
        selected_replay=c.cuda_graph_selected,reward_replay=c.cuda_graph_reward,
        coarse_bucket_size=c.coarse_bucket_size,
        reward_cache=c.reward_graph_cache,reward_cache_gib=c.reward_graph_cache_gib,
        reward_admission_hits=c.reward_graph_admission_hits,bucket_reward_rows=c.bucket_reward_rows,
        reward_cache_policy='bucket')


def phases(check,stress_rate=.6,hold=80):
    if check=='preflight':
        # Keep all earlier graph pools alive when approaching maximum density.
        return stress_phases(stress_rate,hold)
    if check=='shape-shift':
        anchors=[.2,.5,.1,.5,.3];result=[(.2,320)]
        for left,right in zip(anchors,anchors[1:]):
            result.extend((float(p),1) for p in np.linspace(left,right,101)[1:])
            result.append((right,100))
        result.append((.3,1000));return result
    return [(None,320),(None,1000)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('check',choices=['config','preflight','shape-shift','profile'])
    p.add_argument('--output')
    p.add_argument('--config')
    p.add_argument('--bucket-size', type=int)
    p.add_argument('--dense-capture-hold',type=int,default=80,help='preflight calls per stress phase; >=72 warms admission/cooldown')
    p.add_argument('--stress-rate',type=float,default=.6,help='advisory preflight emission rate; full density is optional')
    p.add_argument('--profile-steps', type=int, default=1000)
    p.add_argument('--trace-steps',type=int,default=20)
    p.add_argument('--utilization-target',type=float,default=99.)
    a=p.parse_args()
    from experiments.config import load_config
    c=load_config(a.config) if a.config else config()
    if a.bucket_size:c.coarse_bucket_size=a.bucket_size
    if a.check=='config':print(json.dumps(vars(c),indent=2));return
    if not a.output:p.error('GPU checks require a new --output directory')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    (out/'config.json').write_text(json.dumps(vars(c),indent=2)+'\n')
    result=dict(check=a.check,status='starting',config=vars(c),requested_batch=c.batch_size,
        requested_length=c.length,requested_group=c.group_size,phases=[],forced_masks=a.check!='profile',
        target_gpu_utilization=a.utilization_target)
    graph=None;loader=None;sampler=None
    try:
        torch.set_num_threads(c.cpu_threads);torch.manual_seed(c.seed)
        device=torch.device('cuda');name,model=next(iter(models(c,device).items()));model.train()
        ceiling=getattr(model,'emission_ceiling',None)
        if a.check in ('preflight','shape-shift') and ceiling is not None:
            a.stress_rate=min(a.stress_rate,ceiling)
        result['training_emission_ceiling']=ceiling
        result['effective_stress_rate']=a.stress_rate


        graph=runtime(model,c);optimizer=make_optimizer(model,c.lr,c.gate_lr_multiplier,
            c.tokenizer_lr_multiplier,weight_decay=c.weight_decay)
        stream=open_bytes(c.data,'train');valid=list(book_windows(c.data,'train',len(stream),c.length,drop_tails=True))
        order=np.random.default_rng(c.seed).permutation(valid);horizon=len(valid)//c.batch_size
        fixed=order[:c.batch_size].tolist()
        loader=PinnedWindowLoader(stream,c.batch_size,c.length,device)
        generator=torch.Generator(device=device).manual_seed(c.seed+17)
        # Independent uniforms per route. Full/zero masks naturally deduplicate;
        # near-full masks retain independent route differences at dense shapes.
        uniforms=torch.rand(c.batch_size,c.group_size,c.length,device=device,generator=generator)
        # Bound each forced route at the configured ceiling, avoiding random
        # over-ceiling masks that would skip the very work being checked.
        cap_mask=None
        if ceiling is not None:
            cap_mask=uniforms.argsort(-1).argsort(-1)<int(c.length*ceiling)
        noise=np.random.default_rng(c.seed+23);step_number=0;tracing=False
        from contextlib import nullcontext
        def tag(label):return torch.profiler.record_function(label) if tracing else nullcontext()
        log=(out/'training.jsonl').open('w')
        def step(probability, *, measure=False):
            nonlocal step_number
            step_number+=1
            starts=order[((step_number-1)%horizon)*c.batch_size:(step_number%horizon or horizon)*c.batch_size].tolist() if probability is None else fixed
            with tag('input'):tokens=loader.load(starts)
            optimizer.zero_grad(set_to_none=True)
            lr=cosine_lr(min(step_number,horizon),horizon,c.lr,c.min_lr);set_learning_rate(optimizer,lr)
            actions=None
            if probability is not None:
                probability=float(np.clip(probability+(noise.uniform(-.02,.02) if a.check=='shape-shift' else 0),0,1))
                masks=uniforms<probability
                actions=(masks if cap_mask is None else masks & cap_mask,)
            with tag('forward'),torch.autocast('cuda',dtype=torch.bfloat16):
                r=model(tokens,c.group_size,actions=actions,stage_backbone=graph)
            with tag('backward'):r['loss'].backward()
            if step_number==1 or step_number%c.log_every==0:
                with tag('logging'):
                    m=Metrics(c,details=False);m.add(r,tokens)
                    log.write(json.dumps(dict(step=step_number,lr=lr,metrics=m.summary()))+'\n');log.flush()
            last=dict(loss=r['loss'].detach(),byte_loss=r['byte_loss'].detach());del r
            with tag('optimizer'):optimizer.step()
            graph.step_boundary();loader.mark_consumed()
            if step_number%c.checkpoint_every==0:
                with tag('checkpoint'):save_weights(out,{name:model})
            return last
        schedule = phases(a.check,a.stress_rate,a.dense_capture_hold)
        if a.check == "profile":schedule[-1] = (None, a.profile_steps)
        for probability,count in schedule:
            result['active_phase']=dict(probability=probability,steps=count)
            measured=a.check=='profile' and result['phases']
            sampler=NvmlSampler(interval=.05) if measured else None
            if sampler:sampler.start()
            torch.cuda.synchronize();memory_metrics.reset_peak_memory_stats();began=time.perf_counter()
            events=[]
            for _ in range(count):
                start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                start.record();last=step(probability,measure=bool(measured));end.record();events.append((start,end))
            torch.cuda.synchronize();ended=time.perf_counter()
            samples=[]
            if sampler:sampler.close();samples=sampler.samples;sampler=None
            times=[s.elapsed_time(e) for s,e in events]
            row=dict(probability=probability,steps=count,mean_wall_ms=(ended-began)*1000/count,
                median_stream_ms=statistics.median(times),p95_stream_ms=float(np.quantile(times,.95)),
                peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,
                loss=float(last['loss']),gpu_utilization=window_average(samples,began,ended) if samples else None,
                replay=graph.stats(),samples=samples)
            result['phases'].append(row);result['status']='running'
            (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k not in ['samples','replay']}),flush=True)
        if a.check=='profile' and a.trace_steps:
            tracing=True
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(a.trace_steps):step(None)
            prof.export_chrome_trace(str(out/'trace.json'))
            (out/'cpu-table.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=40))
            (out/'gpu-table.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=40))
        result['status']='passed'
        if a.check=='profile' and result['phases'][-1]['gpu_utilization']<a.utilization_target:
            result['status']='utilization_target_not_met'
        log.close();loader.close();loader=None
    except Exception as error:
        result.update(status=failure_status(error,a.check),error=repr(error),traceback=traceback.format_exc(),failed_step=locals().get('step_number'))
        if result['status']=='warning_oom':
            result['warning']='Advisory memory-headroom check failed; not a launch blocker. Actual training OOMs remain errors.'
            print(result['warning'],repr(error),flush=True)
        if isinstance(error,torch.OutOfMemoryError):
            (out/'oom-memory.txt').write_text(torch.cuda.memory_summary())
    finally:
        if sampler:sampler.close()
        (out/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    if result['status'] not in ('passed','warning_oom'):raise SystemExit(1)


if __name__=='__main__':main()
