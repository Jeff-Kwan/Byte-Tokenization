"""Exact-size matched-routing training-step profiles, without model fitting."""
import argparse,collections,copy,functools,json,statistics,time
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,make_optimizer,open_bytes,book_windows
from experiments.hierarchy_readiness import runtime
from experiments.input_pipeline import PinnedWindowLoader
from experiments.profiling import NvmlSampler,window_average


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',choices=['channel','flex'],required=True);p.add_argument('--output',required=True)
    p.add_argument('--group-size',type=int,choices=[3,5],default=5)
    p.add_argument('--trace-steps',type=int,default=10)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    source=Path('runs/pg19-16k/hier-film-g5-mean-query-attention-1epoch')
    c=argparse.Namespace(**json.loads((source/'config.json').read_text()))
    c.group_size=a.group_size
    c.pooling='projected-attention-only' if a.pool=='channel' else 'mean-query-flex'
    torch.set_num_threads(1);torch.manual_seed(c.seed)
    name,m=next(iter(models(c,torch.device('cuda')).items()))
    state=torch.load(source/'weights.pt',map_location='cuda',weights_only=True)[name]
    if a.pool=='channel':
        state={k:v for k,v in state.items() if not k.startswith('pooling.0.')}
        original=torch.load('runs/pg19-16k/hier-film-g5-p05-conf0-1epoch/weights.pt',map_location='cuda',weights_only=True)[name]
        state.update({k:v for k,v in original.items() if k.startswith('pooling.0.')})
    m.load_state_dict(state);m.train();del state
    graph=runtime(m,c);optimizer=make_optimizer(m,0.,c.gate_lr_multiplier,weight_decay=c.weight_decay)
    data=open_bytes(c.data,'train');valid=list(book_windows(c.data,'train',len(data),c.length,drop_tails=True))
    order=np.random.default_rng(c.seed).permutation(valid);loader=PinnedWindowLoader(data,c.batch_size,c.length,'cuda')
    torch.manual_seed(3344)
    phase='warmup';tracing=False;stepnum=0;slots=collections.Counter();misses=collections.Counter();unique=[]
    def tagged(fn,label):
        @functools.wraps(fn)
        def wrapped(*args,**kw):
            if tracing:
                with torch.profiler.record_function(label):return fn(*args,**kw)
            return fn(*args,**kw)
        return wrapped
    class Region:
        def __init__(self,value,label):self.value,self.label=value,label
        def __getattr__(self,key):return getattr(self.value,key)
        def __call__(self,*args,**kw):
            if self.label=='region/selected' and phase=='measured':
                slot=m.coarse_slots(kw['emission_count'],c.length,c.coarse_bucket_size)
                hits=self.value.hits
                result=tagged(self.value,self.label)(*args,**kw)
                slots[slot]+=1;misses[slot]+=int(self.value.hits==hits)
                return result
            return tagged(self.value,self.label)(*args,**kw)
    for key in ('encode','prepare_pool'):setattr(graph,key,tagged(getattr(graph,key),'region/'+key))
    for key in ('selected','reward','result','layout','routing'):
        value=getattr(graph,key,None)
        if value is not None:setattr(graph,key,Region(value,'region/'+key))
    def step():
        nonlocal stepnum
        offset=(25600+stepnum)*c.batch_size;starts=order[offset:offset+c.batch_size].tolist();stepnum+=1
        tokens=tagged(loader.load,'input')(starts)
        tagged(optimizer.zero_grad,'zero_grad')(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):r=tagged(m,'forward')(tokens,c.group_size,stage_backbone=graph)
        tagged(r['loss'].backward,'backward')();tagged(optimizer.step,'optimizer')()
        loss=r['byte_loss'].detach()
        if phase=='measured':unique.append(r['unique_routes'])
        del r;graph.step_boundary();loader.mark_consumed()
        return loss
    began=time.perf_counter()
    for _ in range(320):last=step()
    torch.cuda.synchronize();warm=time.perf_counter()-began
    before=copy.deepcopy(graph.stats());sampler=NvmlSampler(interval=.05);sampler.start()
    phase='measured';torch.cuda.reset_peak_memory_stats();events=[];began=time.perf_counter()
    for _ in range(500):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();last=step();end.record();events.append((start,end))
    torch.cuda.synchronize();ended=time.perf_counter();sampler.close()
    timings=[s.elapsed_time(e) for s,e in events];after=copy.deepcopy(graph.stats())
    selected=graph.selected.value
    captures=[k[1] for k in selected.graphs]
    report=dict(pool=a.pool,config=vars(c),warmup_steps=320,measured_steps=500,warmup_seconds=warm,
        mean_ms=(ended-began)*2,median_ms=statistics.median(timings),p95_ms=float(np.quantile(timings,.95)),
        gpu_utilization=window_average(sampler.samples,began,ended),peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,replay_before=before,replay_after=after,
        selected_capacities=captures,selected_requests=dict(slots),selected_misses=dict(misses),
        mean_unique_routes_per_window=sum(unique)/len(unique)/c.batch_size,
        last_nll=float(last),controls=f'B16x16384/G{c.group_size}. Fixed matched non-pooling weights from step37000 checkpoint; original trained channel pool versus optimized Flex mean-query weights. LR0 AdamW executes without fitting. Same real training windows and RNG; on-policy masks match. Input/copy included, logging/checkpoint writes excluded. NLL is not a quality comparison after swapping pooling.')
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if a.trace_steps:
        phase='trace';tracing=True
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
            for _ in range(a.trace_steps):step()
        prof.export_chrome_trace(str(out/'trace.json'))
        ev=prof.key_averages()
        (out/'cpu.txt').write_text(ev.table(sort_by='self_cpu_time_total',row_limit=45))
        (out/'gpu.txt').write_text(ev.table(sort_by='self_device_time_total',row_limit=45))
        # CPU and GPU annotations may have identical names in key_averages.
        # Sum CPU fields rather than overwriting them with the GPU-only record.
        regions={}
        for value in ev:
            if value.key.startswith('region/') or value.key in ('input','forward','backward','optimizer','zero_grad'):
                row=regions.setdefault(value.key,dict(cpu_ms_per_step=0.,self_cpu_ms_per_step=0.))
                row['cpu_ms_per_step']+=value.cpu_time_total/(1000*a.trace_steps)
                row['self_cpu_ms_per_step']+=value.self_cpu_time_total/(1000*a.trace_steps)
        report['regions']=regions
    report['status']='complete';(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('config','replay_before','replay_after')}),flush=True)
    graph.clear();loader.close()


if __name__=='__main__':main()
