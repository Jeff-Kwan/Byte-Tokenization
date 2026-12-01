"""Matched-mask PG19 training-step profile isolating pooling and selected replay."""
import argparse,functools,json,time
from pathlib import Path
import numpy as np
import torch
from experiments.experiment import models,make_optimizer,open_bytes,book_windows,windows
from experiments.hierarchy_readiness import runtime
from model.pooling import ProjectedAttentionOnlyPool


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pool',choices=['new','original'],required=True)
    p.add_argument('--selected',choices=['hot','fallback'],required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    run=Path('runs/pg19-16k/hier-film-g5-mean-query-attention-1epoch')
    c=argparse.Namespace(**json.loads((run/'config.json').read_text()))
    torch.set_num_threads(1);torch.manual_seed(c.seed)
    name,m=next(iter(models(c,torch.device('cuda')).items()))
    m.load_state_dict(torch.load(run/'weights.pt',map_location='cuda',weights_only=True)[name]);m.train()
    if a.pool=='original':
        pool=ProjectedAttentionOnlyPool(c.width,c.coarse_width).cuda()
        original=Path('runs/pg19-16k/hier-film-g5-p05-conf0-1epoch/weights.pt')
        state=torch.load(original,map_location='cuda',weights_only=True)[name]
        pool.load_state_dict({k[len('pooling.0.'):]:v for k,v in state.items() if k.startswith('pooling.0.')})
        m.pooling[0]=pool
    graph=runtime(m,c)
    if a.selected=='fallback':graph.selected.max_shapes=0
    optimizer=make_optimizer(m,0.,c.gate_lr_multiplier,weight_decay=c.weight_decay)
    data=open_bytes(c.data,'train');valid=list(book_windows(c.data,'train',len(data),c.length,drop_tails=True))
    order=np.random.default_rng(c.seed).permutation(valid)
    starts=order[25600*c.batch_size:25601*c.batch_size].tolist()
    tokens=windows(data,starts,c.length,torch.device('cuda'))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        h=m.stages[0](m.embedding(tokens))[:,None]
        prob=m.policy_probability(m.gates[0](h).squeeze(-1).float()).expand(-1,c.group_size,-1)
        gen=torch.Generator(device='cuda').manual_seed(3344)
        mask=torch.rand(prob.shape,device='cuda',generator=gen)<prob
    del h,prob
    tracing=False
    def tagged(fn,label):
        @functools.wraps(fn)
        def wrapped(*args,**kwargs):
            if tracing:
                with torch.profiler.record_function(label):return fn(*args,**kwargs)
            return fn(*args,**kwargs)
        return wrapped
    class Region:
        def __init__(self,value,label):self.value,self.label=value,label
        def __getattr__(self,key):return getattr(self.value,key)
        def __call__(self,*args,**kwargs):return tagged(self.value,self.label)(*args,**kwargs)
    for key in ('encode','prepare_pool'):
        setattr(graph,key,tagged(getattr(graph,key),'region/'+key))
    for key in ('selected','reward','result','layout','routing'):
        v=getattr(graph,key,None)
        if v is not None:setattr(graph,key,Region(v,'region/'+key))
    def step():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):r=m(tokens,c.group_size,actions=(mask,),stage_backbone=graph)
        r['loss'].backward();optimizer.step()
        value=r['byte_loss'].detach();del r
        graph.step_boundary();return value
    for _ in range(12):step()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    before=graph.stats();began=time.perf_counter()
    for _ in range(50):last=step()
    torch.cuda.synchronize();mean=(time.perf_counter()-began)*1000/50
    tracing=True
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as prof:
        for _ in range(5):step()
    prof.export_chrome_trace(str(out/'trace.json'))
    events=prof.key_averages()
    (out/'cpu.txt').write_text(events.table(sort_by='self_cpu_time_total',row_limit=45))
    (out/'gpu.txt').write_text(events.table(sort_by='self_device_time_total',row_limit=45))
    regions={v.key:dict(cpu_ms_per_step=v.cpu_time_total/5000,self_cpu_ms_per_step=v.self_cpu_time_total/5000) for v in events if v.key.startswith('region/')}
    r=dict(pool=a.pool,selected=a.selected,batch=c.batch_size,length=c.length,group=c.group_size,
           mean_ms=mean,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
           regions=regions,replay_before=before,replay_after=graph.stats(),starts=starts,
           emission=float(mask.float().mean()),max_emissions=int(mask.sum(-1).max()),byte_nll=float(last),
           controls='Final new checkpoint; fixed real training batch, identical masks and other weights. Original pool weights swapped for timing only. LR0 AdamW still executes; no IO/log/checkpoint overhead timed.')
    (out/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)
    graph.clear()


if __name__=='__main__':main()
