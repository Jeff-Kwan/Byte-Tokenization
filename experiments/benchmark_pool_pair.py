"""Matched G5 fast-pooling GPU cost, with a temporary training pause for timing."""
import argparse,json,os,signal,time
from pathlib import Path
import torch
from torch import nn
from model.pooling import MeanQueryAttentionPool,ProjectedAttentionOnlyPool,FlexMeanQueryAttentionPool
from experiments.region_graph import capture_region


class FastPool(nn.Module):
    def __init__(self,pool):super().__init__();self.pool=pool
    def forward(self,h,selected,other):
        prepared=self.pool.prepare(h)
        out=self.pool.forward_prepared(prepared,selected)
        rows=torch.arange(h.size(0),device=h.device).repeat_interleave(4)
        with torch.no_grad():reward=self.pool.forward_prepared(prepared,other,rows=rows)
        return out.float().square().mean()+reward.float().mean().detach()*0


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--training-pid',type=int);parser.add_argument('--flex',action='store_true');a=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(22)
    out=Path('runs/pg19-16k/flex-pool-comparison' if a.flex else 'runs/pg19-16k/mean-query-pool-comparison');out.mkdir(parents=True,exist_ok=True)
    h=torch.randn(16,1,16384,32,device='cuda',requires_grad=True)
    mask=torch.rand(16,5,16384,device='cuda')<.2
    from model.routed import interval_offsets
    count=int(mask.sum(-1).max());ends=interval_offsets(mask,count)
    selected=ends[:,:1].contiguous();other=ends[:,1:].reshape(64,1,-1).contiguous()
    cases=[]
    pools=[('channel',ProjectedAttentionOnlyPool(32,64)),('mean_query',MeanQueryAttentionPool(32,64,2))]
    if a.flex:
        flex=FlexMeanQueryAttentionPool(32,64,2);flex.load_state_dict(pools[-1][1].state_dict())
        pools.append(('flex',flex))
    for name,pool in pools:
        module=FastPool(pool.cuda())
        replay=capture_region(module,(h,selected,other))
        def step(replay=replay,module=module):
            module.zero_grad(set_to_none=True);h.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):loss=replay(h,selected,other)
            loss.backward()
        for _ in range(10):step()
        cases.append((name,module,replay,step))
    torch.cuda.synchronize()
    paused=False;started=time.time();results={}
    try:
        if a.training_pid:
            os.kill(a.training_pid,signal.SIGSTOP);paused=True
            time.sleep(.5) # Let already-submitted training kernels drain.
        for name,module,replay,step in cases:
            values=[]
            for _ in range(3):
                begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                begin.record()
                for _ in range(100):step()
                end.record();end.synchronize();values.append(begin.elapsed_time(end)/100)
            results[name]=dict(round_ms=values,mean_ms=sum(values)/len(values))
    finally:
        if paused:os.kill(a.training_pid,signal.SIGCONT)
    r=dict(results=results,batch=16,length=16384,group=5,width=32,coarse_width=64,heads=2,
           emission=float(mask.float().mean()),patch_slots=count,measurement_seconds=time.time()-started,training_paused=paused,
           pause_seconds=(time.time()-started) if paused else 0.,
           controls='Identical predefined independent 20% masks; shared preparation, B16 selected pooling+backward and B64 reward no-grad. No backbone/loss/optimizer. CUDA replay, BF16 projections, FP32 pooled outputs. Three rounds of100 warmed steps. ' + ('Training paused only during timing.' if paused else 'No training was running.'))
    (out/'report.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)


if __name__=='__main__':main()
