"""Matched G5 pooling: frozen Flex reference, optimized tiles and channel control."""
import argparse,json,time
from pathlib import Path
import torch
from experiments.benchmark_pool_pair import FastPool
from experiments.reference_flex_pool import CurrentFlexPool
from experiments.region_graph import capture_region
from model.pooling import ProjectedAttentionOnlyPool,FlexMeanQueryAttentionPool


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='runs/pg19-16k/flex-pool-optimized');p.add_argument('--cases',nargs='+');p.add_argument('--resume',action='store_true');a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=a.resume)
    torch.set_num_threads(1);torch.manual_seed(22)
    h=torch.randn(16,1,16384,32,device='cuda',requires_grad=True)
    from model.routed import interval_offsets
    masks=torch.rand(16,5,16384,device='cuda')<.2
    count=int(masks.sum(-1).max());ends=interval_offsets(masks,count)
    selected=ends[:,:1].contiguous();other=ends[:,1:].reshape(64,1,-1).contiguous()
    reference=CurrentFlexPool(32,64,2);weights=reference.state_dict()
    specs=[('channel',None),('current_flex',None),('optimized_128',(128,128)),('optimized_64',(64,64)),('optimized_32x64',(32,64)),('optimized_32',(32,32))]
    allresults=json.loads((root/'report.json').read_text())['results'] if a.resume else {}
    for name,tile in specs:
        if a.cases and name not in a.cases:continue
        pool=ProjectedAttentionOnlyPool(32,64) if name=='channel' else CurrentFlexPool(32,64,2) if name=='current_flex' else FlexMeanQueryAttentionPool(32,64,2,tile=tile)
        if name!='channel':pool.load_state_dict(weights)
        module=FastPool(pool.cuda());began=time.perf_counter()
        replay=capture_region(module,(h,selected,other))
        def step():
            module.zero_grad(set_to_none=True);h.grad=None
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):loss=replay(h,selected,other)
            loss.backward()
        for _ in range(10):step()
        torch.cuda.synchronize();cold=time.perf_counter()-began
        times=[]
        for _ in range(3):
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
            for _ in range(100):step()
            end.record();end.synchronize();times.append(start.elapsed_time(end)/100)
        allresults[name]=dict(round_ms=times,mean_ms=sum(times)/3,cold_seconds=cold,tile=tile)
        (root/'report.json').write_text(json.dumps(dict(results=allresults,batch=16,length=16384,group=5,emission=.2,patch_slots=count,controls='Identical inputs, masks and mean-query weights; shared preparation + B16 selected forward/backward + B64 reward no-grad. CUDA replay. 3x100 warmed calls. No training.'),indent=2)+'\n')
        print(name,allresults[name],flush=True)
        # Retain training graph callables until process exit, avoiding lifetime hazards.
        retained.append((module,replay))


retained=[]
if __name__=='__main__':main()
