"""Isolated PG19-size output-head forward/backward under CUDA replay."""
from execution import memory_metrics

import argparse,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from model.output_head import compiled_norm_linear_ce


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=32);p.add_argument('--vocab',type=int,default=256)
    p.add_argument('--mode',choices=['separate','combined'],required=True)
    p.add_argument('--return-logits',action='store_true');p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(23)
    x=torch.randn(16,1,16384,a.width,device='cuda',requires_grad=True)
    n=torch.ones(a.width,device='cuda',requires_grad=True)
    w=(torch.randn(a.vocab,a.width,device='cuda')/a.width**.5).requires_grad_()
    y=torch.randint(a.vocab,x.shape[:-1],device='cuda');y[:,:,-1]=-100
    def ce(h,weight):
        scores=F.linear(h,weight)
        loss=F.cross_entropy(scores.flatten(0,2).float(),y.flatten(),reduction='none').reshape_as(y)
        return (scores,loss) if a.return_logits else loss
    old=torch.compile(ce,fullgraph=True,dynamic=True)
    def region(h,norm,weight):
        if a.mode=='combined':return compiled_norm_linear_ce(h,norm,weight,y,1e-5,a.return_logits)
        return old(F.rms_norm(h,(a.width,),norm,1e-5),weight)
    memory_metrics.reset_peak_memory_stats()
    began=time.perf_counter()
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        graph=torch.cuda.make_graphed_callables(region,(x,n,w),num_warmup_iters=3)
        def step():
            for v in (x,n,w):v.grad=None
            value=graph(x,n,w)
            (value[1] if a.return_logits else value).mean().backward()
        for _ in range(20):step()
        torch.cuda.synchronize();cold=time.perf_counter()-began
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(100):step()
        end.record();end.synchronize()
    result=dict(width=a.width,vocab=a.vocab,mode=a.mode,return_logits=a.return_logits,batch=16,length=16384,
                replay_forward_backward_ms=start.elapsed_time(end)/100,cold_seconds=cold,
                peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30,
                peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30)
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
