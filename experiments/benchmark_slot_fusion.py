"""Synthetic fusion-only comparison, with fixed masks and warmed CUDA replay."""
from execution import memory_metrics

import argparse,json,time,statistics
from pathlib import Path
import torch
from model.slot_fusion import SlotCrossAttentionFusion
from experiments.region_graph import capture_region


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('backend',choices=['flex','direct','film','concat']);p.add_argument('--output',required=True);a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
 torch.set_num_threads(1);torch.manual_seed(124)
 results=[]
 for b,grad in [(16,True),(64,False)]:
  if a.backend in ('film','concat'):
   from model.scale_integration import FiLMFusion,SkipFusion
   m=(FiLMFusion(32,64) if a.backend=='film' else SkipFusion(32,64)).cuda()
   if a.backend=='film':m.use_compile=True
  else:
   m=SlotCrossAttentionFusion(32,64,heads=1 if a.backend=='direct' else 2,backend='compiled' if a.backend=='direct' else a.backend,direct=a.backend=='direct').cuda()
  fine=torch.randn(b,1,16384,32,device='cuda',requires_grad=grad);coarse=torch.randn(b,1,4096,64,device='cuda',requires_grad=grad)
  mask=torch.rand(b,1,16384,device='cuda')<.2
  torch.cuda.synchronize();setup=time.perf_counter()
  if grad:
   replay=capture_region(m,(fine,coarse,mask))
   def step():
    m.zero_grad(set_to_none=True);fine.grad=None;coarse.grad=None
    with torch.autocast('cuda',dtype=torch.bfloat16):y=replay(fine,coarse,mask)
    y.sum().backward()
  else:
   def body():
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):return m(fine,coarse,mask)
   stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(stream):
    for _ in range(3):body()
   torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
   graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph):y=body()
   def step():graph.replay()
  for _ in range(20):step()
  torch.cuda.synchronize();warm=time.perf_counter()-setup
  memory_metrics.reset_peak_memory_stats();events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(100)]
  start=time.perf_counter()
  for s,e in events:s.record();step();e.record()
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  ms=[s.elapsed_time(e) for s,e in events]
  row=dict(batch=b,grad=grad,length=16384,coarse_capacity=4096,emission=.2,backend=a.backend,steps=100,warmup=20,setup_seconds=warm,mean_wall_ms=elapsed*10,median_stream_ms=statistics.median(ms),mean_stream_ms=statistics.mean(ms),peak_reserved_GiB=memory_metrics.max_memory_reserved()/2**30,peak_allocated_GiB=memory_metrics.max_memory_allocated()/2**30)
  results.append(row);(out/'report.json').write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(row),flush=True)
  # Exit per workload: do not overlap retained autograd graph lifetimes.
  if grad:
   del replay
  else:del graph,y
  del m,fine,coarse,mask
  import gc;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()
