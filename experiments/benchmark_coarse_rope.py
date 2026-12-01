"""Paired reward-stack replay timings; alternate order to limit clock drift."""
import argparse,json,statistics
from pathlib import Path
import torch
from experiments.benchmark_global_attention import block
from model.fused_regions import enable_fused_regions
from experiments.region_graph import attention_resources
from torch.nn.attention import sdpa_kernel,SDPBackend


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(5678)
    x=torch.randn(64,4096,64,device='cuda');entries=[]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for kind in ('sdpa-none','sdpa-rope'):
            model=enable_fused_regions(block(kind,64,2).cuda())
            resources=attention_resources([model],4096,x.device)
            def body():
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):return model(x)
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):body()
            torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):output=body()
            entries.append((graph,output,model,resources))
        for _ in range(20):
            for graph,*_ in entries:graph.replay()
        torch.cuda.synchronize()
        events=[[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(500)] for _ in entries]
        for step in range(500):
            for index in ((0,1) if step%2==0 else (1,0)):
                start,end=events[index][step];start.record();entries[index][0].replay();end.record()
        torch.cuda.synchronize()
        times=[[s.elapsed_time(e) for s,e in row] for row in events]
        result=dict(batch=64,length=4096,width=64,depth=2,heads=2,steps=500,warmup=20,
                    mode='no-grad forward only; regional compilation and replay; paired AB/BA',
                    none_mean_ms=statistics.mean(times[0]),rope_mean_ms=statistics.mean(times[1]),
                    none_median_ms=statistics.median(times[0]),rope_median_ms=statistics.median(times[1]))
        result['overhead_percent']=100*(result['rope_mean_ms']/result['none_mean_ms']-1)
        Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
