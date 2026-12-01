"""Isolated native/compiled pool preparation and backward under CUDA replay.

Fixed B16/T16384/D256/H4. Synthetic fixed input and output cotangents; no
training or optimizer. Includes gradient-buffer zeroing in both cases. This
measures a candidate, not full-step speed or optimizer equivalence.
"""
import argparse,json,time,statistics,gc
from pathlib import Path
import torch
from model.pooling import FlexMeanQueryAttentionPool

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(5678)
    x=torch.randn(16,1,16384,256,device='cuda',requires_grad=True)
    pool=FlexMeanQueryAttentionPool(256,256,4).cuda()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        sample=pool.prepare(x)
    grads=tuple(torch.randn_like(v) for v in sample)
    del sample
    results={};reference=None
    stream=torch.cuda.Stream()
    for mode in ['native','compiled']:
        fn=pool.prepare if mode=='native' else torch.compile(pool.prepare,fullgraph=True,dynamic=True)
        def body():
            pool.zero_grad(set_to_none=False)
            if x.grad is not None:x.grad.zero_()
            with torch.autocast('cuda',dtype=torch.bfloat16):outputs=fn(x)
            torch.autograd.backward(outputs,grads)
            return outputs
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):out=body()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):out=body()
        for _ in range(20):graph.replay()
        torch.cuda.synchronize()
        ticks=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(100)]
        begin=time.perf_counter()
        for a,b in ticks:a.record();graph.replay();b.record()
        torch.cuda.synchronize()
        row=dict(mean_ms=(time.perf_counter()-begin)*10,median_ms=statistics.median(a.elapsed_time(b) for a,b in ticks))
        tensors=dict(outputs0=out[0],outputs1=out[1],outputs2=out[2],input_grad=x.grad,
                     **{n:p.grad for n,p in pool.named_parameters() if p.grad is not None})
        if reference is None:reference={k:v.detach().cpu() for k,v in tensors.items()}
        else:
            row['differences']={}
            for k,v in tensors.items():
                a=v.detach().cpu().float();b=reference[k].float();diff=a-b
                row['differences'][k]=dict(max_abs=float(diff.abs().max()),relative_l2=float(diff.norm()/b.norm().clamp_min(1e-30)),finite=bool(torch.isfinite(a).all()))
        results[mode]=row
        print(mode,json.dumps(row),flush=True)
        del graph,out,tensors,fn
        gc.collect();torch.cuda.empty_cache()
    output.write_text(json.dumps(results,indent=2)+'\n')


if __name__ == "__main__":
    main()
