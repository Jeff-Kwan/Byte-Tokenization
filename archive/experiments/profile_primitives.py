"""Isolated forward/backward speed and memory comparison of sequence primitives."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch
from torch import nn
from model.causal_conv import CausalConv1d, CausalConvBlock
from model.local_attention import LocalAttention


class GDNMixer(nn.Module):
    def __init__(self):
        super().__init__()
        from model.gdn import make_scale
        self.mixer = make_scale(64, 32, 1, continuous=True).layers[0].attn

    def forward(self, x):
        return self.mixer(x)[0]


def construct(name):
    if name == 'conv_dense_k5': return CausalConv1d(64, 5)
    if name == 'conv_depthwise_block_k5': return CausalConvBlock(64, 5)
    if name == 'conv_depthwise_compiled_k5': return torch.compile(CausalConvBlock(64, 5), fullgraph=True, dynamic=False)
    if name == 'gdn_mixer': return GDNMixer()
    if name.startswith('local_w'):
        parts = name[7:].split('_')
        return LocalAttention(64, 2, int(parts[0]), parts[1] if len(parts) > 1 else 'none')
    raise ValueError(name)


def measure(name, batch, length):
    torch.manual_seed(1234)
    model = construct(name).cuda().train()
    x = torch.randn(batch, length, 64, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    def step(call):
        model.zero_grad(set_to_none=True); x.grad = None
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            y = call(x)
        y.backward(dy)
    start = time.perf_counter()
    for _ in range(4): step(model)
    torch.cuda.synchronize()
    assert x.grad.isfinite().all()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    warm_seconds = time.perf_counter()-start
    result = dict(primitive=name, batch=batch, length=length, width=64, dtype='bfloat16 activations / float32 parameters',parameters=sum(p.numel() for p in model.parameters()),warmup_seconds=warm_seconds,torch=torch.__version__,gpu=torch.cuda.get_device_name())
    # Ordinary dispatch includes host/autograd overhead; time it separately.
    model.zero_grad(set_to_none=True); x.grad = None
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(40):
        torch.cuda.synchronize();begin=time.perf_counter();step(model);torch.cuda.synchronize()
        times.append((time.perf_counter()-begin)*1000)
    result['eager_dispatch']=dict(wall_ms=float(np.median(times)),p10_ms=float(np.quantile(times,.1)),p90_ms=float(np.quantile(times,.9)),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    reference = [x.grad.clone(), *[p.grad.clone() for p in model.parameters()]]
    model.zero_grad(set_to_none=True);x.grad=None
    # Capture all kernels, including parameter/input gradient computation, once.
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):step(model)
    torch.cuda.current_stream().wait_stream(stream)
    model.zero_grad(set_to_none=True);x.grad=None
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):y=model(x)
        y.backward(dy)
    for _ in range(3):graph.replay()
    torch.cuda.synchronize()
    for a,b in zip([x.grad,*[p.grad for p in model.parameters()]],reference):
        torch.testing.assert_close(a,b,rtol=.02,atol=.02)
    del reference
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    times=[]
    # Amortize host event/synchronization overhead over repeated full-step replays.
    for _ in range(20):
        a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(20):graph.replay()
        b.record();b.synchronize();times.append(a.elapsed_time(b)/20)
    result['cuda_graph_replay']=dict(gpu_ms=float(np.median(times)),p10_ms=float(np.quantile(times,.1)),p90_ms=float(np.quantile(times,.9)),peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    if name=='gdn_mixer':result['gdn']=dict(heads=model.mixer.num_heads,key_head_dim=model.mixer.head_k_dim,value_head_dim=model.mixer.head_v_dim,expand_v=model.mixer.expand_v,short_conv=model.mixer.conv_size)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--primitive');p.add_argument('--batch',type=int);p.add_argument('--length',type=int)
    p.add_argument('--output',default='runs/profile-primitives')
    args=p.parse_args();out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    if args.primitive:
        try: result=measure(args.primitive,args.batch,args.length)
        except torch.OutOfMemoryError as e: result=dict(primitive=args.primitive,batch=args.batch,length=args.length,error=str(e),status='OOM')
        (out/f'{args.primitive}-b{args.batch}-t{args.length}.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
        return
    for batch,length in [(32,2048),(8,32768)]:
        for name in ['conv_dense_k5','conv_depthwise_block_k5','conv_depthwise_compiled_k5','local_w32','local_w64','local_w128','gdn_mixer']:
            print('START',name,batch,length,flush=True)
            r=subprocess.run([sys.executable,'-u','-m','experiments.profile_primitives','--primitive',name,'--batch',str(batch),'--length',str(length),'--output',str(out)],capture_output=True,text=True)
            (out/f'{name}-b{batch}-t{length}.log').write_text(r.stdout+r.stderr)
            if r.returncode:print('FAILED',name,r.stderr[-2000:],flush=True)
            else: print(r.stdout.splitlines()[-1],flush=True)

if __name__=='__main__':main()
