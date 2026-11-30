"""Matched full byte-NTP/AdamW steps for mixed-width and original PG19 baselines."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',choices=['mixed','4','6'])
    p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.layout is None:
        rows=[]
        for layout in ['mixed','4','6']:
            with (out/(layout+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-u','-m','experiments.benchmark_baseline_layouts','--layout',layout,'--output',str(out)],stdout=log,stderr=subprocess.STDOUT,check=True)
            rows.append(json.loads((out/(layout+'.json')).read_text()))
        (out/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(rows,indent=2));return
    import numpy as np
    import torch
    from experiments.experiment import models,make_optimizer,open_bytes,book_windows,windows
    from torch import nn
    from model.local_attention import LocalAttention
    torch.set_num_threads(1);torch.manual_seed(5678)
    c=json.loads(Path('runs/pg19-t8/baseline-6-g5-t4-2epoch/config.json').read_text())
    c.update(layers_per_scale=[[4 if a.layout=='mixed' else int(a.layout)]],
             layer_widths=[32,64,64,32] if a.layout=='mixed' else None,
             attention_window=512 if a.layout=='mixed' else 128,
             compile=False,fused_regions=False,cuda_graph_backbone=False,cuda_graph_forward=False,pinned_input=False,width=64,head_dim=32,
             batch_size=8,length=32768,group_size=1)
    (out/(a.layout+'-config.json')).write_text(json.dumps(c,indent=2)+'\n')
    r=dict(layout=a.layout,config=c,batch=8,length=32768,warmup_steps=20,measured_steps=100,
           torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),status='running',
           optimizer_lr=0.,whole_model_compile=True,fullgraph=True,dynamic=False,autocast='bfloat16',cpu_threads=1,frozen_weights=True)
    compiled=None
    try:
        name,model=next(iter(models(argparse.Namespace(**c),torch.device('cuda')).items()));model.train()
        r['parameters']=sum(p.numel() for p in model.parameters())
        stream=open_bytes(c['data'],'train');starts=list(book_windows(c['data'],'train',len(stream),32768,drop_tails=True))
        starts=np.random.default_rng(5678).choice(starts,8,replace=False).tolist();r['starts']=starts
        tokens=windows(stream,starts,32768,torch.device('cuda'))
        optimizer=make_optimizer(model,0.,1.)
        for module in model.modules():
            if isinstance(module,LocalAttention):module.prepare(32768,tokens.device)
        class ByteLoss(nn.Module):
            def __init__(self,model):super().__init__();self.model=model
            def forward(self,tokens):return self.model(tokens,1)['loss']
        compiled=torch.compile(ByteLoss(model),fullgraph=True,dynamic=False)
        r['execution']='whole baseline + byte CE compiled fullgraph=True,dynamic=False; eager AdamW; no manual CUDA replay'

        def step():
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=compiled(tokens)
            loss.backward();optimizer.step()
            return loss.detach()
        began=time.perf_counter()
        for _ in range(20):loss=step()
        torch.cuda.synchronize();r['setup_warmup_seconds']=time.perf_counter()-began
        torch.cuda.reset_peak_memory_stats()
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(100)]
        began=time.perf_counter()
        for start,end in events:start.record();loss=step();end.record()
        torch.cuda.synchronize();r['mean_wall_ms']=(time.perf_counter()-began)*10
        ms=[s.elapsed_time(e) for s,e in events]
        r.update(status='ok',mean_stream_ms=statistics.mean(ms),median_stream_ms=statistics.median(ms),p95_stream_ms=sorted(ms)[94],
                 peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                 byte_nll=float(loss))
    except Exception as error:
        r.update(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'error',error=repr(error))
    (out/(a.layout+'.json')).write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r),flush=True)



if __name__=='__main__':main()
