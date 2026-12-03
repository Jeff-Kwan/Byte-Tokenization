"""Matched fusion controls around native selected work and captured preparation.

One fresh GPU process per fusion/control. Uses prescribed masks, not gate RNG.
Only preparation is replayed; downstream uses the real native compiled path.
Unrelated GEMM graph destruction deliberately targets preparation's actual
capture stream. This is a discriminator, not a reconstruction of training.
"""
import argparse
import json
from pathlib import Path
import gc
import torch
from experiments.preparation_staging_diagnostics import preparation_staging_fences


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fusion',choices=['film','co-modulation','slot-flex'],required=True)
    p.add_argument('--churn',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--config',type=Path,default=Path('configs/pg19-128d-fusion-flex.json'))
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    def emit(event,**fields):print(json.dumps(dict(event=event,**fields)),flush=True)
    torch.set_num_threads(1);torch.manual_seed(23624)
    from experiments.experiment import models
    from experiments.region_graph import PreparationRegion,capture_region
    c=argparse.Namespace(**json.loads(a.config.read_text()));c.scale_integration=a.fusion
    model=next(iter(models(c,'cuda').values())).train()
    torch.manual_seed(7001)
    tokens=torch.randint(256,(16,16384),device='cuda')
    fine=torch.randn(16,1,16384,128,device='cuda',requires_grad=True)
    rows=torch.arange(16,device='cuda')
    masks=(torch.arange(16384,device='cuda')[None,:]%5==0).expand(16,-1).contiguous()
    slots=4096
    emit('model_ready',fusion=a.fusion,churn=a.churn)
    streams=[];original=torch.cuda.CUDAGraph.capture_begin
    def track(graph,*args,**kwargs):
        streams.append(torch.cuda.current_stream())
        return original(graph,*args,**kwargs)
    with preparation_staging_fences(a.output/'preparation.jsonl'):
        torch.cuda.CUDAGraph.capture_begin=track
        try:prepare=capture_region(PreparationRegion(model.pooling[0]),(fine,))
        finally:torch.cuda.CUDAGraph.capture_begin=original
        assert streams and len({s.cuda_stream for s in streams})==1
        stream=streams[0]
        emit('preparation_captured',stream=stream.cuda_stream)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            prepared=prepare(fine)
            _,cost=model._packed_route_objective(tokens,fine,rows,masks,
                lambda i,x:model.stages[i](x),False,slots=slots,prepared=prepared,identity_rows=True)
        torch.cuda.synchronize();emit('selected_forward_complete')
        if a.churn:
            for i in range(2):
                left=torch.zeros(262144,128,device='cuda',dtype=torch.bfloat16)
                right=torch.zeros(128,128,device='cuda',dtype=torch.bfloat16)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    warm=left@right
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):out=left@right
                    graph.replay()
                torch.cuda.synchronize()
                del graph,out,warm,left,right
                gc.collect();torch.cuda.empty_cache()
                emit('churn_complete',iteration=i)
        emit('backward_begin');cost.mean().backward();torch.cuda.synchronize()
        emit('backward_complete',fine_grad_norm=float(fine.grad.norm()))


if __name__=='__main__':main()
