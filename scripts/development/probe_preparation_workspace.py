"""Standalone GPU discriminators. One mode per fresh process; never auto-launch.

No CUDA work occurs on import. Defaults preserve production B16/T16384/D128.
Examples (run only after confirming the GPU is available):
  python -m scripts.development.probe_preparation_workspace --kind workspace --stream same --retire reset
  python -m scripts.development.probe_preparation_workspace --kind preparation --compiled --capture --churn 2
Matrix: preparation with/without each of --compiled and --capture.
Compare churn 0 against churn 2; use --stream distinct as a separate control.
This explicitly captures forward/backward using the same pool/stream, rather
than reproducing the project's scheduler. It tests a narrower mechanism.
"""
import argparse
import gc
import json
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', choices=['workspace','preparation'], required=True)
    p.add_argument('--stream', choices=['same','distinct'], default='same')
    p.add_argument('--retire', choices=['retain','reset','collect'], default='collect')
    p.add_argument('--compiled', action='store_true')
    p.add_argument('--capture', action='store_true')
    p.add_argument('--churn', type=int, default=0)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--length', type=int, default=16384)
    p.add_argument('--width', type=int, default=128)
    a = p.parse_args()
    def emit(event, **fields):
        print(json.dumps(dict(event=event,**fields)),flush=True)
    torch.manual_seed(23624)
    torch.set_num_threads(1)
    stream = torch.cuda.Stream()
    other = stream
    if a.stream == 'distinct':
        for _ in range(64):
            other = torch.cuda.Stream()
            if other.cuda_stream != stream.cuda_stream:
                break
        assert other.cuda_stream != stream.cuda_stream
    emit('streams',training=stream.cuda_stream,churn=other.cuda_stream,config=vars(a))
    retained = []
    rows = a.batch*a.length
    x = torch.randn(rows,a.width,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    w = torch.randn(a.width,a.width,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    if a.kind == 'preparation':
        from model.pooling import MeanQueryAttentionPool
        h=x.detach().float().reshape(a.batch,1,a.length,a.width).requires_grad_()
        pooling=MeanQueryAttentionPool(a.width,heads=1).cuda()
        pooling.compile_preparation=a.compiled
        with torch.no_grad():
            pooling.key.weight.copy_(w.float())
            pooling.value.weight.copy_(w.float())
        inputs=(h,pooling.kv_norm.weight,pooling.key.weight,pooling.value.weight)
        def forward():return pooling.prepare(h)
    else:
        inputs=(x,w)
        def forward():return (x@w,)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        outputs=forward()
        cotangents=tuple(torch.ones_like(o)/o.numel() for o in outputs)
        reference=tuple(v.detach().clone() for v in torch.autograd.grad(outputs,inputs,cotangents))
        del outputs
    torch.cuda.synchronize()
    captured = a.capture or a.kind=='workspace'
    if captured:
        pool=torch.cuda.graph_pool_handle();fg=torch.cuda.CUDAGraph();bg=torch.cuda.CUDAGraph()
        with torch.cuda.graph(fg,stream=stream,pool=pool),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            outputs=forward()
        with torch.cuda.graph(bg,stream=stream,pool=pool),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            gradients=torch.autograd.grad(outputs,inputs,cotangents)
    def churn():
        left=torch.zeros_like(x);right=torch.zeros_like(w)
        other.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(other):
            unused=left@right
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=other):out=left@right
            graph.replay()
        torch.cuda.synchronize()
        emit('retirement_begin',mode=a.retire,stream=other.cuda_stream)
        if a.retire=='retain':retained.append((graph,left,right,out,unused))
        elif a.retire=='reset':graph.reset();retained.append((graph,left,right,out,unused))
        else:
            del graph,left,right,out,unused
            gc.collect();torch.cuda.empty_cache()
        emit('retirement_end')
    for iteration in range(a.repeat):
        for _ in range(a.churn if a.kind=='preparation' else max(2,a.churn)):churn()
        emit('forward_begin',iteration=iteration)
        if captured:
            fg.replay();torch.cuda.synchronize();emit('forward_complete')
            emit('backward_begin');bg.replay();torch.cuda.synchronize()
        else:
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):outputs=forward()
            torch.cuda.synchronize();emit('forward_complete');emit('backward_begin')
            gradients=torch.autograd.grad(outputs,inputs,cotangents);torch.cuda.synchronize()
        errors=[]
        for actual,expected in zip(gradients,reference):
            errors.append(float((actual.float()-expected.float()).norm()/(expected.float().norm()+1e-12)))
            torch.testing.assert_close(actual,expected,rtol=.02,atol=2e-5)
        emit('backward_complete',relative_l2=errors)
    emit('passed')


if __name__ == '__main__':
    main()
