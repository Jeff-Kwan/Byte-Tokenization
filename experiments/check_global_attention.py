"""Compile/replay compatibility checks for the experimental coarse SDPA mixer."""
import argparse,copy,json,time
from pathlib import Path
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from experiments.benchmark_global_attention import block
from experiments.region_graph import capture_region,attention_resources


def hierarchy_check(swa_control=False):
    from experiments.hierarchy_readiness import config,runtime
    from experiments.experiment import models,make_optimizer
    c=config();c.batch_size=2;c.length=256;c.coarse_bucket_size=128
    c.compile=False
    c.coarse_mixer='swa' if swa_control else 'global-rope'
    model=next(iter(models(c,torch.device('cuda')).values()))
    reference=copy.deepcopy(model)
    from model.global_attention import GlobalAttention
    for module in reference.modules():
        if isinstance(module,GlobalAttention):module.use_compile=False
    # Compiled bound methods must be created after copying: deepcopy otherwise
    # retains the original byte-objective closure and directs control gradients
    # to the candidate readout instead of the reference readout.
    for owner in (model,reference):owner.compile_byte_objective()
    graph=runtime(model,c)
    opts=[make_optimizer(m,c.lr,c.gate_lr_multiplier,c.tokenizer_lr_multiplier,weight_decay=c.weight_decay) for m in (model,reference)]
    rows=[]
    for probability in [.25]*8+[.75]*8+[1.]*4+[0.]*2+[.25]*4:
        tokens=torch.randint(0,256,(2,256),device='cuda')
        actions=(torch.rand(2,5,256,device='cuda')<probability,)
        for opt in opts:opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a=model(tokens,5,actions=actions,stage_backbone=graph)
            b=reference(tokens,5,actions=actions)
        torch.testing.assert_close(a['loss'],b['loss'],atol=.04,rtol=.04)
        a['loss'].backward();b['loss'].backward()
        ga=[];gb=[]
        for (name,u),(_,v) in zip(model.named_parameters(),reference.named_parameters()):
            assert (u.grad is None)==(v.grad is None), (len(rows)+1,probability,name,u.grad is None,v.grad is None, None if u.grad is None else float(u.grad.abs().max()), None if v.grad is None else float(v.grad.abs().max()))
            if u.grad is not None:ga.append(u.grad.flatten());gb.append(v.grad.flatten())
        ga,gb=torch.cat(ga),torch.cat(gb)
        error=float((ga-gb).norm()/gb.norm().clamp_min(1e-12))
        assert error<.12,error
        for opt in opts:opt.step()
        graph.step_boundary()
        rows.append(dict(emission=probability,loss_abs_error=float((a['loss']-b['loss']).detach().abs()),gradient_relative_error=error))
    return dict(status='passed',batch=2,length=256,group=5,precision='BF16',steps=rows,cache_stats=graph.stats(),
                caveat='Functional adapter test, not full-PG19 model capacity or runtime.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--hierarchy-only',action='store_true');p.add_argument('--swa-control',action='store_true');a=p.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.manual_seed(81)
    result=dict(torch=torch.__version__,status='running',cases=[])
    try:
        for kind in (() if a.hierarchy_only else ('sdpa-none','sdpa-rope')):
            model=block(kind,64,2).cuda();reference=copy.deepcopy(model)
            for layer in reference:layer.attention.use_compile=False
            count=[]
            from torch._dynamo.backends.registry import lookup_backend
            inductor=lookup_backend('inductor')
            def backend(gm,inputs):count.append(str(gm.graph));return inductor(gm,inputs)
            compiled=torch.compile(model,fullgraph=True,dynamic=True,backend=backend)
            optimizers=[torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.1) for m in (model,reference)]
            graphs={};rows=[]
            # Revisit old captured shapes after replacing RoPE buffers; both modes.
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for batch,length,grad in [(2,128,True),(2,256,True),(2,512,True),(2,1024,True),(2,128,True),
                                          (8,256,False),(8,512,False),(8,128,False),(1,257,False),(2,256,True)]:
                    for m in (model,reference):attention_resources([m],length,torch.device('cuda:0'))
                    x=torch.randn(batch,length,64,device='cuda',requires_grad=grad)
                    before=len(count)
                    if grad:
                        if length not in graphs:
                            resources=attention_resources([model],length,x.device)
                            graphs[length]=(capture_region(compiled,(x,)),resources)
                        for opt in optimizers:opt.zero_grad(set_to_none=True)
                        xr=x.detach().clone().requires_grad_()
                        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                            y=graphs[length][0](x);ref=reference(xr)
                        torch.testing.assert_close(y,ref,atol=.04,rtol=.04)
                        y.float().square().mean().backward();ref.float().square().mean().backward()
                        torch.testing.assert_close(x.grad,xr.grad,atol=2e-5,rtol=.08)
                        grad_error=max((u.grad-v.grad).abs().max().item() for u,v in zip(model.parameters(),reference.parameters()))
                        assert grad_error<.005,grad_error
                        for opt in optimizers:opt.step()
                        weights=torch.cat([(u-v).detach().flatten() for u,v in zip(model.parameters(),reference.parameters())])
                        relative=weights.norm()/torch.cat([v.detach().flatten() for v in reference.parameters()]).norm()
                        assert relative<.005,relative
                        moment_error=max((optimizers[0].state[u]['exp_avg']-optimizers[1].state[v]['exp_avg']).abs().max().item() for u,v in zip(model.parameters(),reference.parameters()))
                    else:
                        # Each reward graph is captured at its actual static shape.
                        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(stream),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                            for _ in range(2):compiled(x)
                        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
                        graph=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph),torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):y=compiled(x)
                        graph.replay();torch.cuda.synchronize()
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):ref=model(x)
                        torch.testing.assert_close(y,ref,atol=.04,rtol=.04)
                        grad_error=moment_error=relative=None
                        del graph
                    rows.append(dict(batch=batch,length=length,grad=grad,new_compilations=len(count)-before,
                                     output_abs_error=(y-ref).abs().max().item(),gradient_abs_error=grad_error,
                                     parameter_relative_error=float(relative) if relative is not None else None,moment_abs_error=moment_error))
            result['cases'].append(dict(kind=kind,compilations=len(count),retained_train_graphs=len(graphs),steps=rows))
            del graphs,model,reference,compiled,optimizers,y,ref,x
            import gc;gc.collect();torch.cuda.empty_cache()
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            result['hierarchy']=hierarchy_check(a.swa_control)
        result['status']='passed'
    except Exception as e:
        result.update(status='failed',error=repr(e))
        import traceback;traceback.print_exc()
    (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    if result['status']!='passed':raise SystemExit(1)


if __name__=='__main__':main()
