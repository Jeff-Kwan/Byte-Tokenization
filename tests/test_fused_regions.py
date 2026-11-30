import copy
import pytest
import torch
from torch import nn
from model.fused_regions import enable_fused_regions, compiled_mlp_residual
from model.attention_hierarchy import AttentionHierarchy

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA arithmetic fusion')]


def test_enabling_preserves_parameters_checkpoint_and_cpu_behavior():
    model=AttentionHierarchy((1,1),post_depth=1)
    names=dict(model.named_parameters());state=copy.deepcopy(model.state_dict())
    norms=[m for m in model.modules() if isinstance(m,nn.RMSNorm)]
    enable_fused_regions(model)
    assert norms==[m for m in model.modules() if isinstance(m,nn.RMSNorm)]
    assert all(type(m) is nn.RMSNorm for m in norms)
    assert names.keys()==dict(model.named_parameters()).keys()
    assert all(p is dict(model.named_parameters())[n] for n,p in names.items())
    model.load_state_dict(state,strict=True)
    x=torch.randn(2,13,64)
    torch.testing.assert_close(model.stages[0][0].attention_norm(x),nn.functional.rms_norm(x,(64,),names['stages.0.0.attention_norm.weight'],1e-5),atol=0,rtol=0)


@pytest.mark.parametrize('autocast',[False,True])
def test_mlp_gradients_and_adamw_across_lengths(autocast):
    torch.manual_seed(32)
    norm=nn.RMSNorm(64,eps=1e-5).cuda();up=nn.Linear(64,256,bias=False).cuda();down=nn.Linear(256,64,bias=False).cuda()
    ref=nn.ModuleList([norm,up,down]);fast=copy.deepcopy(ref)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (ref,fast)]
    for length in (128,257,64):
        values=torch.randn(2,length,64,device='cuda');dy=torch.randn_like(values)
        inputs=[];outputs=[]
        for m,opt in zip((ref,fast),opts):
            opt.zero_grad(set_to_none=True);x=values.clone().requires_grad_();inputs.append(x)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=autocast):
                y=(x+m[2](nn.functional.silu(m[1](m[0](x)))) if m is ref else
                    compiled_mlp_residual(x,m[0].weight,m[1].weight,m[2].weight,m[0].eps))
            outputs.append(y);y.backward(dy)
        atol,rtol=(.003,.02) if autocast else (2e-5,2e-4)
        torch.testing.assert_close(*outputs,atol=atol,rtol=rtol)
        torch.testing.assert_close(inputs[0].grad,inputs[1].grad,atol=atol,rtol=rtol)
        for p,q in zip(ref.parameters(),fast.parameters()):
            # Parameter reductions accumulate over all tokens; compare their
            # relative norm as well as max error, rather than near-zero ratios.
            err=(p.grad-q.grad).norm()/p.grad.norm().clamp_min(1e-8)
            assert err < (.006 if autocast else 2e-5),float(err)
        for opt in opts:opt.step()
        for p,q in zip(ref.parameters(),fast.parameters()):
            torch.testing.assert_close(p,q,atol=5e-5 if autocast else 2e-6,rtol=2e-3 if autocast else 2e-4)
            for key in ('exp_avg','exp_avg_sq'):
                err=(opts[0].state[p][key]-opts[1].state[q][key]).norm()/opts[0].state[p][key].norm().clamp_min(1e-8)
                assert err < (.012 if autocast else 5e-5),float(err)


def test_whole_model_replay_gradients_optimizer_and_weight_updates():
    from experiments.region_graph import WholeModelGraphs
    torch.manual_seed(34)
    ref=AttentionHierarchy((2,),dim=64,heads=2,window=32).cuda()
    fast=copy.deepcopy(ref);enable_fused_regions(fast)
    for m in (ref,fast):m.compile_byte_objective()
    runtimes=[WholeModelGraphs(m,2) for m in (ref,fast)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in (ref,fast)]
    max_grad_relative=max_parameter_delta=max_moment_relative=0.
    for length in (128,128,256,256,128):
        tokens=torch.randint(256,(2,length),device='cuda')
        for m,opt,run in zip((ref,fast),opts,runtimes):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=run(tokens)['loss']
            loss.backward()
        for p,q in zip(ref.parameters(),fast.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:
                relative=float((p.grad-q.grad).norm()/p.grad.norm().clamp_min(1e-8))
                max_grad_relative=max(max_grad_relative,relative)
                assert relative<.02,relative
        for opt in opts:opt.step()
        for p,q in zip(ref.parameters(),fast.parameters()):
            max_parameter_delta=max(max_parameter_delta,float((p-q).abs().max().detach()))
            assert float((p-q).norm().detach()/p.norm().detach().clamp_min(1e-8))<.003
            for key in ('exp_avg','exp_avg_sq'):
                if key in opts[0].state[p]:
                    relative=float((opts[0].state[p][key]-opts[1].state[q][key]).norm()/opts[0].state[p][key].norm().clamp_min(1e-8))
                    max_moment_relative=max(max_moment_relative,relative)
                    assert relative<.04,relative
    assert all(len(r.graphs)==2 for r in runtimes)
    print(dict(max_grad_relative=max_grad_relative,max_parameter_delta=max_parameter_delta,
               max_moment_relative=max_moment_relative))
    for r in runtimes:r.clear()


def test_changed_activation_uses_original_module_expression():
    model=AttentionHierarchy((1,))
    block=model.stages[0][0];block.mlp[1]=nn.GELU()
    reference=copy.deepcopy(model)
    enable_fused_regions(model)
    assert not block.fused_regions
    x=torch.randn(2,19,64)
    with torch.no_grad():
        torch.testing.assert_close(model.stages[0](x),reference.stages[0](x),atol=0,rtol=0)


def test_dynamic_lengths_reuse_compiled_regions():
    from model.fused_regions import compiled_norm
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    norm=nn.RMSNorm(64,eps=1e-5).cuda()
    up=nn.Linear(64,256,bias=False).cuda();down=nn.Linear(256,64,bias=False).cuda()
    def run(length,batch,grad):
        with torch.set_grad_enabled(grad),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            x=torch.randn(batch,length,64,device='cuda',requires_grad=grad)
            z=compiled_norm(x,norm.weight,(64,),1e-5)
            y=compiled_mlp_residual(x+z,norm.weight,up.weight,down.weight,1e-5)
            if grad:y.square().mean().backward()
    for grad in (True,False):run(128,2,grad)
    initial=counters['stats']['unique_graphs']
    for length,batch in [(257,3),(509,5),(1024,2),(64,3),(128,2)]:
        for grad in (True,False):run(length,batch,grad)
    final=counters['stats']['unique_graphs']
    print(dict(compiler_graphs_after_warmup=initial,compiler_graphs_after_shape_changes=final))
    assert final==initial


def test_training_factory_enables_regions_by_default_and_has_control():
    from types import SimpleNamespace
    from experiments.experiment import models
    config=SimpleNamespace(layers_per_scale=[[1]],width=64,head_dim=32,
        lambda_byte=1.,lambda_route=1.)
    optimized=models(config,torch.device('cpu'))['1']
    assert optimized.stages[0][0].fused_regions
    config.fused_regions=False
    control=models(config,torch.device('cpu'))['1']
    assert not control.stages[0][0].fused_regions
    assert optimized.state_dict().keys()==control.state_dict().keys()
