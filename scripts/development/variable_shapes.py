"""Compilation and producer-owned replay controls, including changing shapes."""
import copy
import pytest
import torch
from experiments.profile_global_middle import build_config,build_model
from experiments.hierarchy_readiness import runtime

pytestmark=[pytest.mark.compile,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA')]


def test_compiled_pool_and_byte_blocks_replay_shape_replacement():
    torch.set_num_threads(1);torch.manual_seed(707)
    c=build_config('hierarchy',64);c.length=128;c.batch_size=2
    c.coarse_bucket_size=16;c.coarse_graph_cache=1;c.reward_graph_cache=1
    a=build_model(c,'hierarchy',torch.device('cuda'))
    b=build_model(c,'hierarchy',torch.device('cuda'));b.load_state_dict(a.state_dict())
    # This test exercises the selected-region replay path directly, which is taken when
    # exact route deduplication is off. Dedup is on by default for training configs now
    # (the deduplicated objective is covered separately by test_route_dedup).
    a.deduplicate_routes=False;b.deduplicate_routes=False
    for module in b.modules():
        if hasattr(module,'fused_regions'):module.fused_regions=False
        if hasattr(module,'compile_preparation'):module.compile_preparation=False
    ga=runtime(a,c);gb=runtime(b,c);gb.upstream.shared_replay_inputs=False
    # Accelerate admission/cooldown for a small functional replacement test.
    for graph in [ga,gb]:
        for cache in [graph.selected,graph.layout,graph.upstream]:
            for name in ['demand','preparation_demand']:
                d=getattr(cache,name,None)
                if d is not None:d.cooldown=0
    opts=[torch.optim.AdamW(m.parameters(),lr=.0003,weight_decay=.1) for m in [a,b]]
    gen=torch.Generator(device='cuda').manual_seed(51)
    selected_capacities=set()
    for length,count in [(128,24),(128,56),(192,56),(128,24),(192,0),(128,56)]:
        # Allow calibration and producer admission before four repeated
        # selected requests; replacement itself remains boundary-driven.
        for _ in range(8):
            tokens=torch.randint(256,(2,length),device='cuda',generator=gen)
            # Repeat an exact capacity long enough to admit it. Random counts
            # made every request a different bucket in this small fixture.
            positions=(torch.arange(length,device='cuda')[None,None]
                       +torch.arange(3,device='cuda')[None,:,None])%length
            masks=((positions<count).expand(2,3,length).clone(),)
            outputs=[]
            for m,g,opt in zip([a,b],[ga,gb],opts):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):r=m(tokens,3,actions=masks,stage_backbone=g)
                outputs.append(r['loss'].detach().clone());r['loss'].backward();del r
            torch.testing.assert_close(outputs[0],outputs[1],atol=.015,rtol=.01)
            for (name,p),q in zip(a.named_parameters(),b.parameters()):
                assert (p.grad is None)==(q.grad is None),name
                if p.grad is not None:
                    # Near-zero gradients use an absolute floor, not unstable relative error.
                    error=(p.grad-q.grad).float().norm();scale=q.grad.float().norm()
                    assert error<.06*scale+2e-4,(name,float(error),float(scale))
            # Use matched gradients to isolate optimizer execution from bf16 rounding.
            for p,q in zip(a.parameters(),b.parameters()):
                if q.grad is not None:p.grad.copy_(q.grad)
            for opt in opts:opt.step()
            for p,q in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(p,q,atol=0,rtol=0)
                if p in opts[0].state:
                    for k in ['exp_avg','exp_avg_sq','step']:
                        torch.testing.assert_close(opts[0].state[p][k],opts[1].state[q][k],atol=0,rtol=0)
            del outputs
            selected_capacities.update(key[1] for key in ga.selected.graphs if key[1]>0)
            ga.step_boundary();gb.step_boundary()
    assert ga.selected.captures>=2
    assert len(selected_capacities)>=2,selected_capacities
    assert ga.upstream.retirement.evictions>0
    assert ga.upstream.preparation_retirement.evictions>0
    assert ga.reward.replays>0
    ga.clear();gb.clear()


def test_whole_byte_block_many_sequence_lengths():
    from model.attention_hierarchy import LocalAttentionBlock
    torch.set_num_threads(1);torch.manual_seed(38)
    a=LocalAttentionBlock(64,4,128).cuda();b=copy.deepcopy(a)
    a.fused_regions=True;b.fused_regions=False
    for length in [128,257,385,513,641,769,897,1025,1153,1281,1409,128]:
        x=torch.randn(2,length,64,device='cuda',requires_grad=True)
        y=x.detach().clone().requires_grad_()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            actual=a(x);expected=b(y)
            ag=torch.autograd.grad(actual.square().mean(),(x,*a.parameters()))
            bg=torch.autograd.grad(expected.square().mean(),(y,*b.parameters()))
        torch.testing.assert_close(actual,expected,atol=.02,rtol=.02)
        for g,h in zip(ag,bg):
            assert (g-h).float().norm()<.05*h.float().norm()+2e-4
