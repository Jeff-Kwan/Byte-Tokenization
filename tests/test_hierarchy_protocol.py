"""Prepared protocol checks; GPU tests are explicitly selected by the readiness queue."""
import copy
import pytest
import torch
from experiments.hierarchy_readiness import config,runtime
from experiments.experiment import models,make_optimizer,set_learning_rate


def test_hierarchy_protocol_cpu():
    c=config()
    assert (c.batch_size,c.length,c.group_size,c.epochs)==(16,16384,5,1)
    assert c.layers_per_scale==[[1,2]] and c.post_fine_layers==1
    assert (c.width,c.coarse_width,c.head_dim,c.attention_window)==(32,64,16,512)
    assert c.scale_integration=='concat' and c.pooling=='projected-attention-only'
    assert c.emission_gate=='linear' and c.gate_policy_link=='sigmoid'
    assert c.single_route_ntp and c.deduplicate_routes and c.optimize_routes
    assert c.coarse_bucket_size==1024 and c.reward_cache_policy=="bucket"
    assert c.reward_graph_admission_hits==4
    assert c.route_flip_probability is None and not c.route_exclude_reference
    assert c.rl_objective=='reinforce' and c.routing_decay==.999
    assert not c.count_standardized_advantage and not c.count_modulated_advantage
    assert not c.token_count_penalty and c.lambda_count_advantage==0
    assert (c.lambda_emit,c.emit_penalty_power,c.lambda_gate_confidence,c.gate_confidence_bound)==(.5,2,0.,4)
    assert (c.lr,c.min_lr,c.weight_decay)==(.001,.0001,.1)
    assert (c.log_every,c.checkpoint_every)==(200,1000)
    assert not c.cuda_graph_train_step and not c.compile_whole_baseline
    _,m=next(iter(models(c,torch.device('cpu')).items()))
    assert not hasattr(m.pooling[0],'mean') and not hasattr(m.pooling[0],'eta')
    assert m.pooling[0].value.in_features==32 and m.pooling[0].value.out_features==64
    assert m.merge.project.in_features==96 and m.merge.project.out_features==32
    z=torch.tensor([[[-6.,-4.,0.,4.,6.]]],requires_grad=True)
    actions=torch.zeros(1,5,5,dtype=torch.bool);eligible=torch.ones_like(actions);eligible[...,-1]=False
    costs=torch.zeros(1,5,5)
    result=m._result([],None,[(z.expand_as(actions),actions,eligible)],byte_objective=(None,costs))
    expected=.5*z[...,:4].sigmoid().mean().square()
    torch.testing.assert_close(result['loss'],expected)
    torch.testing.assert_close(torch.autograd.grad(result['loss'],z)[0],torch.autograd.grad(expected,z)[0])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA replay validation')
@pytest.mark.parametrize("fusion", ["concat", "film"])
def test_attention_only_hierarchy_replay_gradients_and_optimizer(fusion):
    c=config();c.compile=False;c.fused_regions=False;c.coarse_replay_delay=0;c.scale_integration=fusion;c.lambda_gate_confidence=.5
    # Explicit small algebra fixture; full-capacity checks use B16/T16384/G5.
    c.batch_size=2;c.length=256;c.coarse_bucket_size=128
    torch.manual_seed(741)
    _,control=next(iter(models(c,torch.device('cuda')).items()))
    control.gates[0].bias.data.fill_(5.)  # Exercise the active confidence term.
    candidate=copy.deepcopy(control)
    if fusion=="film":candidate.merge.use_compile=True
    graph=runtime(candidate,c)
    opts=[make_optimizer(m,.001,1.,weight_decay=.1) for m in [control,candidate]]
    tokens=torch.randint(256,(2,256),device='cuda')
    masks=torch.rand(2,5,256,device='cuda')<.35;masks[:,2]=masks[:,1]
    cases=[masks,torch.zeros_like(masks),torch.ones_like(masks),masks]
    def flat(grads):return torch.cat([g.float().flatten() for g in grads if g is not None])
    try:
        for masks in cases:
            candidate.load_state_dict(control.state_dict())
            for opt in opts:opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                a=control(tokens,5,actions=(masks,))
            a['loss'].backward()
            ref=[None if p.grad is None else p.grad.detach().clone() for p in control.parameters()]
            # Repeated shape visits exercise admission and actual replay.
            for _ in range(5):
                opts[1].zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16):b=candidate(tokens,5,actions=(masks,),stage_backbone=graph)
                b['loss'].backward();graph.step_boundary()
            got=[p.grad for p in candidate.parameters()]
            assert [g is None for g in ref]==[g is None for g in got]
            error=(flat(ref)-flat(got)).norm()/flat(ref).norm().clamp_min(1e-12)
            assert float(error)<.02, f'BF16 replay gradient relative L2={float(error)}'
            torch.testing.assert_close(a['byte_loss'],b['byte_loss'],atol=.02,rtol=.01)
            # Isolate optimizer state/update equivalence from BF16 rounding:
            # feed the exact same gradient to matched AdamW states.
            for p,g in zip(candidate.parameters(),ref):p.grad=None if g is None else g.clone()
            for opt in opts:set_learning_rate(opt,.0006);opt.step()
            for p,q in zip(control.parameters(),candidate.parameters()):
                torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-6)
                for field in ['exp_avg','exp_avg_sq']:
                    if field in opts[0].state[p]:torch.testing.assert_close(opts[0].state[p][field],opts[1].state[q][field],atol=1e-7,rtol=1e-6)
        # Same RNG draws and p=.5 must yield exactly the same sampled masks;
        # confidence is irrelevant to this sampler control.
        for m in [control,candidate]:
            m.gates[0].weight.data.zero_();m.gates[0].bias.data.zero_()
        torch.manual_seed(5001)
        with torch.autocast('cuda',dtype=torch.bfloat16):a=control(tokens,5)
        torch.manual_seed(5001)
        with torch.autocast('cuda',dtype=torch.bfloat16):b=candidate(tokens,5,stage_backbone=graph)
        assert torch.equal(a['actions'][0],b['actions'][0])
        stats=graph.stats()
        assert stats['upstream']['hits']>0 and stats['selected']['hits']>0
    finally:graph.clear()
