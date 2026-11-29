import copy

import pytest
import torch
from torch import nn

import model.route_dedup as route_dedup
from model.attention_hierarchy import AttentionHierarchy, _RouteMetadataTransfer
from model.routed import _prediction_advantage


def test_reward_admission_frequency_is_explicit_and_positive():
    from experiments.backbone_graph import RewardGraphs
    assert RewardGraphs(None, 0).admission_hits is None
    assert RewardGraphs(None, 0, admission_hits=2).admission_hits == 2
    with pytest.raises(ValueError, match='positive'):
        RewardGraphs(None, 0, admission_hits=0)


@pytest.fixture(autouse=True)
def eager_metadata(monkeypatch,request):
    # CPU functional tests avoid compiling kernels; GPU replay tests exercise
    # the compiled wrappers separately at the requested training precision.
    if request.node.get_closest_marker('compile'):
        return
    for name in ['first_occurrences', 'route_layout']:
        fn=getattr(route_dedup,name)
        monkeypatch.setattr(route_dedup,name,getattr(fn,'_torchdynamo_orig_callable',fn))


def test_fixed_capacity_layout_preserves_order_and_unequal_multiplicity():
    base=torch.tensor([[[False,True,False],[True,False,True],[False,False,False]],
                       [[True,True,False],[True,False,False],[False,True,True]]])
    actions=base[:,[0,0,1,1,1,2,2,0]]
    first,compact,metadata=route_dedup.route_layout(actions)
    assert metadata.tolist()==[4,2,2]
    assert compact.shape==(14,)
    assert compact[:4].tolist()==[2,5,10,13]
    assert compact[4:].tolist()==[0]*10
    assert first[0].tolist()==[0,0,2,2,2,5,5,0]
    assert first[1].tolist()==[0,0,2,2,2,5,5,0]
    first,compact,metadata=route_dedup.route_layout(actions,False)
    assert metadata[0]==14
    assert compact.tolist()==[1,2,3,4,5,6,7,9,10,11,12,13,14,15]
    for masks in [torch.zeros_like(actions),torch.ones_like(actions)]:
        first,compact,metadata=route_dedup.route_layout(masks)
        assert metadata[0]==metadata[2]==0
        assert not first.any()


def restoration_masks(device):
    indices = torch.arange(8, device=device)
    base = ((indices[:, None] >> torch.arange(9, device=device)) & 1).bool()
    unique = base[None].expand(3, -1, -1).clone()
    mixed = unique.clone()
    mixed[0] = base[[0, 0, 1, 1, 1, 2, 2, 0]]
    mixed[1] = base[[0, 1, 0, 2, 2, 1, 1, 1]]
    mixed[2] = base[[3, 3, 3, 3, 3, 3, 3, 3]]
    return [mixed, unique, unique[:, :1].expand_as(unique),
            torch.zeros_like(unique), torch.ones_like(unique)]


def check_restored_cost_bits(device, dtype, length):
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    for masks in restoration_masks(device):
        first, compact, metadata = route_dedup.route_layout(masks)
        count = int(metadata[0])
        selected = torch.arange(3 * length, device=device, dtype=torch.float32).reshape(3, 1, length).to(dtype)
        # Exercise signed zeros and distinct NaN payloads as literal copy bits.
        selected.view(bits).flatten()[:3] = torch.tensor(
            [-2147483648, 2143289345, 2143289346] if dtype == torch.float32 else [-32768, 32705, 32706],
            device=device, dtype=bits)
        selected.requires_grad_()
        reward = (torch.arange(count * length, device=device, dtype=torch.float32)
                  .reshape(count, 1, length).add_(123).to(dtype)) if count else None
        result = route_dedup.restore_route_costs(selected, reward, first, compact)
        table = selected.new_empty(24, length)
        rows = torch.arange(3, device=device)
        table[rows * 8] = selected[:, 0]
        if count:
            table[compact[:count]] = reward[:, 0]
        expected = table.index_select(0, (first + rows[:, None] * 8).flatten()).reshape(3, 8, length)
        assert torch.equal(result.view(bits), expected.view(bits))
        assert not result.requires_grad


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_route_cost_restoration_is_bitwise_exact_for_every_layout(dtype):
    check_restored_cost_bits('cpu', dtype, 37)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_route_cost_restoration_cuda_pg19_length_is_bitwise_exact(dtype):
    check_restored_cost_bits('cuda', dtype, 32768)


def small_model():
    model=AttentionHierarchy((1,1),dim=8,heads=1,post_depth=1)
    model.stages=nn.ModuleList([nn.Sequential(nn.Linear(8,8,bias=False),nn.Tanh()),
                               nn.Sequential(nn.Linear(8,8,bias=False),nn.Tanh())])
    model.post=nn.Sequential(nn.Linear(8,8,bias=False),nn.Tanh())
    torch.nn.init.normal_(model.gates[0][-1].weight,std=.1)
    model.single_route_ntp=True
    return model


def test_warmed_model_deepcopy_resets_cuda_transfer_resources_without_cuda_init():
    # A lazy Event needs no GPU, but still cannot be pickled/deepcopied. A
    # trained model must copy its weights without copying its runtime event.
    initialized = torch.cuda.is_initialized()
    model = small_model()
    transfer = _RouteMetadataTransfer(torch.device('cuda'), torch.empty(3), torch.cuda.Event())
    model._route_metadata_transfer = transfer
    cloned = copy.deepcopy(model)
    assert cloned._route_metadata_transfer is not transfer
    assert cloned._route_metadata_transfer.device is None
    assert cloned._route_metadata_transfer.host is None
    assert cloned._route_metadata_transfer.event is None
    assert transfer.event.cuda_event == 0
    assert torch.cuda.is_initialized() == initialized
    for a, b in zip(model.parameters(), cloned.parameters()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert a.data_ptr() != b.data_ptr()


def test_reward_fallback_reuses_supplied_emission_count_without_readback(monkeypatch):
    from experiments.backbone_graph import RewardGraphs
    received = []
    class Model:
        @staticmethod
        def coarse_slots(count, length, grid):
            return ((count + grid - 1) // grid) * grid
        def _packed_route_objective(self, tokens, fine, rows, masks, stage, ablate, **kwargs):
            received.append(kwargs['slots'])
            return None, torch.zeros(rows.numel(), 1, tokens.size(1))
    def unexpected_sum(*args, **kwargs):
        raise AssertionError('precomputed metadata must avoid another mask reduction/readback')
    tokens = torch.zeros(2, 17, dtype=torch.long)
    fine = torch.zeros(2, 1, 17, 8)
    rows = torch.tensor([0, 1, 1])
    masks = torch.zeros(3, 17, dtype=torch.bool)
    monkeypatch.setattr(torch.Tensor, 'sum', unexpected_sum)
    costs = RewardGraphs(Model(), max_shapes=0, bucket_rows=False)(
        tokens, fine, rows, masks, False, emission_count=3)
    assert received == [3]  # Preserve the unpadded eager pool shape.
    assert costs.shape == (3, 1, 17)


@pytest.mark.parametrize('deduplicate',[False,True])
def test_consolidated_metadata_matches_gradients_and_adamw(deduplicate):
    torch.manual_seed(731)
    control=small_model();optimized=copy.deepcopy(control)
    optimized.optimize_routes=True
    for model in [control,optimized]:model.deduplicate_routes=deduplicate
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [control,optimized]]
    tokens=torch.randint(256,(2,17))
    base=torch.rand(2,8,17)<.4
    partial=base[:,[0,0,1,1,1,2,2,0]]
    # Exercise accumulated optimizer moments before identical/zero-gradient
    # cases, then renewed diversity. Include all-off and all-emit pooling.
    for masks in [base,partial,base[:,:1].expand_as(base),torch.zeros_like(base),torch.ones_like(base),base]:
        values=[]
        for model,opt in zip([control,optimized],opts):
            opt.zero_grad(set_to_none=True)
            result=model(tokens,8,actions=(masks,))
            result['loss'].backward();values.append(result)
        for key in ['byte_costs','logits','byte_loss','ntp_loss','route_loss','loss']:
            torch.testing.assert_close(values[0][key],values[1][key],atol=2e-6,rtol=3e-5)
        assert values[0]['unique_routes']==values[1]['unique_routes']
        for (name,a),b in zip(control.named_parameters(),optimized.parameters()):
            assert (a.grad is None)==(b.grad is None),name
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-4,msg=name)
        for opt in opts:opt.step()
        for (name,a),b in zip(control.named_parameters(),optimized.parameters()):
            torch.testing.assert_close(a,b,atol=2e-6,rtol=3e-5,msg=name)
            for key in ['step','exp_avg','exp_avg_sq']:
                if key in opts[0].state[a]:
                    torch.testing.assert_close(opts[0].state[a][key],opts[1].state[b][key],atol=2e-7,rtol=4e-4,msg=name+key)


def test_selected_replay_receives_precomputed_counts_and_identity_rows():
    torch.manual_seed(312)
    model=small_model();model.optimize_routes=True;model.deduplicate_routes=True
    calls=[]
    class Stages:
        def __call__(self,index,x):return model.stages[index](x)
        def selected(self,tokens,fine,rows,masks,ablate,prepared,*,emission_count,identity_rows):
            calls.append((emission_count,identity_rows))
            return model._packed_route_objective(tokens,fine,rows,masks,self,ablate,
                                                 slots=emission_count,prepared=prepared,identity_rows=identity_rows)
    tokens=torch.randint(256,(2,17));masks=torch.zeros(2,8,17,dtype=torch.bool);masks[:,:,::3]=True
    result=model(tokens,8,actions=(masks,),stage_backbone=Stages())
    assert calls==[(6,True)]
    assert result['unique_routes']==2
    result['loss'].backward()
    assert model.gates[0][-1].weight.grad is not None


def test_anchor_centering_removes_old_identical_reward_rounding_error():
    costs=torch.linspace(1.,3.,32768)[None,None].expand(2,8,-1).contiguous()
    costs[1].mul_(3)  # Equality is per window, not across the whole batch.
    old_relative=(costs-costs.mean(1,keepdim=True))*(8/7)
    assert old_relative.abs().max()>0  # The previous formula created fictitious signal.
    for decay in [0.,.999,1.]:
        assert torch.count_nonzero(_prediction_advantage(costs,decay))==0


def test_anchor_centering_agrees_with_high_precision_near_equal_rewards():
    costs=torch.full((2,8,137),128.)
    costs+=torch.tensor([-2,-1,0,0,0,1,1,2])[None,:,None]*(2.**-16)
    reference=_prediction_advantage(costs.double(),.999)
    corrected=_prediction_advantage(costs,.999).double()
    from model.routed import _discounted_suffix
    old=(costs-costs.mean(1,keepdim=True))*(8/7)
    old=_discounted_suffix(old[...,1:],.999)/137
    corrected_error=float((corrected-reference).abs().max())
    assert corrected_error < float((old.double()-reference).abs().max())*1e-3
    torch.testing.assert_close(corrected,reference,atol=1e-10,rtol=2e-5)


def test_equal_actions_do_not_erase_genuinely_different_rewards():
    from model.routed import routing_loss
    costs=torch.ones(1,2,7);costs[:,1]=2.
    actions=torch.zeros_like(costs,dtype=torch.bool)
    logits=torch.tensor([[[.2]*7,[-.2]*7]],requires_grad=True)
    assert _prediction_advantage(costs,.999).abs().max()>0
    loss=routing_loss(costs,logits,actions,routing_decay=.999)
    loss.backward()
    assert logits.grad is not None and logits.grad.abs().max()>0


def test_skip_routing_preserves_independent_penalties_and_connected_zero():
    from model.routed import RoutedByteModel
    class Model(RoutedByteModel):
        lambda_byte=1.;lambda_route=1.;lambda_coarse=.2;lambda_emit=.3
        token_count_normalizer=None;count_advantage_scale=0.;routing_decay=.999
    model=Model()
    outputs=[]
    for shortcut in [False,True]:
        logits=torch.full((2,1,7),-.3,requires_grad=True)
        costs=torch.full((2,8,7),2.3,requires_grad=True)
        coarse=torch.tensor(2.,requires_grad=True)
        actions=torch.ones_like(costs,dtype=torch.bool)
        result=model._result([],torch.zeros(2,7,dtype=torch.long),[(logits.expand_as(costs),actions,actions)],
                             byte_objective=(torch.zeros(2,8,7,256),costs),coarse_loss=coarse,skip_routing=shortcut)
        result['loss'].backward()
        assert result['route_loss']==0 and logits.grad is not None and logits.grad.abs().max()>0
        outputs.append((result['loss'].detach(),logits.grad,costs.grad,coarse.grad))
    for a,b in zip(*outputs):torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-6)


def test_identical_optimized_split_skips_routing_but_preserves_zero_gate_gradients():
    torch.manual_seed(94)
    model=small_model();model.optimize_routes=True;model.deduplicate_routes=True
    class Stages:
        def __call__(self,index,x):return model.stages[index](x)
        def routing(self,*args):raise AssertionError('identical deterministic routes should skip routing')
    tokens=torch.randint(256,(2,17));masks=(torch.rand(2,1,17)<.4).expand(2,8,17)
    result=model(tokens,8,actions=(masks,),stage_backbone=Stages())
    result['loss'].backward()
    assert result['route_loss']==0
    for parameter in model.gates.parameters():
        assert parameter.grad is not None
        assert torch.count_nonzero(parameter.grad)==0


def test_optimized_sampling_consumes_the_same_random_stream():
    torch.manual_seed(15)
    reference=small_model();optimized=copy.deepcopy(reference);optimized.optimize_routes=True
    tokens=torch.randint(256,(2,17))
    torch.manual_seed(19);a=reference(tokens,8);after=torch.get_rng_state().clone()
    torch.manual_seed(19);b=optimized(tokens,8)
    assert torch.equal(after,torch.get_rng_state())
    assert torch.equal(a['actions'][0],b['actions'][0])
    torch.testing.assert_close(a['loss'],b['loss'],atol=2e-6,rtol=3e-5)


def test_upstream_protocol_preserves_sampling_gradients_and_adamw_on_cpu():
    from experiments.region_graph import ResultGraphs, SelectedGraphs, UpstreamGraphs
    torch.manual_seed(492)
    reference=small_model();optimized=copy.deepcopy(reference)
    for model in [reference,optimized]:
        model.optimize_routes=True;model.deduplicate_routes=True
    upstream=UpstreamGraphs(optimized)
    result_graphs=ResultGraphs(optimized)
    selected_graphs=SelectedGraphs(optimized,2,1)
    class Stages:
        def __call__(self,index,x):return optimized.stages[index](x)
        def encode(self,tokens):return upstream(tokens)
        def prepare_pool(self,fine):return upstream.prepare(fine)
        def result(self,*args):return result_graphs(*args)
        def routing(self,*args):raise AssertionError('result region must not nest routing replay')
        def selected(self,tokens,fine,rows,masks,ablate,prepared,*,emission_count,identity_rows):
            return selected_graphs(tokens,fine,rows,masks,ablate,prepared,
                emission_count=emission_count,identity_rows=identity_rows)
    stages=Stages()
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [reference,optimized]]
    tokens=torch.randint(256,(2,17))
    distinct=torch.rand(2,8,17)<.4
    for masks in [None,distinct,torch.zeros_like(distinct),distinct[:,:1].expand_as(distinct),distinct]:
        values=[]
        for model,opt,backbone in zip([reference,optimized],opts,[None,stages]):
            opt.zero_grad(set_to_none=True);torch.manual_seed(493)
            r=model(tokens,8,actions=None if masks is None else (masks,),stage_backbone=backbone)
            after=torch.get_rng_state().clone();r['loss'].backward();values.append((r,after))
        assert torch.equal(values[0][1],values[1][1])
        assert torch.equal(values[0][0]['actions'][0],values[1][0]['actions'][0])
        torch.testing.assert_close(values[0][0]['loss'],values[1][0]['loss'],atol=2e-6,rtol=3e-5)
        for key in ['byte_loss','route_loss','ntp_loss','byte_costs','logits']:
            torch.testing.assert_close(values[0][0][key],values[1][0][key],atol=2e-6,rtol=3e-5)
        torch.testing.assert_close(values[0][0]['probabilities'][0],values[1][0]['probabilities'][0])
        for key in ['byte_loss','route_loss','ntp_loss','byte_costs','logits']:
            assert not values[1][0][key].requires_grad,key
        assert values[1][0]['loss'].requires_grad
        assert not values[1][0]['probabilities'][0].requires_grad
        for (name,a),b in zip(reference.named_parameters(),optimized.parameters()):
            assert (a.grad is None)==(b.grad is None),name
            if a.grad is not None:torch.testing.assert_close(a.grad,b.grad,atol=3e-6,rtol=3e-4,msg=name)
        for opt in opts:opt.step()
        for a,b in zip(reference.parameters(),optimized.parameters()):
            torch.testing.assert_close(a,b,atol=2e-6,rtol=3e-5)
            for key in ['step','exp_avg','exp_avg_sq']:
                if key in opts[0].state[a]:torch.testing.assert_close(opts[0].state[a][key],opts[1].state[b][key],atol=2e-7,rtol=4e-4)
    assert upstream.calls==5 and upstream.preparation_calls==5
    assert result_graphs.calls==5
    # Known single-route NTP is intentionally outside the joint upstream graph.
    r=optimized(tokens,1,actions=(distinct[:,:1],),stage_backbone=stages)
    assert upstream.calls==5


@pytest.mark.parametrize('skip_routing',[False,True])
@pytest.mark.parametrize('penalty',['standardized','expected_count','token_count','count_advantage'])
def test_result_region_preserves_joint_gradients_and_independent_penalties(skip_routing,penalty):
    from experiments.region_graph import ResultGraphs, ResultRegion
    torch.manual_seed(391)
    model=small_model();model.optimize_routes=True
    if penalty!='standardized':
        model.count_standardized_advantage=False
        model.lambda_emit=.3 if penalty=='expected_count' else 0.
        model.token_count_normalizer=.5 if penalty=='token_count' else None
        model.count_advantage_scale=.2 if penalty=='count_advantage' else 0.
    selected=torch.rand(2,1,17)+1
    rewards=torch.rand(2,8,17)+1
    actions=torch.rand(2,8,17)<.4
    if skip_routing:
        rewards=rewards[:,:1].expand_as(rewards).contiguous()
        actions=actions[:,:1].expand_as(actions).contiguous()
    eligibility=torch.ones(2,1,17,dtype=torch.bool).expand_as(actions)
    native_logits=torch.randn(2,1,17)
    outputs=[]
    result_graphs=ResultGraphs(model)
    # ResultRegion must not expose the backbone as unused graph parameters.
    assert not list(ResultRegion(model,((True,True),),skip_routing).parameters())
    for replay in [False,True]:
        costs=selected.clone().requires_grad_()
        logits=native_logits.clone().requires_grad_()
        policy=(logits.expand_as(actions),actions,eligibility)
        reward_values=rewards.clone().requires_grad_()
        scores=torch.empty(2,1,17,256)
        if replay:
            result=result_graphs(scores,costs,reward_values,[policy],skip_routing)
        else:
            result=model._result([],None,[policy],byte_objective=(scores,reward_values.detach()),
                                 byte_loss=costs.mean(),skip_routing=skip_routing)
            result['ntp_loss']=costs.mean()
        result['loss'].backward()
        assert reward_values.grad is None
        assert logits.grad is not None and costs.grad is not None
        assert not result['probabilities'][0].requires_grad
        assert result['logits'].data_ptr()==scores.data_ptr() and result['eligible'][0] is eligibility
        if replay:
            assert result['loss'].requires_grad
            for key in ['byte_loss','route_loss','ntp_loss','byte_costs','logits']:
                assert not result[key].requires_grad,key
        outputs.append((result,logits.grad,costs.grad))
    for key in ['loss','byte_loss','route_loss','ntp_loss']:
        torch.testing.assert_close(outputs[0][0][key],outputs[1][0][key],atol=1e-7,rtol=1e-6)
    torch.testing.assert_close(outputs[0][0]['probabilities'][0],outputs[1][0]['probabilities'][0])
    for a,b in zip(outputs[0][1:],outputs[1][1:]):torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-6)


def test_baseline_compact_loss_preserves_gradients_and_adamw_on_cpu():
    from experiments.region_graph import LossRegion, WholeModelGraphs
    torch.manual_seed(602)
    reference=AttentionHierarchy((1,),dim=8,heads=1)
    reference.stages=nn.ModuleList([nn.Linear(8,8,bias=False)])
    optimized=copy.deepcopy(reference)
    wrapper=WholeModelGraphs(optimized)
    opts=[torch.optim.AdamW(model.parameters(),lr=.001) for model in [reference,optimized]]
    for length in [17,19,17]:
        tokens=torch.randint(256,(2,length))
        values=[]
        for model,opt,forward in zip([reference,optimized],opts,[lambda t:reference(t,1),wrapper]):
            opt.zero_grad(set_to_none=True)
            result=forward(tokens);result['loss'].backward();values.append(result)
        assert values[1]['loss'].requires_grad and not values[1]['byte_loss'].requires_grad
        torch.testing.assert_close(values[0]['loss'],values[1]['loss'])
        torch.testing.assert_close(values[0]['byte_loss'],values[1]['byte_loss'])
        for a,b in zip(reference.parameters(),optimized.parameters()):torch.testing.assert_close(a.grad,b.grad)
        for opt in opts:opt.step()
        for a,b in zip(reference.parameters(),optimized.parameters()):
            torch.testing.assert_close(a,b)
            for key in ['step','exp_avg','exp_avg_sq']:
                torch.testing.assert_close(opts[0].state[a][key],opts[1].state[b][key])
    region=LossRegion(optimized)
    loss=region(tokens)
    assert isinstance(loss,torch.Tensor) and loss.requires_grad
    assert not region.byte_loss.requires_grad


def test_shared_variance_preserves_dense_routing_gradients_and_adamw():
    from model.routed import routing_loss, standardized_efficiency_weights
    torch.manual_seed(82)
    initial=torch.randn(2,1,137)
    parameters=[nn.Parameter(initial.clone()),nn.Parameter(initial.clone())]
    opts=[torch.optim.AdamW([p],lr=.001) for p in parameters]
    actions=torch.rand(2,8,137)<.25
    costs=torch.rand(2,8,137)+1
    eligible=torch.ones(2,1,137,dtype=torch.bool).expand(2,8,137)
    for indices in [torch.arange(8),torch.tensor([0,0,1,1,1,2,2,0]),torch.zeros(8,dtype=torch.long),torch.arange(8)]:
        masks=actions[:,indices];values=costs[:,indices]
        losses=[]
        for p,opt,optimized in zip(parameters,opts,[False,True]):
            opt.zero_grad(set_to_none=True)
            logits=p.expand_as(masks)
            weights=standardized_efficiency_weights(_prediction_advantage(values,.999),logits,masks,eligible,
                routing_decay=.999,normalization='sign-mass',optimize_shared_variance=optimized)
            loss=routing_loss(values,logits,masks,eligible,routing_decay=.999,count_standardized_advantage=True,
                efficiency_normalization='sign-mass',optimize_shared_variance=optimized)
            loss.backward();losses.append((loss,weights))
        torch.testing.assert_close(losses[0][0],losses[1][0],atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(losses[0][1],losses[1][1],atol=3e-7,rtol=2e-6)
        torch.testing.assert_close(parameters[0].grad,parameters[1].grad,atol=2e-7,rtol=2e-6)
        for opt in opts:opt.step()
        torch.testing.assert_close(parameters[0],parameters[1],atol=2e-6,rtol=3e-5)
        for key in ['step','exp_avg','exp_avg_sq']:
            torch.testing.assert_close(opts[0].state[parameters[0]][key],opts[1].state[parameters[1]][key],atol=2e-7,rtol=3e-5)


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA region replay')
def test_metadata_selected_region_bf16_gradients_and_optimizer():
    from experiments.backbone_graph import AttentionBackboneGraphs
    torch.manual_seed(823)
    reference=AttentionHierarchy((2,2),dim=64,heads=2).cuda()
    torch.nn.init.normal_(reference.gates[0][-1].weight,std=.05)
    optimized=copy.deepcopy(reference)
    for model in [reference,optimized]:
        model.single_route_ntp=True;model.deduplicate_routes=True
        model.compile_byte_objective()
    optimized.optimize_routes=True
    graphs=AttentionBackboneGraphs(optimized,2,reward_replay=True,routing_replay=True,
                                   selected_replay=True,coarse_bucket_size=4096,
                                   reward_cache=2,bucket_reward_rows=True)
    opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in [reference,optimized]]
    tokens=torch.randint(256,(2,256),device='cuda')
    unique=torch.rand(2,8,256,device='cuda')<.3
    partial=unique[:,[0,0,1,1,1,2,2,0]]
    cases=[partial,unique[:,:1].expand_as(unique),unique,torch.zeros_like(unique),torch.ones_like(unique),partial]
    try:
        for masks in [case for case in cases for _ in range(4)]:
            optimized.load_state_dict(reference.state_dict())
            opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            values=[]
            for model,opt,backbone in zip([reference,optimized],opts,[None,graphs]):
                opt.zero_grad(set_to_none=True)
                rng_before=torch.cuda.get_rng_state().clone()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    result=model(tokens,8,actions=(masks,),stage_backbone=backbone)
                assert torch.equal(rng_before,torch.cuda.get_rng_state())
                if backbone is not None:
                    assert result['loss'].requires_grad
                    for key in ['byte_loss','route_loss','ntp_loss','byte_costs','logits']:
                        assert not result[key].requires_grad,key
                    assert not result['probabilities'][0].requires_grad
                result['loss'].backward();values.append(result)
            torch.testing.assert_close(values[0]['byte_costs'],values[1]['byte_costs'],atol=.02,rtol=.01)
            # Detached side buffers must still hold forward values after the
            # captured backward, rather than donated/reused gradient storage.
            for key in ['logits','byte_loss','ntp_loss','route_loss','loss']:
                torch.testing.assert_close(values[0][key],values[1][key],atol=.02,rtol=.01,msg=key)
            torch.testing.assert_close(values[0]['probabilities'][0],values[1]['probabilities'][0],
                                       atol=.002,rtol=.01)
            assert values[0]['unique_routes']==values[1]['unique_routes']
            ga=[];gb=[]
            for (name,a),b in zip(reference.named_parameters(),optimized.parameters()):
                assert (a.grad is None)==(b.grad is None),name
                if a.grad is not None:
                    torch.testing.assert_close(a.grad,b.grad,atol=2e-4,rtol=2e-2,msg=name)
                    ga.append(a.grad.flatten());gb.append(b.grad.flatten())
            a=torch.cat(ga);b=torch.cat(gb)
            assert float((a-b).norm()/a.norm().clamp_min(1e-30))<.02
            for opt in opts:opt.step()
            wa=torch.cat([p.detach().flatten() for p in reference.parameters()])
            wb=torch.cat([p.detach().flatten() for p in optimized.parameters()])
            assert float((wa-wb).abs().max())<.0021
            for key in ['exp_avg','exp_avg_sq']:
                a=torch.cat([opts[0].state[p][key].flatten() for p in reference.parameters() if key in opts[0].state[p]])
                b=torch.cat([opts[1].state[p][key].flatten() for p in optimized.parameters() if key in opts[1].state[p]])
                assert float((a-b).norm()/a.norm().clamp_min(1e-30))<.04
        assert graphs.selected is not None
        assert graphs.upstream is not None and graphs.upstream.graphs
        assert graphs.upstream.preparation_graphs
        assert graphs.result is not None and graphs.result.graphs
        assert len(graphs.result.graphs)==2  # Active routing and deterministic shortcut.
        assert graphs.routing is not None and not graphs.routing.graphs  # No nested capture.
        assert not graphs._graphs[0]  # Encoder replay never nests a fine-stage graph.
        assert graphs.reward.graphs
        optimized.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            result=optimized(tokens,8,actions=(partial,),stage_backbone=graphs)
        assert result['logits'].shape[:2]==(2,8)
    finally:
        graphs.clear()
