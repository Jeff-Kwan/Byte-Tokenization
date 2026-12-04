"""Generic replay contracts without architecture or objective dependencies."""
import gc
from types import SimpleNamespace
from model.runtime.execution import shared_pool_eligible
import weakref
import pytest
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.staging import OutputRegistry,BorrowedInputs


def test_owned_buffers_reject_overlap_and_retained_backward():
    owner=OwnedReplay(lambda x:x.square())
    x=torch.ones(3,requires_grad=True)
    y=owner(x)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward()  # Completing backward releases saved buffer use.
    z=owner(x);z.sum().backward()
    del y,z;gc.collect()
    assert not owner.in_use


def test_registry_requires_published_tensor_and_complete_metadata():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry();x=torch.arange(16.).view(4,4)
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].owner is owner
    key=registry.borrow((x,))[0].key
    assert registry.borrow((x.detach(),))[0].key==key
    assert registry.borrow((x.view_as(x),x[:,1:],x.clone()))=={}
    registry.clear();assert registry.borrow((x,))=={}
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].key==key  # No execution marker in keys.
    x.transpose_(0,1)
    assert registry.borrow((x,))=={}


def test_registry_never_matches_unrelated_empty_storage_by_zero_pointer():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry()
    source=torch.empty(0);other=torch.empty(0)
    assert source.data_ptr()==other.data_ptr()==0
    registry.publish(source,owner,'empty')
    assert registry.borrow((source,))[0].owner is owner
    assert registry.borrow((other,))=={}
    assert registry.borrow((source.detach(),))=={}  # No pointer-only empty aliases.


def test_borrowed_contract_checks_before_replay_can_overwrite_producer():
    producer=OwnedReplay(lambda x:x)
    source=torch.ones(2,2,requires_grad=True)
    registry=OutputRegistry();registry.publish(source,producer,'fine')
    captured=source.detach()  # Capture's gradient flag differs from publication.
    bindings=registry.borrow((captured,))
    calls=[]
    def replay(value):
        # Model make_graphed_callables' staging rule: a different pointer copies
        # into its static sample, which aliases producer-owned source storage.
        calls.append(True)
        if value.data_ptr()!=captured.data_ptr():captured.copy_(value)
        return captured*2
    consumer=OwnedReplay(replay,input_contract=BorrowedInputs.capture((captured,),bindings))
    torch.testing.assert_close(consumer(captured.detach()),torch.full((2,2),2.))
    assert len(calls)==1
    for invalid in (torch.full((2,2),7.),captured.t(),captured[:1],source,
                    captured.view(torch.int32)):
        with pytest.raises(RuntimeError,match='borrowed replay input'):
            consumer(invalid)
        torch.testing.assert_close(source,torch.ones_like(source))
        assert len(calls)==1
    with pytest.raises(RuntimeError,match='input count'):
        consumer()
    with pytest.raises(RuntimeError,match='input count'):
        consumer(captured,torch.ones(1))
    assert len(calls)==1


def test_reset_does_not_destroy_resources_needed_by_backward():
    class Resource:pass
    resource=Resource();ref=weakref.ref(resource)
    owner=OwnedReplay(lambda x:x.square(),resources=(resource,))
    cache=ReplayCache(1);cache.entries['held']=(owner,)
    x=torch.ones(3,requires_grad=True);result=owner(x)
    cache.reset();del owner,resource;gc.collect()
    assert ref() is not None
    result.sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,2))
    del result;gc.collect();assert ref() is None


def test_parameter_only_grad_query_releases_replay_use():
    x=torch.ones(2,requires_grad=True);w=torch.nn.Parameter(torch.ones(2))
    owner=OwnedReplay(lambda x,w:x*w,(w,))
    y=owner(x)
    torch.autograd.grad(y.sum(),w)
    z=owner(x)  # Completed parameter-only backward must permit reuse.
    torch.autograd.grad(z.sum(),w,retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    torch.autograd.grad(z.sum(),w);owner(x)


def test_capture_staging_preserves_gapped_masks_and_expanded_values():
    from cuda_runtime.capture import staging_sample
    gapped = torch.arange(3 * 5 * 7).reshape(3, 5, 7)[:, 2]
    sample = staging_sample(gapped)
    assert sample.shape == gapped.shape and sample.stride() == gapped.stride()
    sample.copy_(gapped)
    assert torch.equal(sample, gapped)
    expanded = torch.ones(1, 7).expand(3, 7)
    sample = staging_sample(expanded)
    sample.copy_(expanded)
    assert torch.equal(sample, expanded)


@pytest.mark.parametrize('changes,expected', [
    ({}, True), ({'microbatch_size': 4}, False),
    ({'epochs': 1, 'drop_book_tails': False}, False),
    ({'epochs': None, 'drop_book_tails': False}, False),
    ({'epochs': None, 'drop_book_tails': False, 'within_book': False}, True),
    ({'epochs': 1, 'drop_book_tails': True, 'within_book': False}, False),
    ({'cuda_graph_reward': False}, False),
])
def test_shared_selection_preserves_configured_batching(changes, expected):
    values = dict(batch_size=16, microbatch_size=None, epochs=1, drop_book_tails=True,
                  within_book=True, cuda_graph_reward=True)
    values.update(changes)
    config = SimpleNamespace(**values)
    assert shared_pool_eligible(config) is expected
    assert vars(config) == values


def test_shared_encode_orders_lease_before_upstream_writes():
    from model.runtime.backbone_graph import AttentionBackboneGraphs
    events = []
    lease = SimpleNamespace(idle=lambda: events.append('idle'),handoff=lambda: events.append('handoff'))
    runtime = SimpleNamespace(shared_downstream=True,downstream=SimpleNamespace(lease=lease),
        model=SimpleNamespace(training=True),residency=SimpleNamespace(begin_chunk=lambda: events.append('begin')),
        upstream=lambda tokens: events.append('producer'))
    AttentionBackboneGraphs.encode(runtime,SimpleNamespace(is_cuda=True))
    assert events == ['idle','handoff','begin','producer']
    events.clear()
    def blocked():
        raise RuntimeError('live NTP lease')
    lease.idle = blocked
    with pytest.raises(RuntimeError,match='live NTP'):
        AttentionBackboneGraphs.encode(runtime,SimpleNamespace(is_cuda=True))
    assert events == []


def test_native_variable_selection_skips_economics_and_calibration(monkeypatch):
    from experiments.tools.config import normalize_config
    from experiments.tools.replay_costs import ensure_replay_costs
    from model.runtime.execution import TrainingExecution
    from model.runtime.native_variable import NativeVariableRegions
    config = normalize_config(dict(output='unused', layers_per_scale=[[1, 1]],
        native_variable_regions=True, coarse_bucket_size=1024, compile=False,
        fused_regions=False, replay_costs='does-not-exist.json'))
    assert config.coarse_bucket_size == 128
    assert config.compile and config.fused_regions and config.optimize_routes
    def forbidden(*args, **kwargs):
        pytest.fail('native variable mode invoked scheduling or calibration')
    monkeypatch.setattr('experiments.tools.replay_costs.subprocess.run', forbidden)
    monkeypatch.setattr('cuda_runtime.allocation.ReplayAllocation', forbidden)
    monkeypatch.setattr('cuda_runtime.residency.ResidencyManager', forbidden)
    from model.architecture.attention_hierarchy import AttentionHierarchy
    model = AttentionHierarchy((1,1), dim=8, heads=2)
    model.optimize_routes = True
    assert ensure_replay_costs(model, config) is None
    execution = TrainingExecution(model, None, config)
    assert isinstance(execution.backbone, NativeVariableRegions)
    assert not hasattr(execution.backbone, 'allocation')
    assert not hasattr(execution.backbone, 'residency')
    for cache in (execution.backbone.upstream.cache, execution.backbone.upstream.preparation_cache,
                  execution.backbone.layout.cache, execution.backbone.result.cache):
        assert cache.economic is None and cache.residency is None
    with pytest.raises(ValueError, match='two-scale'):
        normalize_config(dict(output='unused', layers_per_scale=[[4]], native_variable_regions=True))


@pytest.mark.parametrize('group', [2,3])
def test_native_variable_bucket_gradients_optimizer_and_rng(group):
    import copy
    from model.architecture.attention_hierarchy import AttentionHierarchy
    from model.runtime.native_variable import NativeVariableRegions
    from experiments.tools.optimizer import make_optimizer
    from tests.attention_reference import cpu_attention
    torch.manual_seed(97)
    native = cpu_attention(AttentionHierarchy((1,1), dim=8, heads=2, window=16,
        post_depth=1, lambda_emit=.1, lambda_gate_confidence=.1, emission_ceiling=.5))
    native.optimize_routes = True
    reference = copy.deepcopy(native)
    runtime = NativeVariableRegions(native)
    optimizers = [make_optimizer(m, 1e-4, weight_decay=.1) for m in (reference,native)]
    tokens = torch.randint(256, (2,384))
    requests = []
    original = native._packed_route_objective
    def packed(*args, **kwargs):
        requests.append(kwargs['slots'])
        return original(*args, **kwargs)
    native._packed_route_objective = packed
    for count, rejected in ((0,False),(32,False),(129,False),(32,False),(32,True)):
        masks = torch.zeros(2,group,384,dtype=torch.bool)
        for route in range(group):
            masks[:,route] = (torch.arange(384)<count).roll(route*3)
        if rejected:
            masks[1] = True
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        expected = reference(tokens,group,actions=(masks,))
        actual = native(tokens,group,actions=(masks,),stage_backbone=runtime)
        torch.testing.assert_close(actual['byte_costs'],expected['byte_costs'],atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(actual['loss'],expected['loss'],atol=2e-6,rtol=2e-5)
        for result in (expected,actual):result['loss'].backward()
        for (name,p),q in zip(reference.named_parameters(),native.parameters()):
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=3e-4,msg=name)
        if count == 0:
            assert all(p.grad is None for p in native.pooling.parameters())
            assert all(p.grad is None for p in native.stages[1].parameters())
        for optimizer in optimizers:optimizer.step()
        for p,q in zip(reference.parameters(),native.parameters()):
            torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-4)
            for key in ('exp_avg','exp_avg_sq'):
                if key in optimizers[0].state[p]:
                    torch.testing.assert_close(optimizers[0].state[p][key],optimizers[1].state[q][key],atol=2e-6,rtol=3e-4)
        runtime.step_boundary()
    assert {0,128,256} <= set(requests)
    # Native policy/layout must consume precisely the same sampling RNG.
    state = torch.get_rng_state()
    actual = native(tokens,group,stage_backbone=runtime)
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    expected = reference(tokens,group)
    assert torch.equal(actual['actions'][0],expected['actions'][0])
    assert torch.equal(after,torch.get_rng_state())
    runtime.clear()
