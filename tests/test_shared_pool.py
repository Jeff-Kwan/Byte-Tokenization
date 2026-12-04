"""CPU contracts for shared-provider lifetime and physical headroom evidence."""
import pytest
import torch
from cuda_runtime.lifetime import OwnedReplay
from tests.test_residency import Memory, register
from cuda_runtime.lifetime import PoolLease
from cuda_runtime.residency import ResidencyManager


def cpu_lease():
    lease = PoolLease()
    lease.handoff = lambda stream=None: None
    lease._record_completion = lambda: None
    return lease


def test_capture_recipe_defers_incompatible_layout_before_exchange():
    from types import SimpleNamespace
    from model.runtime.shared_downstream import SharedDownstream

    model = SimpleNamespace(coarse_slots=lambda count, length, bucket: count)
    runtime = SharedDownstream(model, limit=2, bucket=4)
    runtime.input_sources = SimpleNamespace(borrowed=lambda values: {})
    runtime.lease = SimpleNamespace(idle=lambda: None)
    tokens = torch.zeros(2, 5, dtype=torch.long)
    fine = torch.ones(2, 4, 3, requires_grad=True)
    rows = torch.arange(2)
    masks = torch.zeros(2, 4, dtype=torch.bool)
    candidate_masks = torch.empty_strided((2, 4), (8, 1), dtype=torch.bool)
    candidate = runtime._request(tokens, fine, rows, candidate_masks, False, None, 8)[0]
    incumbent = runtime._request(tokens, fine, rows, masks, False, None, 16)[0]
    runtime.graphs[incumbent] = object()
    calls = []

    def exchange(*args):
        calls.append('exchange')
        runtime.graphs.pop(incumbent)
        return True

    runtime.allocation = SimpleNamespace(
        pending={'order': [(runtime.cache, candidate)]},
        preparation_candidates=lambda cache: [candidate],
        observe_preparation=lambda *args: calls.append('observe'),
        prepare_capture=exchange,
    )
    runtime._record = lambda *args, **kwargs: None
    runtime._capture = lambda *args: calls.append('capture')
    runtime.prepare_training(tokens, fine, rows, masks, False, emission_count=4)
    assert calls == []
    request = runtime.ntp_request[0]
    assert runtime.cache.serving_key(request, signature=runtime._signature,
        minimum=(request[1],), capacity=lambda key: (key[1],), cost=lambda key: key[1]) == incumbent
    assert runtime._recipe(candidate, tokens, fine, rows, masks, False, None) is None
    assert runtime._recipe(incumbent, tokens, fine, rows, masks, False, None) is not None


def test_shared_lease_keeps_individual_and_native_retained_backward_guards():
    lease = cpu_lease()
    a = lease.register(OwnedReplay(lambda x: x.square()))
    b = lease.register(OwnedReplay(lambda x: x + 1))
    x = torch.ones(3, requires_grad=True)
    lease.acquire_ntp(a)
    result = lease.track_ntp(a(x))
    with pytest.raises(RuntimeError):
        b(x)
    with pytest.raises(RuntimeError):
        lease.idle()
    result.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError):
        lease.complete_step()
    result.sum().backward()
    lease.complete_step()
    del result
    lease.acquire_ntp(None)
    native = lease.track_ntp(x.square())
    native.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError):
        lease.complete_step()
    native.sum().backward()
    lease.complete_step()
    del native
    with lease.reward(b), torch.no_grad():
        value = b(x).clone()
    assert value.grad_fn is None
    lease._cotangents = {'retained': torch.ones(2)}
    lease.unregister(a)
    assert lease._cotangents
    lease.unregister(b)
    assert not lease._cotangents


def test_repeated_invocations_training_profiles_and_copied_reward_pins():
    memory = Memory(10000)
    manager = ResidencyManager(memory)
    cache = register(manager, memory, 'shared', {})
    cache.describe('key', (1, 4, 2))
    manager.register_shared(cache)
    manager.modes.add('fp32')
    encoder = register(manager, memory, 'encoder', {})
    result = register(manager, memory, 'result', {})
    for region in (encoder, result):region.describe('key', (1, 4, 2))
    manager.begin_step()
    manager.before(encoder, 'key', enabled=False)
    with torch.no_grad():
        manager.before(cache, 'key', enabled=False, context=('reward', 0))
        reward_name = manager._name(cache)
        manager.before(cache, 'key', enabled=False, context=('reward', 1))
        assert manager._name(cache) != reward_name
        assert 'nograd' not in manager.candidate_profile(cache, 'key')['name']
        assert "('ntp',)" in manager.candidate_profile(cache, 'key')['name']
    manager.before(cache, 'key', enabled=False, context=('ntp', 0))
    manager.before(cache, 'key', enabled=False, context=('ntp', 0))
    manager.before(result, 'key', enabled=False)
    assert len(manager.invocations) == 5
    assert manager._phase_positions() == {encoder: 0, cache: 3, result: 4}
    producer = register(manager, memory, 'producer', {})
    owner = OwnedReplay(lambda x: x.square())
    cache.entries['key'] = (owner,)
    manager.current.update(((cache, 'key'), (producer, 'kept')))
    manager.reward_copied(cache, 'key', context=('reward', 1))
    assert (cache, 'key') not in manager.current
    assert (producer, 'kept') in manager.current


def test_marginal_evidence_is_bound_to_physical_pool_and_capture_stream():
    from types import SimpleNamespace
    from cuda_runtime.spec import Resources

    memory = Memory(1000)
    manager = ResidencyManager(memory)
    owner = OwnedReplay(lambda x: x.square())
    owner.capture_stream = SimpleNamespace(cuda_stream=17)
    cache = register(manager, memory, 'shared', {'old': (owner,)})
    pool_by_owner = {owner: (12, 1)}
    current = dict(pool=(12, 1), stream=owner.capture_stream)
    manager.by_cache[cache].resources = lambda entry: Resources(
        owner=entry[0], pools=(pool_by_owner[entry[0]],))
    segments = [dict(segment_pool_id=(12, 1), total_size=100, allocated_size=80, address=12000)]
    memory.snapshot = lambda: list(segments)
    cache.describe('new', (1,))
    manager.register_shared(cache, capture_pool_metadata=lambda key: current)
    manager.prepare_inventory()
    name = manager.candidate_profile(cache, 'new')['name']
    manager._standalone_residency[name] = [((1,), 200)]
    manager._standalone_capture[name] = [((1,), 220)]
    evidence = ((1,), (12, 1), 17, 100, 5, 15, 10)
    manager._pool_marginals[name] = [evidence]
    assert manager.candidate_profile(cache, 'new')['retained_bytes'] == 5

    # A hypothetical last-owner retirement must deny reuse without discarding
    # evidence that remains valid when that exchange is vetoed.
    manager._prospective_victims = frozenset(((cache, 'old'),))
    assert manager.candidate_profile(cache, 'new')['retained_bytes'] == 200
    manager._prospective_victims = frozenset()
    assert manager._pool_marginals[name] == [evidence]
    assert manager.candidate_profile(cache, 'new')['retained_bytes'] == 5

    current['stream'] = SimpleNamespace(cuda_stream=18)
    assert manager.candidate_profile(cache, 'new')['retained_bytes'] == 200
    current['stream'] = owner.capture_stream
    assert manager.candidate_profile(cache, 'new')['retained_bytes'] == 5

    # Equal/larger reservation in a replacement pool cannot inherit the old
    # pool's measured near-zero marginal footprint.
    del cache.entries['old']
    replacement = OwnedReplay(lambda x: x.square())
    replacement.capture_stream = owner.capture_stream
    cache.entries['replacement'] = (replacement,)
    pool_by_owner[replacement] = current['pool'] = (99, 1)
    segments[:] = [dict(segment_pool_id=(99, 1), total_size=300,
                        allocated_size=80, address=99000)]
    manager.prepare_inventory()
    profile = manager.candidate_profile(cache, 'new')
    assert profile['capture_storage_context'] == 'standalone'
    assert profile['retained_bytes'] == 200 and profile['capture_peak_bytes'] == 220
    assert name not in manager._pool_marginals
    manager._pool_marginals[name] = [evidence]
    manager.clear_step()
    assert not manager._pool_marginals


def test_inactive_same_stream_pool_credit_and_no_workspace_double_charge():
    from types import SimpleNamespace
    from cuda_runtime.spec import Resources
    memory = Memory(1000)
    manager = ResidencyManager(memory)
    owner = OwnedReplay(lambda x: x.square())
    owner.capture_stream = SimpleNamespace(cuda_stream=17)
    cache = register(manager, memory, 'shared', {'old': (owner,)})
    manager.by_cache[cache].resources = lambda entry: Resources(owner=entry[0], pools=((13, 1),))
    segments = [dict(segment_pool_id=(13, 1), total_size=100, allocated_size=20,
        stream=17, address=13000,
        blocks=[dict(size=20, state='active_allocated'), dict(size=80, state='inactive')])]
    memory.snapshot = lambda: list(segments)
    cache.describe('new', (1,))
    manager.register_shared(cache, capture_pool_metadata=lambda key:
        dict(pool=(13, 1), stream=owner.capture_stream))
    manager.prepare_inventory()
    name = manager.candidate_profile(cache, 'new')['name']
    manager._standalone_residency[name] = [((1,), 200)]
    manager._standalone_capture[name] = [((1,), 220)]
    manager._capture_warmup[name] = [((1,), 40)]
    manager.observations[name] = [((1,), 20)]
    manager._phase_prefix[name] = [((1,), 0)]
    profile = manager.candidate_profile(cache, 'new')
    assert profile['reusable_pool_bytes'] == 80
    assert profile['retained_bytes'] == 120
    assert profile['capture_peak_bytes'] == 140
    assert profile['transient_bytes'] == 20  # 120+20 ==140, not120+140.
    plan = manager.preview_exchange(((cache, 'old'),), ((cache, 'new'),), completed=True)
    assert plan and plan.required_bytes == 220  # Last owner loses all reuse credit.
    segments[0]['stream'] = 99
    manager.prepare_inventory()
    assert manager.candidate_profile(cache, 'new')['reusable_pool_bytes'] == 0


def test_bound_replay_producers_use_actual_training_suffix_not_all_native_peak():
    memory = Memory(1000)
    manager = ResidencyManager(memory)
    producer_owner = OwnedReplay(lambda x: x.square())
    producer = register(manager, memory, 'producer', {'bound': (producer_owner,)})
    producer.describe('bound', (1, 4))
    shared = register(manager, memory, 'shared', {})
    shared.describe('ntp_small', (1, 4, 1))
    shared.describe('capture_large', (1, 4, 3))
    manager.by_cache[shared].dependencies = ('producer',)
    manager.register_shared(shared, capture_pool_metadata=lambda key: None,
                            capture_producer_ids=lambda key: (producer_owner.identity,))
    manager.mode = 'fp32'
    manager.execution['producer'] = ('replay', (1, 4))
    manager._training_requests[shared] = 'ntp_small'
    with manager.training_context(shared):
        name = manager._phase_name(shared, shared.allocations['ntp_small'])
    manager.observations[name] = [((1, 4, 1), 40)]
    manager._phase_prefix[name] = [((1, 4, 1), 2)]
    manager.native_envelope = 180
    manager._standalone_residency[name] = [((1, 4, 3), 140)]
    manager._standalone_capture[name] = [((1, 4, 3), 140)]
    manager._capture_warmup[name] = [((1, 4, 3), 100)]
    manager.prepare_inventory()
    manager.measuring = False
    with manager.readonly_planning():
        profile = manager.candidate_profile(shared, 'capture_large')
        assert profile['phase_envelope_bytes'] == 42
        assert profile['training_capacity'] == (1, 4, 1)
        assert profile['remaining_bytes'] == 40
        assert manager._full_envelope() == 42
        plan = manager.preview_exchange((), ((shared, 'capture_large'),), completed=True)
        assert plan and plan.required_bytes == 180  # 140 retained +40 suffix.
        manager._prospective_victims = frozenset(((producer, 'bound'),))
        assert manager._full_envelope() == 180  # Producer loss invalidates proof.
        manager._prospective_victims = frozenset()
    manager.execution['producer'] = ('native', (1, 4))
    assert manager._full_envelope() == 180
    manager.execution['producer'] = ('replay', (1, 4))
    manager._training_requests[shared] = 'capture_large'
    assert manager._full_envelope() == 180  # Reward-only evidence never fakes NTP.
