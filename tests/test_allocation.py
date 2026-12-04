"""Focused production coordinator contracts; no CUDA/model construction."""
from types import SimpleNamespace

from cuda_runtime.allocation import ReplayAllocation
from cuda_runtime.cache import ReplayCache
from cuda_runtime.residency import ResidencyManager
from tests.test_residency import Memory


def fixture(native=1., replay=2.):
    manager = ResidencyManager(Memory(free=10000))
    cache = ReplayCache()
    manager.register(cache, 'predictor', lambda key: cache.allocations[key].capacity,
                     lambda key: cache.entries.pop(key))
    cache.describe('shape', (1, 4, 2))
    entry = object()
    cache.entries['shape'] = entry
    costs = SimpleNamespace(values={}, get=lambda name, shape: (native, replay, 1.),
                            retire=lambda name: 0.)
    runtime = ReplayAllocation(manager, (cache,), costs, horizon=1000)
    runtime.policy.begin_step(0)
    return manager, cache, runtime, entry


def test_memory_managed_allocation_can_add_beyond_four_resident_graphs():
    manager, cache, runtime, _ = fixture(native=5., replay=1.)
    for i in range(5):
        key = f'resident-{i}'
        cache.describe(key, (1, 4, i+1))
        cache.entries[key] = object()
    cache.describe('larger', (1, 4, 8))
    manager.native_envelope = 20
    manager.capture_residency['predictor'] = [((1, 4, 8), 80)]
    manager.capture_observations['predictor'] = [((1, 4, 8), 100)]
    manager._capture_transients['predictor'] = [((1, 4, 8), 20)]
    manager.observations['predictor'] = [((1, 4, 8), 20)]
    manager._phase_prefix['predictor'] = [((1, 4, 8), 0)]
    manager.prepare_inventory()
    incumbent = runtime._tokens()
    plan = runtime._preview(incumbent | {(cache, 'larger')})
    assert cache.limit is None and plan and not plan.victims
    assert manager.execute_exchange(plan)
    assert len(cache.entries) == 6 and cache.evictions == 0
    # No count cap does not imply bypassing capture/backward headroom.
    manager.memory.free = 20
    manager.prepare_inventory()
    refused = runtime._preview(incumbent | {(cache, 'larger')})
    assert not refused and refused.reason == 'capture_headroom'
    assert len(cache.entries) == 6 and cache.evictions == 0


def test_explicit_native_keeps_exact_resident_visible_and_accounted():
    manager, cache, runtime, entry = fixture()
    assert cache.resolve('shape', False) is None
    assert cache.entries == {'shape': entry}
    assert (cache, 'shape') in runtime._tokens()
    assert not cache.allow_capture('shape')
    assert runtime.stats()['native_reasons'][0]['reason'] == 'cost_based_bypass'


def test_compatible_replay_uses_requested_demand_and_preserves_service():
    manager, cache, runtime, entry = fixture(native=3., replay=1.)
    cache.describe('small', (1, 4, 1))
    runtime.policy.describe(cache, 'shape', (1, 4, 2), 'context',
                           native_cost=3., replay_cost=1., capture_cost=1.)
    signature = lambda key: 'context'
    for _ in range(4):
        admit = cache.observe('small')
    assert cache.resolve('small', admit, signature=signature, minimum=(1,),
        capacity=lambda key: (cache.allocations[key].capacity[-1],), cost=lambda key: 1) == 'shape'
    assert cache.demand.recent.count('small') == 4
    assert cache.entries == {'shape': entry}
    assert cache.compatible_hits == 1


def test_unchanged_boundary_exits_before_inventory_and_state_index_invalidates():
    manager, cache, runtime, _ = fixture()
    state = runtime._tokens()
    assert runtime._tokens() is state
    cache.entries['other'] = object()
    assert runtime._tokens() != state
    runtime.source_generation = ()
    runtime.policy.last_check = 0
    def forbidden():
        raise AssertionError('no-op boundary rebuilt physical inventory')
    manager.completed_inventory = forbidden
    runtime.boundary()
    assert not runtime.events


def test_refused_exchange_reuses_evidence_and_wakes_on_expiry_or_physical_change():
    manager, cache, runtime, _ = fixture(native=5., replay=1.)
    cache.describe('new', (1, 4, 3))
    manager.memory.free = 20
    manager.native_envelope = 20
    manager.capture_residency['predictor'] = [((1, 4, 3), 80)]
    manager.capture_observations['predictor'] = [((1, 4, 3), 100)]
    manager._capture_transients['predictor'] = [((1, 4, 3), 20)]
    manager.observations['predictor'] = [((1, 4, 3), 20)]
    manager._phase_prefix['predictor'] = [((1, 4, 3), 0)]
    manager.prepare_inventory()
    target = frozenset(((cache, 'new'),))
    first = runtime._preview(target)
    assert not first and first.reason == 'capture_headroom'
    checks = manager.exchange_checks
    generation = runtime._refusal_generation
    for step in (1, 32, 63):
        manager.step_clock = step
        assert runtime._preview(target) is first
    assert manager.exchange_checks == checks
    assert runtime._refusal_generation == generation
    assert cache.entries and manager.memory.syncs == 0
    event = runtime.events[-1]
    assert event['reason'] == 'capture_headroom'
    assert event['details']['failure']['capacity'] == (1, 4, 3)
    assert event['retry_at'] == 64
    manager.step_clock = 64
    assert not runtime._preview(target)
    assert manager.exchange_checks == checks + 1
    assert runtime._refusal_generation == generation + 1
    manager.memory.free = 1000
    manager.prepare_inventory()  # A genuine observed improvement permits retry.
    feasible = runtime._preview(target)
    assert feasible
    assert manager.exchange_checks == checks + 2
    assert runtime._refusal_generation == generation + 2
    manager.memory.free = 20  # Fresh execution evidence can contradict preview.
    assert not manager.execute_exchange(feasible)
    failure = manager.last_exchange_failure
    assert failure is not None and failure.reason == 'capture_headroom'
    assert failure.details['failure']['capacity'] == (1, 4, 3)
    runtime._remember_refusal(target, failure)
    assert runtime._preview(target) is failure
    assert cache.entries and manager.memory.syncs == 0


def test_refusal_protection_wakeup_includes_non_autograd_serving_pins():
    manager, cache, runtime, _ = fixture(native=5., replay=1.)
    cache.describe('new', (1, 4, 3))
    manager.prepare_inventory()
    target = frozenset(((cache, 'new'),))
    manager.current.add((cache, 'shape'))
    refused = runtime._preview(target, completed=False)
    assert not refused and refused.reason == 'serving_owner'
    assert runtime._preview(target, completed=False) is refused
    checks = manager.exchange_checks
    manager.current.clear()  # No owner.in_use change: this was a serving pin.
    assert runtime._preview(target, completed=False)
    assert manager.exchange_checks == checks + 1
    assert cache.entries and manager.memory.syncs == 0



def test_refusal_is_scoped_to_completed_phase_and_first_capture_order():
    manager, cache, runtime, _ = fixture(native=5., replay=1.)
    cache.describe('new', (1, 4, 3))
    manager.prepare_inventory()
    target = frozenset(((cache, 'new'),))
    manager.current.add((cache, 'shape'))
    refused = runtime._preview(target, first=(cache, 'new'), completed=False)
    assert not refused and refused.reason == 'serving_owner'
    assert runtime._preview(target, first=(cache, 'new'), completed=False) is refused
    # The same serving pins do not prohibit completed-boundary retirement.
    assert runtime._preview(target, completed=True)
    assert manager.current == {(cache, 'shape')}
    assert runtime._request_refusal((cache, 'new'), target) is not None
    assert runtime._request_refusal((cache, 'shape'), target) is None

    # A headroom refusal for A-first must not suppress a feasible B-first order.
    manager.current.clear()
    peer = ReplayCache(4)
    manager.register(peer, 'peer', lambda key: peer.allocations[key].capacity,
                     lambda key: peer.entries.pop(key))
    runtime = ReplayAllocation(manager, (cache, peer), runtime.costs, horizon=1000)
    peer.describe('new', (1, 4, 3))
    manager.memory.free = 300
    manager.native_envelope = 100
    manager._last_phase_order = (cache, peer)
    for region, prefix, remaining in ((cache, 0, 100), (peer, 20, 80)):
        name = region.residency_name
        shape = (1, 4, 3)
        manager.capture_residency[name] = [(shape, 100)]
        manager.capture_observations[name] = [(shape, 195)]
        manager._capture_transients[name] = [(shape, 95)]
        manager.observations[name] = [(shape, remaining)]
        manager._phase_prefix[name] = [(shape, prefix)]
    manager.prepare_inventory()
    target = frozenset(((cache, 'new'), (peer, 'new')))
    denied = runtime._preview(target, first=(cache, 'new'), completed=True)
    assert not denied and denied.reason == 'capture_headroom'
    checks = manager.exchange_checks
    assert runtime._preview(target, first=(cache, 'new'), completed=True) is denied
    assert manager.exchange_checks == checks
    feasible = runtime._preview(target, first=(peer, 'new'), completed=True)
    assert feasible and feasible.witness == ((peer, 'new'), (cache, 'new'))
    assert manager.exchange_checks == checks + 1 and manager.memory.syncs == 0


def test_refused_larger_target_does_not_block_feasible_single_capture():
    manager = ResidencyManager(Memory(free=200))
    first, peer, fixed = (ReplayCache(4) for _ in range(3))
    for cache, name in ((first, 'first'), (peer, 'peer'), (fixed, 'fixed')):
        manager.register(cache, name, lambda key: (1, 4, 3),
                         lambda key, cache=cache: cache.entries.pop(key))
        cache.describe('new', (1, 4, 3))
    fixed.entries['new'] = object()
    costs = SimpleNamespace(values={}, get=lambda name, shape: (5., 1., 1.),
                            retire=lambda name: 0.)
    runtime = ReplayAllocation(manager, (first, peer), costs, horizon=1000)
    manager.native_envelope = 20
    for cache, retained in ((first, 80), (peer, 160)):
        name, shape = cache.residency_name, (1, 4, 3)
        manager.capture_residency[name] = [(shape, retained)]
        manager.capture_observations[name] = [(shape, retained+20)]
        manager._capture_transients[name] = [(shape, 20)]
        manager.observations[name] = [(shape, 20)]
        manager._phase_prefix[name] = [(shape, 0)]
    manager.prepare_inventory()
    token = (first, 'new')
    larger = frozenset((token, (peer, 'new')))
    refused = runtime._preview(larger, first=token, completed=False)
    assert not refused and refused.reason == 'capture_headroom'
    checks = manager.exchange_checks
    assert runtime._request_refusal(token, larger)['plan'] is refused
    assert manager.exchange_checks == checks  # Matching exchange keeps backoff.

    smaller = frozenset((token,))
    runtime.pending = dict(target=smaller, order=(token,), created=manager.step_clock)
    assert runtime._request_refusal(token) is None
    assert runtime._consume_capture(first, 'new')
    assert first.allow_capture('new') and fixed.entries
    assert runtime._preview(larger, first=token, completed=False) is refused
    assert manager.memory.syncs == 0


def role_fixture():
    manager=ResidencyManager(Memory(free=100000))
    cache=ReplayCache(4)
    cache.describe('reward-only',(2,128,64),semantic=('training-binding',))
    cache.describe('other',(2,128,64),semantic=('other-binding',))
    manager.register(cache,'shared',lambda key:cache.allocations[key].capacity,
                     lambda key:cache.entries.pop(key))
    manager.register_shared(cache)
    costs=SimpleNamespace(values={},retire=lambda name:0.,
        get=lambda name,shape,role=None:(6.,2.,.1) if role=='reward' else (5.,1.,.1))
    runtime=ReplayAllocation(manager,(cache,),costs,horizon=1000,
        request_roles={cache:('reward','ntp')},capture_context=manager.training_context)
    runtime.begin_step()
    return manager,cache,runtime


def test_reward_demand_never_captures_preparation_never_observes():
    manager,cache,runtime=role_fixture()
    for i in range(4):
        assert runtime.record_request(cache,'reward-only','reward',invocation=i,
                                      signature=lambda key:('training-binding',)) is None
    assert cache.requests==4 and not cache.entries and cache.approved is None
    plans=runtime.policy.propose((),feasible=lambda target:tuple(target),force=True,remaining=1000)
    assert plans and plans[0].additions==frozenset(((cache,'reward-only'),))
    runtime.pending=dict(target=plans[0].target,order=plans[0].order,created=manager.step_clock)
    before=(cache.requests,runtime.policy.calls[cache],dict(runtime.policy.history_rows))
    assert not runtime.prepare_capture(cache,'other')
    manager.prepare_inventory()
    assert runtime.prepare_capture(cache,'reward-only')
    assert before==(cache.requests,runtime.policy.calls[cache],dict(runtime.policy.history_rows))
    assert cache.allow_capture('reward-only') and not cache.entries


def test_ntp_record_only_has_no_service_or_inventory_work():
    manager,cache,runtime=role_fixture()
    def forbidden(*args,**kwargs):
        raise AssertionError('record-only NTP performed execution/reservation work')
    manager.before=forbidden
    manager.prepare_inventory=forbidden
    runtime.record_request(cache,'reward-only','ntp',select=False,invocation=2)
    assert cache.requests==1 and runtime.role_calls['ntp']==1
    assert manager._training_requests[cache]=='reward-only'


def test_zero_training_prefix_is_observed_once_without_backward_coverage():
    import torch
    manager,cache,runtime=role_fixture()
    cache.describe('positive',(2,128,64),semantic=('positive',))
    cache.describe('zero',(2,128,0),semantic=('zero',))
    positive=cache.allocations['positive']
    manager.observations[manager._phase_name(cache,positive)]=[((2,128,64),100)]
    with torch.no_grad():
        manager.observations[manager._phase_name(cache,positive)]=[((2,128,64),100)]
    manager.modes.add('fp32');manager.begin_step()
    for i in range(4):
        with torch.no_grad():
            runtime.record_request(cache,'zero','reward',invocation=i,signature=lambda key:key)
    assert not manager.measuring
    profile=manager.candidate_profile(cache,'zero')
    assert profile['prefix_bytes'] is None and 'nograd' not in profile['name'].split('|')
    observations=dict(manager.observations)
    before=cache.requests;queries=manager.memory.queries
    assert runtime.observe_preparation(cache,'zero')
    assert manager.candidate_profile(cache,'zero')['prefix_bytes'] is not None
    assert not runtime.observe_preparation(cache,'zero')
    assert manager.memory.queries==queries+1
    assert cache.requests==before and manager.observations==observations


def prefix_fixture(capture):
    manager, cache, runtime = role_fixture()
    runtime.remaining = 5000
    runtime.costs.get = lambda name, shape, role=None: (
        (2., 1., capture) if role == 'reward' else (1., 1., capture))
    manager.modes.add('fp32')
    manager.begin_step()
    return manager, cache, runtime


def observe_roles(manager, cache, runtime, step, rewards):
    manager.step_clock = step
    runtime.begin_step()
    for role in (*('reward',)*rewards, 'ntp'):
        cache.observe('reward-only')
        runtime.policy.observe(cache, 'reward-only', (2, 128, 64),
            ('training-binding',), native_cost=1., replay_cost=1.,
            capture_cost=runtime.costs.get('shared', (2, 128, 64))[2], role=role)


def test_training_prefix_uses_combined_reward_demand_without_another_search():
    manager, cache, runtime = prefix_fixture(capture=300.)
    for step in range(1, 9):
        observe_roles(manager, cache, runtime, step, rewards=2)
    plans = runtime.policy.propose((), feasible=lambda target: tuple(target),
                                   force=True, remaining=1000)
    assert plans and plans[0].net_savings > 0.
    assert 256 < runtime.policy.margin*300.  # No individual call repays this.
    # Prefix evidence is needed even before a physically feasible pending plan
    # exists. Observation must aggregate both rewards, without another search.
    runtime.policy.propose = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('prefix observation performed allocation search'))
    calls = cache.requests
    queries = manager.memory.queries
    assert runtime.pending is None and runtime.observe_preparation(cache, 'reward-only')
    assert not runtime.observe_preparation(cache, 'reward-only')
    assert manager.memory.queries == queries+1 and cache.requests == calls


def test_training_prefix_honors_extended_payback_and_pending_approval():
    manager, cache, runtime = prefix_fixture(capture=650.)
    for step in range(1, 5):
        observe_roles(manager, cache, runtime, step, rewards=1)
    # Missing prefix evidence can itself veto feasibility, before an investment
    # is recorded. Observation must bootstrap this extended-payback case.
    def feasible(target):
        return tuple(target) if manager.candidate_profile(cache, 'reward-only')['prefix_bytes'] is not None else None
    assert not runtime.policy.propose((), feasible=feasible, force=True, remaining=4996,
                                      generation=manager.estimate_epoch)
    assert not runtime.policy.investments
    assert runtime.observe_preparation(cache, 'reward-only')
    for step in range(5, 1000):
        observe_roles(manager, cache, runtime, step, rewards=1)
        plans = runtime.policy.propose((), feasible=lambda target: tuple(target),
                                       remaining=runtime.remaining-step,
                                       generation=manager.estimate_epoch)
        if plans:
            break
    assert plans and plans[0].horizon > 256
    assert runtime.policy.preparation_worthwhile((cache, 'reward-only'), runtime.remaining-step)

    manager, cache, runtime = prefix_fixture(capture=650.)
    runtime.remaining = 100
    for step in range(1, 5):
        observe_roles(manager, cache, runtime, step, rewards=1)
    epoch = manager.estimate_epoch
    assert not runtime.observe_preparation(cache, 'reward-only')
    runtime.pending = dict(target=frozenset(((cache, 'reward-only'),)))
    assert manager.estimate_epoch == epoch
    assert runtime.observe_preparation(cache, 'reward-only')
