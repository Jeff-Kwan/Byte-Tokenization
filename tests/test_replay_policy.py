"""Policy contract tests use opaque keys and no GPU/model fixtures."""
import pytest
from cuda_runtime.replay_policy import Demand, smallest_compatible


def test_generic_capacity_matching_preserves_semantics():
    keys=[('a',4,1024),('a',8,2048),('b',4,512)]
    choose=lambda signature,minimum:smallest_compatible(keys,signature,minimum,
        lambda k:k[0],lambda k:k[1:],lambda k:k[1]*k[2])
    assert choose('a',(3,900))==keys[0]
    assert choose('a',(5,900))==keys[1]
    assert choose('b',(3,900)) is None


def test_configurable_admission_eviction_and_recapture():
    policy=Demand(admission_hits=2,history_size=4,cooldown=3)
    assert not policy.observe('small')
    assert policy.observe('small')
    policy.captured();policy.accessed('small')
    assert not policy.observe('large')
    assert not policy.observe('large')
    assert policy.observe('large')
    policy.captured();policy.accessed('large')
    policy.forget('small')
    assert 'small' not in policy.access
    # Eviction does not impose a permanent blacklist.
    for _ in range(2):assert not policy.observe('small')
    assert policy.observe('small')
    policy.reset()
    assert not policy.recent and not policy.access and policy.clock==0


def test_compatible_service_counts_as_use_and_old_regimes_can_return():
    policy=Demand(admission_hits=2,history_size=4,cooldown=0)
    for _ in range(4):
        policy.observe(20)
        policy.accessed(40)  # Capacity40 repeatedly serves requested capacity20.
    assert policy.victim([40,20])==20
    policy.forget(20)
    # Once demand changes, the formerly hot graph becomes the LRU victim.
    for _ in range(4):
        policy.observe(10)
        policy.accessed(10)
    assert policy.victim([40,10])==40
    policy.forget(40)
    assert not policy.observe(40)
    assert policy.observe(40)  # No permanent ban after retirement.


@pytest.mark.parametrize('kwargs',[dict(admission_hits=0),dict(admission_hits=33),dict(cooldown=-1)])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):Demand(**kwargs)



def test_constant_demand_wakes_at_admission_eligibility():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy = EconomicPolicy()
    accepted = None
    for step in range(65):
        policy.begin_step(step)
        token = policy.observe('region', 'shape', (1,), native_cost=5.,
                               replay_cost=4., capture_cost=1.)
        plans = policy.propose((), feasible=lambda target: tuple(target),
                               generation=0, remaining=2000-step)
        if plans:
            accepted = step
            break
    assert accepted == 32
    assert plans[0].additions == frozenset((token,))


def test_physical_revalidation_preserves_payback_and_refusal_invalidates_it():
    from cuda_runtime.replay_policy import EconomicPolicy
    first = []
    for changing in (False, True):
        policy = EconomicPolicy()
        for step in range(1000):
            policy.begin_step(step)
            token = policy.observe('region', 'shape', (1,), native_cost=5.,
                                   replay_cost=4., capture_cost=650.)
            plans = policy.propose((), feasible=lambda target: tuple(target),
                generation=step//32 if changing else 0, remaining=10000-step)
            if plans:
                first.append(step)
                break
    assert first == [608, 608]
    target = frozenset((token,))
    policy.begin_step(640)
    policy.observe(*token, (1,))
    assert not policy.propose((), feasible=lambda target: None,
                              generation='denied', remaining=10000)
    assert target not in policy.investments and policy.next_review is None


def test_capture_opportunity_is_distinct_from_compatible_replay():
    from cuda_runtime.replay_policy import EconomicPolicy
    outcomes = []
    for covering in (False, True):
        policy = EconomicPolicy(max_keys=1,
            capture_opportunity=(lambda request, candidate: policy._compatible(request, candidate))
                                if covering else None)
        policy.begin_step(0)
        for _ in range(4):
            large = policy.observe('region', 'large', (2,), native_cost=0.,
                                   replay_cost=1., capture_cost=.1)
        policy.begin_step(1)
        for _ in range(4):
            small = policy.observe('region', 'small', (1,), native_cost=5.,
                                   replay_cost=2., capture_cost=.1)
        assert large not in policy.history_rows and policy._compatible(small, large)
        plans = policy.propose((), feasible=lambda target: tuple(target), remaining=1000)
        outcomes.append(any(large in plan.additions for plan in plans))
    assert outcomes == [False, True]


def test_native_choice_preserves_resident_metadata_and_semantics():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy = EconomicPolicy()
    request = policy.observe('region', 'small', (1,), ('binding',),
                             native_cost=2., replay_cost=3., capture_cost=1.)
    provider = policy.describe('region', 'large', (2,), ('binding',),
                               native_cost=4., replay_cost=3., capture_cost=1.)
    policy.sync_resident((provider,))
    assert policy.cost_for(*request) == (2., None)
    assert policy.resident == frozenset((provider,))
    policy.describe(*provider, (2,), ('binding',), native_cost=4., replay_cost=1., capture_cost=1.)
    assert policy.cost_for(*request) == (1., provider)
    policy.observe(*request, (1,))
    assert policy.descriptions[request].semantic == ('binding',)


def test_paired_exchange_scores_lost_incumbent_service_and_reuses_order():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy = EconomicPolicy()
    a = policy.describe('a', 'shape', (1,), native_cost=5., replay_cost=1., capture_cost=.1)
    b = policy.describe('b', 'shape', (1,), native_cost=6., replay_cost=0., capture_cost=.1)
    c = policy.describe('c', 'shape', (1,), native_cost=6., replay_cost=0., capture_cost=.1)
    for step in range(64):
        policy.begin_step(step)
        policy.observe(*a, (1,))
        policy.observe(*(b if step % 2 else c), (1,))
    def feasible(target):
        if sum(2 if token == a else 1 for token in target) > 2:
            return None
        return tuple(token for token in (c, b) if token in target-{a})
    plans = policy.propose((a,), feasible=feasible, force=True, remaining=1000)
    assert plans and plans[0].target == frozenset((b, c))
    assert plans[0].order == (c, b) and plans[0].net_savings > 0


def test_unknown_cost_and_fixed_region_cannot_admit_optional_capture():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy = EconomicPolicy()
    incumbent = policy.describe('fixed', 'old', (1,), native_cost=5., replay_cost=1., capture_cost=1.)
    for step in range(8):
        policy.begin_step(step)
        policy.observe('fixed', 'new', (2,), native_cost=5., replay_cost=0., capture_cost=1.)
        policy.observe('dynamic', 'unknown', (1,), native_cost=5., replay_cost=0.)
    assert not policy.propose((incumbent,), fixed=(incumbent,),
        feasible=lambda target: tuple(target-{incumbent}), remaining=1000)


def test_bounded_identity_metadata():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy = EconomicPolicy(max_keys=4)
    for step in range(80):
        policy.begin_step(step)
        policy.observe('region', step, (1,), native_cost=5., replay_cost=1., capture_cost=1.)
        policy.sync_resident(())
    assert len(policy.history_rows) <= 4 and len(policy.descriptions) <= 36


def test_shared_roles_use_one_provider_with_distinct_service_costs():
    from cuda_runtime.replay_policy import EconomicPolicy, RoleRequest
    policy=EconomicPolicy(role_costs=lambda region,size:{'reward':(2.,4.),'ntp':(5.,1.)})
    small=policy.describe('shared','small',(1,),('binding',),native_cost=5.,replay_cost=1.,capture_cost=.1)
    large=policy.describe('shared','large',(2,),('binding',),native_cost=5.,replay_cost=1.,capture_cost=.1)
    # Descriptions without residency or real demand are intentionally pruned.
    policy.observe(*small,(1,),role='reward')
    policy.sync_resident((large,))
    assert policy.cost_for_request(RoleRequest(small,'reward'))==(2.,None)
    assert policy.cost_for_request(RoleRequest(small,'ntp'))==(1.,large)
    assert policy.resident==frozenset((large,))


def test_role_calls_share_admission_and_charge_capture_once():
    from cuda_runtime.replay_policy import EconomicPolicy
    policy=EconomicPolicy(interval=1,role_costs=lambda region,size:{'reward':(6.,1.),'ntp':(5.,1.)})
    token=policy.describe('shared','shape',(1,),native_cost=5.,replay_cost=1.,capture_cost=.1)
    for step,role in enumerate(('reward','ntp','reward','ntp')):
        policy.begin_step(step)
        policy.observe(*token,(1,),role=role)
        plans=policy.propose((),feasible=lambda target:tuple(target),remaining=1000)
        assert bool(plans)==(step==3)
    assert policy.calls['shared']==4 and policy.counts['shared'][token]==4
    assert len(policy.history_rows)==2
    assert plans[0].additions==frozenset((token,)) and plans[0].transition_cost==.1
