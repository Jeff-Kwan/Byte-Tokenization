"""Policy contract tests use opaque keys and no GPU/model fixtures."""
import pytest
from cuda_runtime.replay_policy import BucketDemand, smallest_compatible


def test_generic_capacity_matching_preserves_semantics():
    keys=[('a',4,1024),('a',8,2048),('b',4,512)]
    choose=lambda signature,minimum:smallest_compatible(keys,signature,minimum,
        lambda k:k[0],lambda k:k[1:],lambda k:k[1]*k[2])
    assert choose('a',(3,900))==keys[0]
    assert choose('a',(5,900))==keys[1]
    assert choose('b',(3,900)) is None


def test_configurable_admission_eviction_and_recapture():
    policy=BucketDemand(admission_hits=2,history_size=4,cooldown=3)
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
    policy=BucketDemand(admission_hits=2,history_size=4,cooldown=0)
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
    with pytest.raises(ValueError):BucketDemand(**kwargs)


def test_recent_requirement_veto_expires_without_changing_admission():
    p=BucketDemand(cooldown=0)
    p.observe('victim')
    for _ in range(63):p.observe('candidate')
    assert p.was_required('victim') and p.recent.count('candidate')==32
    assert p.observe('candidate')
    assert not p.was_required('victim')
    assert p.recent.count('candidate')==32
