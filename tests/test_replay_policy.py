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


@pytest.mark.parametrize('kwargs',[dict(admission_hits=0),dict(admission_hits=33),dict(cooldown=-1)])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):BucketDemand(**kwargs)
