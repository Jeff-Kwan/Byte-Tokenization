from types import SimpleNamespace

import torch
from experiments.backbone_graph import RewardGraphs


def test_training_pools_can_reject_reward_capture_under_its_own_budget(monkeypatch):
    gib=2**30
    cache=RewardGraphs(torch.nn.Linear(1,1),16,cache_gib=16)
    cache.graphs['old']=object()
    cache.pool_bytes['old']=8*gib
    cache.pool_shapes['old']=(56,32768)
    cache.recent.extend(['new']*8)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(total_memory=32*gib))
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[
        dict(total_size=19*gib,segment_pool_id=(1,1)),
        dict(total_size=2*gib,segment_pool_id=(0,0))])
    assert not cache._reserve_for(56,32768,'new')
    assert list(cache.graphs)==['old']  # No training/capture resource destruction.


def test_fallback_releases_reward_pools_before_running_eager(monkeypatch):
    cache=RewardGraphs(None,2)
    cache.graphs.update(a=object(),b=object())
    released=[]
    def evict(key):
        released.append(key)
        del cache.graphs[key]
    monkeypatch.setattr(cache,'_evict',evict)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:released.append('allocator'))
    cache._release_for_fallback()
    assert released==['a','b','allocator'] and not cache.graphs
    cache._release_for_fallback()
    assert len(released)==3


def test_compatible_capacity_keeps_input_layout_and_zero_slot_branch():
    cache=RewardGraphs(None,4)
    def key(rows,slots,ablate=False,dtype=torch.float32):
        return (((torch.device('cuda'),torch.int64,(2,128)),
                 (torch.device('cuda'),dtype,(2,1,128,64)),
                 (torch.device('cuda'),torch.int64,(rows,)),
                 (torch.device('cuda'),torch.bool,(rows,128))),slots,ablate)
    small,big=key(4,128),key(8,256)
    cache.graphs.update({small:object(),big:object()})
    assert cache._compatible_key(key(2,64),2)==small
    assert cache._compatible_key(key(6,128),6)==big
    assert cache._compatible_key(key(9,128),9) is None
    assert cache._compatible_key(key(2,0),2) is None
    assert cache._compatible_key(key(2,64,True),2) is None
    assert cache._compatible_key(key(2,64,dtype=torch.bfloat16),2) is None


def test_retained_fallback_preserves_cache_with_workspace_headroom(monkeypatch):
    cache=RewardGraphs(torch.nn.Linear(1,1),4)
    cache.graphs['hot']=object()
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(16*2**30,32*2**30))
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda device:4*2**30)
    monkeypatch.setattr(torch.cuda,'memory_allocated',lambda device:4*2**30)
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[])
    cache._fallback_headroom(32,32768,64)
    assert list(cache.graphs)==['hot']


def test_private_pool_slack_is_not_fallback_workspace(monkeypatch):
    cache=RewardGraphs(torch.nn.Linear(1,1),4)
    cache.graphs['cold']=object();cache.pool_bytes['cold']=4*2**30
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda device:(1*2**30,32*2**30))
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[dict(total_size=8*2**30,active_size=0,segment_pool_id=(1,1),device=None)])
    released=[]
    def evict(key):released.append(key);del cache.graphs[key]
    monkeypatch.setattr(cache,'_evict',evict)
    monkeypatch.setattr(torch.cuda,'empty_cache',lambda:None)
    cache._fallback_headroom(32,32768,64)
    assert released==['cold'] and cache.pressure_releases==1


def test_savings_scheduler_preserves_coverage_and_rejects_unprofitable_specialization():
    from experiments.replay_capacity import SavingsScheduler
    schedule=SavingsScheduler(lambda k:0,lambda k:(k,),lambda k:k)
    for key in [10]*100+[50]*32:schedule.observe(key)
    schedule.times={(10,False):10.,(10,True):1.,(30,True):3.,(40,True):4.,
                    (50,False):30.,(50,True):5.}
    schedule.capture_ms=10.
    # Large graph covers the recurrent dense demand; intermediate graphs add
    # no coverage while the small graph preserves cheap sparse execution.
    victims=schedule.plan(50,[10,30,40],{10:1,30:3,40:4},required=4)
    assert victims and 10 not in victims
    assert sum({10:1,30:3,40:4}[v] for v in victims)>=4
    schedule.capture_ms=1e6
    assert schedule.plan(10,[50],{50:5}) is None
    schedule.capture_ms=10.;schedule.last_change=schedule.clock
    assert schedule.plan(50,[10,30,40],{10:1,30:3,40:4},required=4) is None


def test_coverage_admission_scored_without_separate_reward_byte_limit(monkeypatch):
    cache=RewardGraphs(torch.nn.Linear(1,1),4,cache_policy='coverage')
    cache.pool_bytes['old']=1024;cache.pool_shapes['old']=(4,32)
    cache.graphs['old']=object()
    cache.scheduler=SimpleNamespace(plan=lambda *args:None)
    monkeypatch.setattr(torch.cuda,'get_device_properties',lambda device:SimpleNamespace(total_memory=32*2**30))
    monkeypatch.setattr(torch.cuda,'memory_snapshot',lambda:[])
    assert not cache._reserve_for(4,64,'new')
    assert list(cache.graphs)==['old']


def test_generic_stage_cache_hit_has_no_attention_scheduler_dependency(monkeypatch):
    from experiments.backbone_graph import CoarseBackboneGraphs
    scale=torch.nn.Identity().train()
    cache=CoarseBackboneGraphs(SimpleNamespace(stages=[scale]),convolutional=True)
    value=SimpleNamespace(device=torch.device('cpu'),dtype=torch.bfloat16,
        shape=(2,32,4),is_cuda=True,requires_grad=True)
    cache._graphs[0][(value.device,value.dtype,value.shape)]=lambda x:'replayed'
    monkeypatch.setattr(torch,'is_autocast_enabled',lambda *args:True)
    monkeypatch.setattr(torch,'get_autocast_dtype',lambda *args:torch.bfloat16)
    assert cache._run(0,value)=='replayed'


def test_scoring_horizon_and_measured_replay_ratio():
    from experiments.replay_capacity import SavingsScheduler
    score=SavingsScheduler(lambda k:0,lambda k:(k,),lambda k:k)
    assert score.horizon==score.requests.maxlen==256
    score.times[(10,False)]=12.
    assert score.estimate(10,True)==12.*.65
    score.record_timing(10,True,6.)
    assert score.ratio_updates==1
    assert abs(score.replay_eager_ratio-.62)<1e-8
    score.times[(10,True)]=8.
    assert score.estimate(20,True)==16.  # Empirical replay evidence can extrapolate.
