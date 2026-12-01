from types import SimpleNamespace

import torch
from experiments.backbone_graph import RewardGraphs


def test_borrowed_storage_is_not_new_reward_cache_overhead():
    from experiments.reward_cache_budget import cache_footprint
    x=torch.zeros(8)
    entries={'first':(None,(x,)), 'second':(None,(x.view(2,4),))}
    assert cache_footprint({},entries)['static_input_bytes']==x.untyped_storage().nbytes()
    borrowed={(x.device,x.untyped_storage().data_ptr())}
    assert cache_footprint({},entries,borrowed)['static_input_bytes']==0


def test_other_training_pools_do_not_impose_a_hardware_fraction(monkeypatch):
    gib=2**30
    cache=RewardGraphs(torch.nn.Linear(1,1),16,cache_gib=16)
    cache.graphs['old']=(None,())
    cache.pool_bytes['old']=8*gib;cache.pool_shapes['old']=(56,32768)
    def forbidden(*args,**kwargs):raise AssertionError('no hardware fraction limit')
    monkeypatch.setattr(torch.cuda,'get_device_properties',forbidden)
    monkeypatch.setattr(torch.cuda,'memory_snapshot',forbidden)
    assert cache._reserve_for(56,32768,'new')
    assert list(cache.graphs)==['old']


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


def test_eager_work_has_no_guessed_workspace_ceiling_or_oom_retry(monkeypatch):
    import pytest
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.w=torch.nn.Parameter(torch.ones(()));self.stages=[torch.nn.Identity()]*2
            self.post=None;self.calls=0;self.oom=False
        @staticmethod
        def coarse_slots(n,length,grid):return n
        def _packed_route_objective(self,tokens,fine,rows,masks,*args,**kwargs):
            self.calls+=1
            if self.oom:raise torch.OutOfMemoryError('diagnostic actual allocation failure')
            return None,masks[:,None].float()
    model=Model();cache=RewardGraphs(model,0)
    def forbidden(*args,**kwargs):raise AssertionError('no guessed hardware workspace')
    monkeypatch.setattr(torch.cuda,'mem_get_info',forbidden)
    monkeypatch.setattr(torch.cuda,'memory_snapshot',forbidden)
    tokens=torch.zeros(1,8,dtype=torch.long);fine=torch.zeros(1,1,8,4);rows=torch.zeros(1,dtype=torch.long);masks=torch.ones(1,8,dtype=torch.bool)
    key=(tuple((t.device,t.dtype,t.shape) for t in (tokens,fine,rows,masks)),0,False)
    cache.graphs[key]=(None,())
    out=cache(tokens,fine,rows,masks,False,emission_count=8)
    assert out.shape==(1,1,8) and key in cache.graphs
    model.oom=True;before=model.calls
    with pytest.raises(torch.OutOfMemoryError):cache(tokens,fine,rows,masks,False,emission_count=8)
    assert model.calls==before+1






def test_generic_stage_cache_hit_has_no_attention_scheduler_dependency(monkeypatch):
    from experiments.backbone_graph import CoarseBackboneGraphs
    scale=torch.nn.Identity().train()
    cache=CoarseBackboneGraphs(SimpleNamespace(stages=[scale]))
    value=SimpleNamespace(device=torch.device('cpu'),dtype=torch.bfloat16,
        shape=(2,32,4),is_cuda=True,requires_grad=True)
    cache._graphs[0][(value.device,value.dtype,value.shape)]=lambda x:'replayed'
    monkeypatch.setattr(torch,'is_autocast_enabled',lambda *args:True)
    monkeypatch.setattr(torch,'get_autocast_dtype',lambda *args:torch.bfloat16)
    assert cache._run(0,value)=='replayed'
