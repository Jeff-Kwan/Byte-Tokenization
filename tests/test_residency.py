import pytest
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.residency import ResidencyManager,CudaMemory,NativeStep
from cuda_runtime.spec import Resources

class Memory:
    def __init__(self,free=0):self.free=free;self.a=10;self.p=10;self.syncs=0;self.queries=0
    def allocated(self):return self.a
    def peak(self):return self.p
    def reset_segment(self):self.p=self.a
    def snapshot(self):return []
    def available(self,snapshot):self.queries+=1;return self.free
    def synchronize(self):self.syncs+=1
    def collect(self):pass

def register(manager,memory,name,entries):
    c=ReplayCache(8);c.entries.update(entries)
    def release(key):del c.entries[key];c.demand.forget(key);memory.free+=100
    def resources(entry):
        owner=entry[0] if isinstance(entry[0],OwnedReplay) else None
        return Resources(owner=owner,dependencies=owner.producers if owner else (),
            tensors=getattr(owner,'static_inputs',()) if owner else (entry[1] if len(entry)>1 else ()))
    manager.register(c,name,lambda k:(1,k if isinstance(k,int) else 1),release,resources=resources)
    return c

def test_global_pressure_reclaims_below_local_caps_and_not_on_hits():
    mem=Memory();m=ResidencyManager(mem)
    a=register(m,mem,'a',{'old':(object(),)})
    b=register(m,mem,'b',{'recent':(object(),)})
    b.demand.observe('recent');m.access[(b,'recent')]=2
    assert m.ensure(180) and not a.entries and not b.entries
    assert m.reclaims==2
    before=mem.syncs;assert m.ensure(20);assert mem.syncs==before
    c=register(m,mem,'hit',{'hit':(object(),)})
    m.modes.add('fp32');m.begin_step();n=mem.queries
    c.resolve('hit',False);c.accessed('hit');m.end_step()
    assert mem.queries==n

def test_live_consumers_protect_producer_closure():
    mem=Memory();m=ResidencyManager(mem)
    p=OwnedReplay(lambda x:x.square());q=OwnedReplay(lambda x:x.square());q.producers=(p,)
    a=register(m,mem,'producer',{'p':(p,)})
    b=register(m,mem,'consumer',{'q':(q,)})
    x=torch.ones(2,requires_grad=True);held=q(x)
    assert not m.ensure(100,required=False)
    assert a.entries and b.entries
    held.sum().backward();del held
    assert m.ensure(180) and not a.entries and not b.entries


def test_count_and_pressure_retirement_use_actual_compatible_service_recency():
    for pressure in (False,True):
        mem=Memory();manager=ResidencyManager(mem)
        cache=register(manager,mem,'r',{40:(object(),),20:(object(),)})
        cache.limit=2
        for k in (10,20,40):cache.describe(k,(1,k))
        for _ in range(4):
            cache.observe(20)
            cache.accessed(40)
            manager.access[(cache,40)]=cache.demand.clock
        if pressure:
            assert manager.ensure(90)
        else:
            cache.observe(10);cache.retirement.propose(10)
            assert not manager.finish_counts()
            assert set(cache.entries)=={20,40} and cache.demand.recent.count(10)==1
            continue
        assert list(cache.entries)==[40]
        assert cache.evictions==1

def test_calibration_reserves_backward_not_just_reward_forward():
    mem=Memory(1000);m=ResidencyManager(mem)
    a=register(m,mem,'selected',{});b=register(m,mem,'reward',{})
    m.begin_step();a.resolve(20,False)
    mem.a=40;mem.p=40;b.resolve(20,False)
    mem.a=50;mem.p=105  # Forward peaks50, complete backward/optimizer peaks105.
    m.end_step()
    assert m._estimate(m.observations,'reward',(1,20))==65
    m.modes.add('fp32');m.begin_step();mem.free=60
    b.resolve(20,False)
    assert m.events[-1]['required_bytes']==65
    assert m.events[-1]['available_bytes']==60
    # Empirical estimates don't veto ordinary execution; a real allocator OOM
    # is propagated by the adapter, without automatic retry.


def test_complete_step_growth_charges_changed_region_without_scaling_fixed_work():
    mem=Memory(10000);manager=ResidencyManager(mem)
    selected=register(manager,mem,'selected',{})
    reward=register(manager,mem,'reward',{})
    manager.begin_step();selected.resolve(20,False)
    mem.a=40;mem.p=40;reward.resolve(20,False)
    mem.a=50;mem.p=105;manager.end_step()
    assert manager._full_envelope()==95
    # Doubling just reward rows adds that phase's65-byte suffix requirement.
    # It does not double the fixed selected/encoder prefix too.
    assert manager._full_envelope((reward,(2,20)))==160
    assert manager._full_envelope((selected,(1,20)))==95

def test_capture_deferral_preserves_complete_step_headroom():
    mem=Memory(150);m=ResidencyManager(mem);c=register(m,mem,'region',{})
    m.native_envelope=100;m.observations['region']=[((1,20),30)]
    m.capture_observations['region']=[((1,20),80)]
    m.capture_residency['region']=[((1,20),80)]
    m.modes.add('fp32');m.begin_step();m.before(c,20)
    assert not m.allow_capture(c,20) and m.capture_deferrals==1
    assert not c.entries
    assert m._estimate(m.observations,'region',(1,40))==60
    assert m._estimate({'region':[((1,0),30)]},'region',(1,20)) is None
    before=mem.queries;captured=c.demand.last_capture
    c.observe(20);assert not m.allow_capture(c,20)
    assert mem.queries==before and c.demand.last_capture==captured
    c.demand.clock+=64;assert not m.allow_capture(c,20) and mem.queries>before
    # A real residency change allows immediate reassessment before64 calls.
    c.entries[20]=(object(),);m.dirty=True;mem.free=1000
    assert m.allow_capture(c,20)


def test_inventory_deduplicates_pool_and_static_storage():
    mem=Memory(1000);mem.snapshot=lambda:[dict(segment_pool_id=(1,2),total_size=100,allocated_size=80,address=1)]
    m=ResidencyManager(mem);x=torch.ones(5)
    a=register(m,mem,'a',{'x':(object(),(x,x))})
    b=register(m,mem,'b',{'y':(object(),(x,))})
    for cache in (a,b):
        m._registration(cache).resources=lambda entry:Resources(tensors=entry[1],pools=((1,2),))
    m.current.add((b,'y'));m._refresh()
    assert m.inventory['private_reserved_bytes']==100
    assert m.inventory['registered_private_reserved_bytes']==100
    assert m.inventory['idle_private_reserved_upper_bound_bytes']==0
    assert m.inventory['static_outside_private_bytes']==x.untyped_storage().nbytes()


def test_unknown_native_capacity_measures_in_place_without_forced_replay_bypass():
    mem=Memory(1000);m=ResidencyManager(mem);c=register(m,mem,'new',{})
    m.modes.add('fp32');m.begin_step();c.resolve(20,False)
    assert m.measuring and not m.calibrating and c.replay_allowed
    assert not m.calibrating
    m.end_step();m.begin_step();assert not m.calibrating
    c.resolve(20,False);m.end_step()
    assert m.calibration_steps==1 and not m.calibrating
    with torch.autocast('cpu',dtype=torch.bfloat16):
        # A CPU autocast context must not contaminate the CUDA mode key.
        m.begin_step();assert not m.calibrating;m.end_step()


def test_denied_specialization_preserves_compatible_service_and_no_replacement():
    mem=Memory();m=ResidencyManager(mem);c=register(m,mem,'r',{40:(object(),)})
    c.limit=1;m.modes.add('fp32');m.native_envelope=100
    m.observations['r']=[((1,40),100)];m.capture_residency['r']=[((1,40),100)]
    m.begin_step()
    for _ in range(4):admit=c.observe(20)
    key=c.resolve(20,admit,signature=lambda k:(),minimum=(20,),capacity=lambda k:(k,),cost=lambda k:k)
    assert key==40 and 40 in c.entries and c.retirement.pending is None
    assert not c.allow_capture(20) and not m.reclaims
    assert list(c.demand.recent)==[20]*4


def test_pressure_collects_removed_owner_before_selecting_another_victim():
    import gc,weakref
    mem=Memory();mem.collect=gc.collect;m=ResidencyManager(mem);c=ReplayCache(8)
    previous=gc.isenabled();gc.disable()
    try:
        for key in range(2):
            owner=OwnedReplay(lambda x:x);owner.cycle=owner
            weakref.finalize(owner,lambda:setattr(mem,'free',mem.free+100));c.entries[key]=owner
        del owner
        def release(key):del c.entries[key]
        m.register(c,'r',lambda k:(1,),release,resources=lambda value:Resources(owner=value))
        m._refresh();assert m.ensure(90)
        assert len(c.entries)==1 and m.reclaims==1 and mem.free==100
        c.reset();m.clear_step();gc.collect();assert mem.free==200
    finally:
        if previous:gc.enable()


def test_post_release_collection_escalates_only_for_retired_cycles():
    import gc,weakref
    class Owner:
        in_use=False
    for cyclic in (False,True):
        mem=Memory();calls=[]
        def full():calls.append('full');gc.collect()
        def young():calls.append('young');gc.collect(0)
        mem.collect=full;mem.collect_released=young
        manager=ResidencyManager(mem);cache=ReplayCache(4)
        owner=Owner()
        if cyclic:owner.cycle=owner
        weakref.finalize(owner,lambda:setattr(mem,'free',mem.free+100))
        cache.entries['old']=owner;del owner
        manager.register(cache,'r',lambda key:(1,),lambda key:cache.entries.pop(key),
                         resources=lambda entry:Resources(owner=entry))
        assert manager.ensure(90) and manager.reclaims==1 and not cache.entries
        assert calls==(['full','young','full'] if cyclic else ['full','young'])


def test_residency_tables_and_complete_step_keep_incomparable_evidence():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    for table in (m.observations,m.capture_observations,m.capture_residency):
        table['r']=[((1,80),1000)]
        assert m._estimate(table,'r',(2,20))==2000
        table['r'].append(((1,10),10))
        assert m._estimate(table,'r',(2,20))==2000
        table['r'].append(((2,20),50))
        assert m._estimate(table,'r',(2,20))==50
    m.native_steps=[NativeStep({'r':(1,80)},1000)]
    assert m._full_envelope((c,(2,20)))==2000
    m.native_steps.append(NativeStep({'r':(1,10)},10))
    assert m._full_envelope((c,(2,20)))==2000
    m.native_steps.append(NativeStep({'r':(2,20)},50))
    assert m._full_envelope((c,(2,20)))==50


def test_capture_residency_uses_owned_storage_not_net_release():
    mem=Memory(500);m=ResidencyManager(mem);c=ReplayCache(8)
    shared=torch.zeros(100,dtype=torch.uint8)
    c.entries['old']=(shared,torch.zeros(150,dtype=torch.uint8))
    m.register(c,'r',lambda k:(1,20),lambda k:c.entries.pop(k),resources=lambda entry:Resources(tensors=entry))
    m.modes.add('fp32');m.begin_step();m.before(c,'new');m.capture_started(c)
    unique=torch.zeros(200,dtype=torch.uint8);c.entries['new']=(shared,unique,unique[:10])
    del c.entries['old'];mem.free=450  # New200, unrelated old release150: net50.
    m.capture_finished(c)
    assert m._estimate(m.capture_residency,'r',(1,20))==200


def test_unchanged_fallback_shortages_do_not_repeat_sync_or_collection():
    mem=Memory(60);mem.collections=0;mem.snapshots=0
    def collect():mem.collections+=1
    def snapshot():mem.snapshots+=1;return []
    mem.collect=collect;mem.snapshot=snapshot;m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.observations['r']=[((1,20),65)];m.modes.add('fp32')
    for _ in range(10):m.begin_step();c.observe(20);c.resolve(20,False);m.end_step()
    assert mem.syncs==1 and mem.collections==1 and mem.snapshots<=3
    assert m.pressure_skips==9
    mem.free=70;m.begin_step();c.observe(20);c.resolve(20,False);m.end_step()
    assert mem.syncs==1  # Cheap allocator progress can satisfy the reservation.


def test_local_forward_cache_limits_reclaim_once_and_keep_candidate():
    mem=Memory();manager=ResidencyManager(mem);cache=ReplayCache(4,training=False)
    cache.entries.update(old=(object(),),recent=(object(),),candidate=(object(),))
    def release(key):
        del cache.entries[key];cache.demand.forget(key);mem.free+=100
    manager.register(cache,'reward',lambda key:(1,),release,resources=lambda entry:Resources())
    # Completed forward-only outputs may be reclaimed after quiescence. The
    # current candidate and all active autograd owners remain protected.
    manager.current.update((cache,key) for key in cache.entries)
    assert manager.trim(cache,limit=1,keep=('candidate',))
    assert list(cache.entries)==['candidate']
    assert mem.syncs==1 and cache.evictions==2


def test_pending_count_replacements_share_one_boundary_transaction():
    mem=Memory();manager=ResidencyManager(mem)
    a=register(manager,mem,'a',{'old':(object(),)})
    b=register(manager,mem,'b',{'old':(object(),)})
    owner=OwnedReplay(lambda x:x.square())
    held=owner(torch.ones(2,requires_grad=True))
    live=register(manager,mem,'live',{'old':(owner,)})
    caches=(a,b,live);collections=[];snapshots=[]
    footprint=lambda:tuple(len(c.entries) for c in caches)
    mem.collect=lambda:collections.append(footprint())
    def snapshot():snapshots.append(footprint());return []
    mem.snapshot=snapshot
    for cache in caches:
        cache.limit=1;cache.demand.observe('new');cache.retirement.propose('new')
    assert a.finish()  # Drains a and b together; the retained owner stays live.
    assert not a.entries and not b.entries and live.entries
    assert mem.syncs==1 and collections.count((0,0,1))==1 and snapshots.count((0,0,1))==1
    assert a.evictions==b.evictions==1
    assert not b.finish() and mem.syncs==1  # Other adapter finish calls are cheap.
    held.sum().backward();del held
    assert live.finish() and not live.entries


def test_standalone_cache_uses_shared_retirement_and_preserves_live_backward(monkeypatch):
    mem=Memory()
    monkeypatch.setattr('cuda_runtime.residency.CudaMemory',lambda:mem)
    owner=OwnedReplay(lambda x:x.square())
    cache=ReplayCache(1,resources=lambda entry:Resources(owner=entry))
    cache.entries['old']=owner
    held=owner(torch.ones(2,requires_grad=True))
    cache.demand.observe('new');cache.retirement.propose('new')
    assert not cache.finish() and cache.entries
    manager=cache.residency
    assert isinstance(manager,ResidencyManager) and not manager.active
    assert manager.calibration_steps==0 and cache.retirement.blocked==1
    assert not cache.finish() and mem.syncs==0
    held.sum().backward();del held
    assert cache.finish() and not cache.entries and cache.evictions==1
    assert cache.residency is manager and manager.calibration_steps==0
    assert not cache.finish() and mem.syncs==1


def test_full_cache_proposal_does_not_reclaim_another_region():
    mem=Memory(100);manager=ResidencyManager(mem)
    selected=register(manager,mem,'selected',{40:(object(),)})
    reward=register(manager,mem,'reward',{40:(object(),)})
    selected.limit=1
    mem.snapshot=lambda:[dict(segment_pool_id=(1,i),total_size=100,allocated_size=50) for i in (1,2)]
    for i,cache in enumerate((selected,reward),1):
        manager._registration(cache).resources=lambda entry,i=i:Resources(pools=((1,i),))
        manager.observations[cache.residency_name]=[((1,40),100)]
        manager.capture_residency[cache.residency_name]=[((1,40),100)]
    manager.native_envelope=100;manager.modes.add('fp32');manager.begin_step()
    selected.describe(20,(1,20))
    for _ in range(4):admit=selected.observe(20)
    lookup=dict(signature=lambda key:(),minimum=(20,),capacity=lambda key:(key,),cost=lambda key:key)
    assert selected.resolve(20,admit,**lookup)==40
    assert selected.retirement.pending==20 and not selected.allow_capture(20)
    assert reward.entries and manager.reclaims==0 and mem.syncs==0
    manager.end_step();assert manager.finish_counts()
    assert not selected.entries and reward.entries  # Only the local victim retires.
    manager.begin_step();admit=selected.observe(20)
    assert selected.resolve(20,admit,**lookup)==20 and selected.allow_capture(20)
    assert reward.entries and manager.reclaims==0


def test_recent_requirement_veto_preserves_admission_without_gc_and_not_mandatory():
    mem=Memory();m=ResidencyManager(mem)
    victim=register(m,mem,'victim',{40:(object(),)})
    incoming=register(m,mem,'incoming',{})
    victim.describe(40,(1,40));incoming.describe(20,(1,20))
    victim.observe(40)
    for _ in range(4):incoming.observe(20)
    assert not m.ensure(90,required=False,admission=(incoming,20))
    assert victim.entries and incoming.demand.recent.count(20)==4
    assert mem.syncs==0 and m.reclaims==0
    # Mandatory headroom is unchanged and may retire recent graphs.
    assert m.ensure(90) and not victim.entries


def test_recent_veto_checks_dependency_closure():
    a=ReplayCache(2);b=ReplayCache(2);incoming=ReplayCache(2)
    b.describe('consumer',(8,));incoming.describe('new',(4,))
    b.observe('consumer')
    for _ in range(4):incoming.observe('new')
    assert ResidencyManager._veto_recent({(a,'producer'),(b,'consumer')},(incoming,'new'))
    assert incoming.demand.recent.count('new')==4


def test_recent_veto_only_for_strictly_larger_capacity():
    a=ReplayCache(2);incoming=ReplayCache(2)
    incoming.describe('new',(16,16384,4096))
    for capacity,expected in [((16,16384,8192),True),((16,16384,4096),False),
                              ((16,16384,2048),False),((8,16384,8192),False)]:
        a.describe('old',capacity);a.observe('old')
        assert ResidencyManager._veto_recent({(a,'old')},(incoming,'new'))==expected


def test_full_cache_recent_veto_precedes_all_memory_forecasting():
    mem=Memory();m=ResidencyManager(mem)
    c=register(m,mem,'r',{40:(object(),)})
    c.limit=1;c.describe(40,(1,40));c.describe(20,(1,20));c.observe(40)
    def forbidden(*args,**kwargs):raise AssertionError('veto must precede memory approval')
    m.allow_capture=forbidden
    for _ in range(4):admit=c.observe(20)
    assert c.resolve(20,admit,signature=lambda k:(),minimum=(20,),capacity=lambda k:(k,),cost=lambda k:k)==40
    assert c.retirement.pending is None and mem.syncs==0 and mem.queries==0
    assert c.demand.recent.count(20)==4


def test_known_recent_veto_is_an_early_clock_gate_and_expires():
    m=ResidencyManager(Memory())
    victim=register(m,m.memory,'victim',{40:(object(),)})
    incoming=register(m,m.memory,'incoming',{})
    victim.describe(40,(1,40));incoming.describe(20,(1,20));victim.observe(40)
    for _ in range(4):incoming.observe(20)
    assert m._veto_recent({(victim,40)},(incoming,20))
    m.allow_capture=lambda *a,**k:(_ for _ in ()).throw(AssertionError('no memory approval'))
    for _ in range(4):assert not incoming.observe(20)
    assert incoming.demand.recent.count(20)==8  # No count reset.
    for _ in range(64):victim.observe(10)
    assert incoming.observe(20)
    victim.observe(40);m._veto_recent({(victim,40)},(incoming,20))
    victim.entries.clear()
    assert incoming.observe(20)  # Retirement invalidates the remembered victim.
