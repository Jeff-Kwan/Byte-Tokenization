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


def test_uncapped_cache_admits_without_count_retirement_when_memory_is_available():
    mem=Memory(10000);manager=ResidencyManager(mem);cache=ReplayCache()
    cache.entries.update({i:(object(),) for i in range(6)})
    manager.register(cache,'fixed',lambda key:(1,key),lambda key:cache.entries.pop(key),
                     resources=lambda entry:Resources())
    manager.modes.add('fp32');manager.native_envelope=20
    manager.observations['fixed']=[((1,7),20)]
    manager.capture_residency['fixed']=[((1,7),80)]
    manager.capture_observations['fixed']=[((1,7),100)]
    manager._capture_transients['fixed']=[((1,7),20)]
    manager._phase_prefix['fixed']=[((1,7),0)]
    manager.begin_step()
    cache.describe(7,(1,7))
    for _ in range(4):admit=cache.observe(7)
    assert cache.resolve(7,admit)==7 and cache.allow_capture(7)
    assert len(cache.entries)==6 and cache.evictions==0
    assert not cache.finish() and mem.syncs==0
    manager.end_step()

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
        mem=Memory(0 if pressure else 1000);manager=ResidencyManager(mem)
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
            assert manager.finish_counts()
            assert set(cache.entries)=={40} and cache.demand.recent.count(10)==1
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
    # Count pressure is independent of physical shortage. Entries deliberately
    # declare no disposable pools, so preflight cannot invent release credit.
    mem=Memory(1000);manager=ResidencyManager(mem)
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
    mem=Memory(1000)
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
    manager.native_base_ordinary=10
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


def test_serial_working_set_counts_overlapping_suffix_growth_once():
    from collections import deque
    mem=Memory(10000);m=ResidencyManager(mem)
    c=register(m,mem,'r',{});q=register(m,mem,'q',{})
    m.mode='fp32';m.step_clock=1
    m.native_steps=[NativeStep({'r':(1,10),'q':(1,10)},100,
        (('r|nograd',(1,10),80),('r|nograd',(1,10),60),
         ('r',(1,10),40),('q',(1,10),10)))]
    m.observations={'r|nograd':[((1,10),80),((1,20),110)],
                    'r':[((1,10),40),((1,20),70)],
                    'q':[((1,10),10),((1,20),30)]}
    for cache in (c,q):m.operating[cache]=deque([('fp32',1,(1,20))])
    # General overlapping/retained lifetimes keep their additive upper bound.
    assert m._full_envelope()==230
    m.by_cache[c].serial_working_set=True
    # Three serial invocations share one growth30 allowance. Independent q's
    # growth20 is still charged; the native peak100 is never removed.
    assert m._full_envelope()==150
    for cache in (c,q):m.operating[cache]=deque([('fp32',1,(1,10))])
    # Different suffix starts for repeated identical calls must not invent
    # growth at unchanged capacity (80 vs60 was already in the measured peak).
    assert m._full_envelope()==100


def test_no_grad_and_training_suffix_evidence_stays_separate():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.begin_step()
    with torch.no_grad():c.resolve(20,False)
    mem.a=20;mem.p=30
    c.resolve(20,False)
    mem.a=30;mem.p=80  # Includes the sole full backward/optimizer.
    m.end_step()
    assert m._estimate(m.observations,'r|nograd',(1,20))==70
    assert m._estimate(m.observations,'r',(1,20))==60
    # Context fallback may use same-role evidence, never the other grad mode.
    assert m._estimate({'r':[((1,20),300)],'r|nograd':[((1,20),10)]},
                       'r|nograd|new_context',(1,20))==10
    assert m._estimate({'r|nograd':[((1,20),10)]},'r',(1,20)) is None



def test_no_grad_capacity_does_not_hide_unmeasured_training_backward():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.observations['r|nograd']=[((1,40),20)]
    m.modes.add('fp32');m.begin_step()
    c.resolve(40,False)
    assert m.measuring and not m.calibrating
    mem.p=100;m.end_step()
    assert m._estimate(m.observations,'r',(1,40))==90



def test_capture_fixed_work_growth_needs_comparable_evidence():
    mem=Memory();m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.by_cache[c].serial_working_set=True
    m.capture_residency['r']=[((16,16384,1024),4000)]
    assert m._estimate(m.capture_residency,'r',(16,16384,5120))==20000
    m.capture_residency['r'].append(((16,16384,2048),4400))
    assert m._estimate(m.capture_residency,'r',(16,16384,5120))==5600
    assert m._estimate(m.capture_residency,'r',(16,16384,2048))==4400
    assert m._estimate(m.capture_residency,'r',(16,16384,1536))>=4000
    # Changed batch AND length is not evidence for the same affine curve.
    assert m._estimate(m.capture_residency,'r',(32,32768,5120))>=20000
    # Native suffixes retain their existing estimator; only capture cost uses
    # the fixed-work evidence under the serial contract.
    m.observations['r']=list(m.capture_residency['r'])
    assert m._estimate(m.observations,'r',(16,16384,5120))==11000


def test_capture_fixed_work_keeps_steep_and_conflicting_measurements():
    from cuda_runtime.estimates import fixed_work_forecast
    assert fixed_work_forecast((21,),[((10,),100),((20,),300)])>=320
    assert fixed_work_forecast((30,),[((10,),300),((20,),100)])==300
    assert fixed_work_forecast((30,),[((10,),100),((20,),110)])==120
    assert fixed_work_forecast((30,),[((10,),100),((20,),110),((30,),500)])==500
    assert fixed_work_forecast((40,),[((10,),100),((20,),110),((30,),500)])>=890



def test_retained_capture_error_budget_is_not_native_suffix_error():
    mem=Memory();m=ResidencyManager(mem);register(m,mem,'r',{})
    m.observations['r']=[((1,20),100)]
    m.capture_observations['r']=[((1,20),60)]
    m.capture_residency['r']=[((1,20),30)]
    m._error('native','r',500);m._error('capture','r',20)
    assert m._estimate(m.observations,'r',(1,20))==600
    assert m._estimate(m.capture_observations,'r',(1,20))==80
    assert m._estimate(m.capture_residency,'r',(1,20))==30
    m._error('retained','r',5)
    assert m._estimate(m.capture_residency,'r',(1,20))==35


def test_exchange_preview_reuses_phase_feasible_order_without_device_calls():
    mem=Memory(300);manager=ResidencyManager(mem)
    a=register(manager,mem,'a',{});b=register(manager,mem,'b',{})
    for cache,prefix,remaining in ((a,0,100),(b,20,80)):
        cache.describe('new',(1,))
        name=cache.residency_name
        manager.capture_residency[name]=[((1,),100)]
        manager.capture_observations[name]=[((1,),195)]
        manager._capture_transients[name]=[((1,),95)]
        manager.observations[name]=[((1,),remaining)]
        manager._phase_prefix[name]=[((1,),prefix)]
    manager.native_envelope=100;manager._last_phase_order=(a,b)
    manager.prepare_inventory();before=(mem.queries,mem.syncs)
    with manager.readonly_planning():
        plan=manager.preview_exchange((),((a,'new'),(b,'new')),completed=True)
        assert manager.candidate_profile(a,'new') is manager.candidate_profile(a,'new')
    assert plan and plan.witness==((b,'new'),(a,'new'))
    assert plan.details['order_nodes']<=64 and (mem.queries,mem.syncs)==before
    assert manager._planning_memo is None


def test_exchange_shared_pool_credit_requires_all_owners_and_actual_release():
    mem=Memory(20);manager=ResidencyManager(mem)
    pool=(9,1)
    mem.snapshot=lambda:[dict(segment_pool_id=pool,total_size=100,allocated_size=80,address=1000)]
    a=register(manager,mem,'a',{'old':(object(),)})
    b=register(manager,mem,'b',{'old':(object(),)})
    for cache in (a,b):
        # Logical retirement intentionally leaves the physical shared pool live.
        manager._registration(cache).release=lambda key,c=cache:c.entries.pop(key)
        manager._registration(cache).resources=lambda entry:Resources(pools=(pool,))
    new=register(manager,mem,'new',{});new.describe('new',(1,))
    manager.capture_residency['new']=[((1,),80)]
    manager.capture_observations['new']=[((1,),100)]
    manager._capture_transients['new']=[((1,),20)]
    manager.observations['new']=[((1,),20)]
    manager._phase_prefix['new']=[((1,),0)]
    manager.native_envelope=20;manager.prepare_inventory()
    assert not manager.preview_exchange(((a,'old'),),((new,'new'),),completed=True)
    plan=manager.preview_exchange(((a,'old'),(b,'old')),((new,'new'),),completed=True)
    assert plan and plan.details['release_credit_bytes']==100
    assert not manager.execute_exchange(plan)
    assert not a.entries and not b.entries and mem.free==20
    assert manager.events[-1]['kind']=='exchange_release_shortfall'


def test_inventory_refresh_and_counter_rebase_have_distinct_generations():
    mem=Memory(100);manager=ResidencyManager(mem)
    mem.a=mem.p=160
    mem.snapshot=lambda:[dict(segment_pool_id=(5,1),total_size=100,allocated_size=80,address=5000)]
    mem.private_reserved=lambda:{(5,1):100}
    mem.ordinary_allocated=lambda snapshot:mem.a-80
    cache=register(manager,mem,'resident',{'old':(object(),)})
    manager._registration(cache).resources=lambda entry:Resources(pools=((5,1),))
    manager.native_base_ordinary=10;manager.prepare_inventory()
    epoch=manager.inventory_epoch;manager.prepare_inventory()
    assert manager.inventory_epoch==epoch and manager.inventory_observations==2
    mem.a=110
    assert manager.completed_inventory() and manager._prepared['available']==150
    changed=manager.inventory_epoch
    assert changed==epoch+1
    assert manager.completed_inventory() and manager.inventory_epoch==changed
    cache.entries.clear()
    assert not manager.completed_inventory()  # Logical deletion is not release.


def test_explicit_offline_capture_records_only_genuine_capture_evidence():
    mem=Memory(1000);manager=ResidencyManager(mem)
    cache=register(manager,mem,'offline',{})
    cache.describe('key',(1,))
    segments=[]
    mem.snapshot=lambda:list(segments)
    manager._registration(cache).resources=lambda entry:Resources(pools=((8,1),))
    manager.capture_started(cache,key='key')
    segments.append(dict(segment_pool_id=(8,1),total_size=80,allocated_size=60,address=8000))
    cache.entries['key']=(object(),)
    mem.a=70;mem.p=100
    manager.capture_finished(cache)
    assert manager.capture_residency['offline']==[((1,),80)]
    assert manager.capture_observations['offline']==[((1,),90)]
    assert manager._capture_transients['offline']==[((1,),30)]
    assert manager.step_clock==manager.calibration_steps==0 and not manager.active
    assert not manager.native_steps and not manager.observations and not manager.modes
    assert manager.pending is None and manager.feedback_observations==1
    cache.describe('repeat',(1,))
    assert manager.preview_exchange((),((cache,'repeat'),),completed=True)


def test_scalar_runtime_keeps_default_phase_names_and_full_native_forecast():
    memory=Memory(1000);manager=ResidencyManager(memory)
    cache=register(manager,memory,'ordinary',{})
    cache.describe('key',(1,4))
    manager.mode='fp32';manager.native_envelope=180
    assert manager._phase_name(cache,cache.allocations['key'])=='ordinary'
    manager.note_invocation(cache,key='key')
    assert manager._phase_name(cache,cache.allocations['key'])=='ordinary'
    assert manager._full_envelope()==180
    assert manager.invocations==[(cache,('region',0))]
    assert not manager.shared_caches and not manager._training_requests
    manager.register_shared(cache)
    manager.before(cache,'key',enabled=False,context=('ntp',0))
    assert not manager.active and not manager.measuring  # Offline metadata is not a step.
