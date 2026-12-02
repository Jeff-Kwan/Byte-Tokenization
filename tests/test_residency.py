import torch
from execution.cache import ReplayCache
from execution.lifetime import OwnedReplay
from execution.residency import ResidencyManager,CudaMemory
from execution.spec import Resources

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
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();n=mem.queries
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

def test_calibration_reserves_backward_not_just_reward_forward():
    mem=Memory(1000);m=ResidencyManager(mem)
    a=register(m,mem,'selected',{});b=register(m,mem,'reward',{})
    m.begin_step();a.resolve(20,False)
    mem.a=40;mem.p=40;b.resolve(20,False)
    mem.a=50;mem.p=105  # Forward peaks50, complete backward/optimizer peaks105.
    m.end_step()
    assert m._estimate(m.observations,'reward',(1,20))==65
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();mem.free=60
    b.resolve(20,False)
    assert m.events[-1]['required_bytes']==65
    assert m.events[-1]['available_bytes']==60
    # Empirical estimates don't veto ordinary execution; a real allocator OOM
    # is propagated by the adapter, without automatic retry.

def test_capture_deferral_preserves_complete_step_headroom():
    mem=Memory(150);m=ResidencyManager(mem);c=register(m,mem,'region',{})
    m.native_envelope=100;m.observations['region']=[((1,20),30)]
    m.capture_observations['region']=[((1,20),80)]
    m.capture_residency['region']=[((1,20),80)]
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();m.before(c,20)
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

def test_reclamation_measures_actual_release_with_shared_pool():
    mem=Memory();m=ResidencyManager(mem);left={'a','b'};c=ReplayCache(8)
    c.entries.update({x:(object(),) for x in left})
    def release(key):
        del c.entries[key];left.remove(key)
        if not left:mem.free=100
    m.register(c,'shared',lambda k:(1,),release)
    assert m.ensure(90) and len(m.events)==2 and not c.entries
    assert m.events[0]['available_after']==0


def test_completed_async_frees_do_not_cause_unnecessary_eviction():
    mem=Memory();m=ResidencyManager(mem);c=register(m,mem,'region',{'keep':(object(),)})
    mem.collect=lambda:setattr(mem,'free',200)
    assert m.ensure(100) and c.entries and not m.reclaims

def test_private_pool_slack_is_not_reusable_ordinary_reserve(monkeypatch):
    monkeypatch.setattr(torch.cuda,'memory_reserved',lambda:300)
    monkeypatch.setattr(torch.cuda,'memory_allocated',lambda:100)
    monkeypatch.setattr(torch.cuda,'mem_get_info',lambda:(20,1000))
    segments=[dict(segment_pool_id=(1,2),total_size=100,allocated_size=40)]*2
    assert CudaMemory().available(segments)==20  # Safe lower bound for a stale snapshot.
    assert CudaMemory().exact_available(segments)==100  #20 driver+80 ordinary, not200 private.


def test_native_calibration_removes_cache_baseline_across_retirement():
    mem=Memory(1000);private=[20]
    mem.snapshot=lambda:[dict(segment_pool_id=(1,2),total_size=20,allocated_size=private[0])]
    mem.ordinary_allocated=lambda snapshot:mem.a-private[0]
    m=ResidencyManager(mem);a=register(m,mem,'selected',{});b=register(m,mem,'reward',{})
    mem.a=30;mem.p=30;m.begin_step();a.resolve(20,False)
    mem.p=70;mem.a=40;private[0]=0  # Old20 cache allocation retired between phases.
    b.resolve(20,False);mem.p=95;m.end_step()
    assert m.native_envelope==85  # Native95 peak -10 persistent, not95-30 old cache.
    assert m._estimate(m.observations,'reward',(1,20))==55


def test_compatible_hits_do_not_plan_fallback_or_erase_requested_demand():
    mem=Memory();m=ResidencyManager(mem);c=register(m,mem,'region',{40:(object(),)})
    m.observations['region']=[((1,40),100)];m.modes.add('fp32');m.next_calibration=False
    m.begin_step();before=mem.queries
    for _ in range(3):
        admit=c.observe(20)
        key=c.resolve(20,admit,signature=lambda k:None,minimum=(20,),capacity=lambda k:(k,),cost=lambda k:k)
        assert key==40;c.accessed(key)
    m.end_step()
    assert mem.queries==before and list(c.demand.recent)==[20]*3


def test_capture_peak_is_serial_and_live_native_storage_is_not_counted_twice():
    mem=Memory(100);m=ResidencyManager(mem);c=register(m,mem,'region',{})
    m.native_envelope=100;m.observations['region']=[((1,20),30)]
    m.capture_observations['region']=[((1,20),80)];m.capture_residency['region']=[((1,20),20)]
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();mem.a+=40
    m.before(c,20)
    # max(capture80, retained20+remaining30, retained20+full100-live40)=80.
    assert m.allow_capture(c,20) and not m.capture_deferrals
    assert not mem.syncs


def test_inventory_deduplicates_pool_and_static_storage():
    mem=Memory(1000);mem.snapshot=lambda:[dict(segment_pool_id=(1,2),total_size=100,allocated_size=80,address=1)]
    m=ResidencyManager(mem);x=torch.ones(5)
    a=register(m,mem,'a',{'x':(object(),(x,x))})
    b=register(m,mem,'b',{'y':(object(),(x,))})
    m.pool_owners={(a,'x'):{(1,2)},(b,'y'):{(1,2)}};m.current.add((b,'y'));m._refresh()
    assert m.inventory['private_reserved_bytes']==100
    assert m.inventory['registered_private_reserved_bytes']==100
    assert m.inventory['idle_private_reserved_upper_bound_bytes']==0
    assert m.inventory['static_outside_private_bytes']==x.untyped_storage().nbytes()


def test_unknown_modes_and_regions_request_one_native_calibration():
    mem=Memory(1000);m=ResidencyManager(mem);c=register(m,mem,'new',{})
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();c.resolve(20,False)
    assert m.next_calibration
    m.end_step();m.begin_step();assert m.calibrating
    c.resolve(20,False);m.end_step()
    assert m.calibration_steps==1 and not m.next_calibration
    with torch.autocast('cpu',dtype=torch.bfloat16):
        # A CPU autocast context must not contaminate the CUDA mode key.
        m.begin_step();assert not m.calibrating;m.end_step()


def test_peak_ledger_preserves_measurement_windows(monkeypatch):
    from execution import memory_metrics as ledger
    state={'allocated':40,'reserved':80};monkeypatch.setattr(torch.cuda,'current_device',lambda:0)
    monkeypatch.setattr(torch.cuda,'max_memory_allocated',lambda device=None:state['allocated'])
    monkeypatch.setattr(torch.cuda,'max_memory_reserved',lambda device=None:state['reserved'])
    def reset(device=None):state.update(allocated=10,reserved=20)
    monkeypatch.setattr(torch.cuda,'reset_peak_memory_stats',reset);monkeypatch.setattr(ledger,'_peaks',{})
    ledger.reset_segment();assert ledger.max_memory_allocated()==40 and ledger.max_memory_reserved()==80
    ledger.reset_peak_memory_stats();assert ledger.max_memory_allocated()==10 and ledger.max_memory_reserved()==20


def test_capture_inventory_includes_private_cotangents_not_model_parameters():
    from execution.capture import replay_tensors
    module=torch.nn.Linear(3,3);staging=torch.ones(5);cotangent=torch.ones(7)
    def factory():
        weight=module.weight
        class Graphed(torch.autograd.Function):
            @staticmethod
            def forward(ctx,x):return x+staging.sum()+weight.sum()
            @staticmethod
            @torch.autograd.function.once_differentiable
            def backward(ctx,grad):return grad+cotangent.sum()
        def replay(x):return Graphed.apply(x)+module.bias.sum()
        return replay
    tensors=replay_tensors(factory(),tuple(module.parameters()))
    assert {t.data_ptr() for t in tensors}=={staging.data_ptr(),cotangent.data_ptr()}


def test_exact_measurements_win_and_allocation_volume_scales_both_axes():
    m=ResidencyManager(Memory(10000))
    rows={'r':[((1,10),100),((1,20),300)]}
    assert m._estimate(rows,'r',(1,20))==300
    assert m._estimate({'r':[((1,10),100)]},'r',(2,20))==400


def test_denied_specialization_preserves_compatible_service_and_no_replacement():
    mem=Memory();m=ResidencyManager(mem);c=register(m,mem,'r',{40:(object(),)})
    c.limit=1;m.modes.add('fp32');m.next_calibration=False;m.native_envelope=100
    m.observations['r']=[((1,40),100)];m.capture_residency['r']=[((1,40),100)]
    m.begin_step()
    for _ in range(4):admit=c.observe(20)
    key=c.resolve(20,admit,prefer_admitted=True,signature=lambda k:(),minimum=(20,),capacity=lambda k:(k,),cost=lambda k:k)
    assert key==40 and 40 in c.entries and c.retirement.pending is None
    assert not c.allow_capture(20) and not m.reclaims
    assert list(c.demand.recent)==[20]*4


def test_dense_history_expires_without_erasing_known_measurements():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.native_steps=[({'r':(1,2)},100),({'r':(1,20)},900)];m.native_envelope=900
    m.modes.add('fp32');m.next_calibration=False;m.begin_step()
    c.observe(20);c.resolve(20,False);assert m._full_envelope()==900
    c.demand.clock+=256;m.step_clock+=256;c.observe(2);c.resolve(2,False)
    assert m._full_envelope()==100 and m.native_envelope==900
    m.observations['r']=[((1,2),100)];m._error('native','r',50)
    assert m._estimate(m.observations,'r',(1,2))==150
    c.demand.clock+=256;assert m._estimate(m.observations,'r',(1,2))==100


def test_mixed_path_measurement_keeps_upstream_replay_and_forces_target_native():
    mem=Memory(10000);m=ResidencyManager(mem)
    a=register(m,mem,'a',{20:(object(),)});b=register(m,mem,'b',{})
    m._registration(b).dependencies=('a',)
    m.observations['b']=[((1,20),100)];m.modes.add('fp32');m.next_calibration=False
    m.begin_step();a.resolve(20,False);a.accessed(20);b.resolve(20,False)
    assert m.next_probe=={b};m.end_step();m.begin_step()
    assert m.measuring and not m.calibrating and a.replay_allowed and not b.replay_allowed
    a.resolve(20,False);a.accessed(20);b.resolve(20,False);mem.p=100;m.end_step()
    assert any(name.startswith('b|') for name in m.observations)


def test_opaque_entry_resources_need_no_tuple_contract():
    from dataclasses import dataclass
    @dataclass
    class Entry: owner:object
    mem=Memory();m=ResidencyManager(mem);c=ReplayCache(8)
    c.entries['x']=Entry(OwnedReplay(lambda x:x))
    def release(key):del c.entries[key];mem.free=100
    m.register(c,'opaque',lambda k:(1,),release,resources=lambda entry:Resources(owner=entry.owner))
    assert m.ensure(90) and not c.entries


def test_refused_capture_keeps_service_then_reclaims_at_completed_boundary():
    mem=Memory(150);m=ResidencyManager(mem);c=register(m,mem,'r',{40:(object(),)})
    c.limit=1;m.modes.add('fp32');m.next_calibration=False;m.native_envelope=100
    m.observations['r']=[((1,40),100)];m.capture_residency['r']=[((1,40),100)]
    m.begin_step()
    for _ in range(4):admit=c.observe(20)
    assert c.resolve(20,admit,signature=lambda k:(),minimum=(20,),capacity=lambda k:(k,),cost=lambda k:k)==40
    assert 40 in c.entries and not m.reclaims;c.accessed(40);m.end_step()
    assert not c.entries and m.reclaims==1


def test_nested_gather_reservation_uses_metadata_only():
    from experiments.multiscale_graph import NestedDecoderGraphs
    class Model:
        @staticmethod
        def coarse_slots(n,length,bucket):return min(length,(n+bucket-1)//bucket*bucket)
    class Metadata:
        def __init__(self,shape,item):self.shape=shape;self.item=item
        def size(self,axis):return self.shape[axis]
        def element_size(self):return self.item
    class Spy:
        def reserve(self,*args,**kwargs):self.args=args;self.kwargs=kwargs
    graph=NestedDecoderGraphs(Model(),bucket=64);spy=Spy();graph.caches[False].residency=spy
    with torch.no_grad():graph.reserve_sources(Metadata((2,128),8),Metadata((2,1,128,8),4),Metadata((2,3,32,8),4),3,16)
    assert spy.args[1].capacity==(4,128,64,32)
    assert spy.args[2]==3*(128*8+128*8*4+32*8*4+128+32)
    assert spy.kwargs['stage']=='gather'


def test_nested_row_padding_reserves_before_materialization(monkeypatch):
    from experiments.multiscale_graph import NestedDecoderGraphs
    class Model(torch.nn.Module):
        @staticmethod
        def coarse_slots(n,length,bucket):return min(length,(n+bucket-1)//bucket*bucket)
        def decode_nested(self,t,f,h,a,c,n,ablate):
            value=f.sum(-1)+h.sum((-2,-1),keepdim=False)[...,None]
            return value,value
    graph=NestedDecoderGraphs(Model(),bucket=64);mem=Memory(1000000);m=ResidencyManager(mem)
    cache=graph.caches[False];m.register(cache,'nested',lambda k:cache.allocations[k].capacity,lambda k:None)
    seen=[];reserve=m.reserve
    def checked(*args,**kwargs):seen.append(kwargs.get('stage'));return reserve(*args,**kwargs)
    monkeypatch.setattr(m,'reserve',checked);original=torch.Tensor.new_zeros
    def zeros(tensor,*args,**kwargs):
        assert 'padding' in seen
        return original(tensor,*args,**kwargs)
    monkeypatch.setattr(torch.Tensor,'new_zeros',zeros)
    t=torch.zeros(3,128,dtype=torch.long);f=torch.randn(3,1,128,8);h=torch.randn(3,1,32,8)
    a=torch.ones(3,1,128,dtype=torch.bool);c=torch.ones(3,1,32,dtype=torch.bool)
    with torch.no_grad():
        m.begin_step();_,cost=graph(t,f,h,a,c,16);m.end_step()
    torch.testing.assert_close(cost,f.sum(-1)+h.sum((-2,-1))[...,None])


def test_clear_does_not_root_retired_cyclic_owner():
    import gc,weakref
    mem=Memory();m=ResidencyManager(mem);c=ReplayCache(8)
    owner=OwnedReplay(lambda x:x);owner.cycle=owner;ref=weakref.ref(owner)
    c.entries[1]=owner
    m.register(c,'r',lambda k:(1,),lambda k:c.entries.pop(k),resources=lambda value:Resources(owner=value))
    m._refresh();del owner;c.reset();m.clear_step();gc.collect()
    assert ref() is None and not m.owner_tokens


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


def test_unseen_neighbor_cannot_undercut_contrary_measurements():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.observations['r']=[((1,10),100),((1,20),300)]
    assert m._estimate(m.observations,'r',(1,21))==315
    m.native_steps=[({'r':(1,10)},100),({'r':(1,20)},300)]
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();c.observe(21);c.resolve(21,False)
    assert m._full_envelope()==315
    # A distant dense point does not become a permanent sparse reservation.
    assert m._estimate(m.observations,'r',(1,2))==100


def test_cheap_dominated_observation_preserves_incomparable_forecast():
    from execution.estimates import forecast
    assert forecast((2,20),[((1,80),1000)])==2000
    assert forecast((2,20),[((1,80),1000),((1,10),10)])==2000
    # Direct/covering evidence can replace extrapolation; this is not a
    # lifetime global maximum imposed on every future request.
    assert forecast((2,20),[((1,80),1000),((1,10),10),((2,21),60)])==60
    assert forecast((2,20),[((1,80),1000),((1,10),10),((2,20),50)])==50


def test_residency_tables_and_complete_step_keep_incomparable_evidence():
    mem=Memory(10000);m=ResidencyManager(mem);c=register(m,mem,'r',{})
    for table in (m.observations,m.capture_observations,m.capture_residency):
        table['r']=[((1,80),1000)]
        assert m._estimate(table,'r',(2,20))==2000
        table['r'].append(((1,10),10))
        assert m._estimate(table,'r',(2,20))==2000
        table['r'].append(((2,20),50))
        assert m._estimate(table,'r',(2,20))==50
    m.native_steps=[({'r':(1,80)},1000)]
    assert m._full_envelope((c,(2,20)))==2000
    m.native_steps.append(({'r':(1,10)},10))
    assert m._full_envelope((c,(2,20)))==2000
    m.native_steps.append(({'r':(2,20)},50))
    assert m._full_envelope((c,(2,20)))==50


def test_capture_residency_uses_owned_storage_not_net_release():
    mem=Memory(500);m=ResidencyManager(mem);c=ReplayCache(8)
    shared=torch.zeros(100,dtype=torch.uint8)
    c.entries['old']=(shared,torch.zeros(150,dtype=torch.uint8))
    m.register(c,'r',lambda k:(1,20),lambda k:c.entries.pop(k),resources=lambda entry:Resources(tensors=entry))
    m.modes.add('fp32');m.next_calibration=False;m.begin_step();m.before(c,'new');m.capture_started(c)
    unique=torch.zeros(200,dtype=torch.uint8);c.entries['new']=(shared,unique,unique[:10])
    del c.entries['old'];mem.free=450  # New200, unrelated old release150: net50.
    m.capture_finished(c)
    assert m._estimate(m.capture_residency,'r',(1,20))==200


def test_unchanged_fallback_shortages_do_not_repeat_sync_or_collection():
    mem=Memory(60);mem.collections=0;mem.snapshots=0
    def collect():mem.collections+=1
    def snapshot():mem.snapshots+=1;return []
    mem.collect=collect;mem.snapshot=snapshot;m=ResidencyManager(mem);c=register(m,mem,'r',{})
    m.observations['r']=[((1,20),65)];m.modes.add('fp32');m.next_calibration=False
    for _ in range(10):m.begin_step();c.observe(20);c.resolve(20,False);m.end_step()
    assert mem.syncs==1 and mem.collections==1 and mem.snapshots<=3
    assert m.pressure_skips==9
    mem.free=70;m.begin_step();c.observe(20);c.resolve(20,False);m.end_step()
    assert mem.syncs==1  # Cheap allocator progress can satisfy the reservation.


def test_pressure_retry_observes_lifetime_release_without_waiting():
    mem=Memory();m=ResidencyManager(mem);owner=OwnedReplay(lambda x:x.square())
    c=register(m,mem,'r',{20:(owner,)})
    held=owner(torch.ones(2,requires_grad=True))
    assert not m.ensure(90);assert not m.ensure(90);assert mem.syncs==1
    held.sum().backward();del held
    assert m.ensure(90) and mem.syncs==2 and not c.entries


def test_explicit_attention_resources_and_shared_model_storage_are_accounted():
    from experiments.residency_adapter import training_resources,forward_resources
    own=torch.ones(100);shared=torch.ones(50)
    class Mask:
        def as_tuple(self):return (own,own[:20])
    owner=OwnedReplay(lambda x:x,resources=(Mask(),shared));owner.static_tensors=()
    mem=Memory();m=ResidencyManager(mem,shared_resources=lambda:(shared,));c=ReplayCache(2)
    c.entries[1]=owner
    m.register(c,'r',lambda k:(1,),lambda k:None,resources=training_resources)
    m._refresh();assert m.inventory['static_outside_private_bytes']==400
    assert m.inventory['shared_model_tensor_bytes']==200
    class Graph:
        def pool(self):return (1,2)
    c.entries[1]=(Graph(),(shared,),None,(Mask(),own))
    m._registration(c).resources=forward_resources;m._refresh()
    assert m.inventory['static_outside_private_bytes']==400
