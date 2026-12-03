"""Shared graph residency and empirical complete-step fallback headroom.

One coordinator serves one serialized training pipeline. No model imports,
allocation retry, hardware-fraction budget, or per-hit device synchronization.
Unknown shapes are estimates, never a promise that an arbitrary first step fits.
"""
from dataclasses import dataclass
import gc
import math
import weakref
from collections import deque
import torch
from cuda_runtime import memory_metrics
from cuda_runtime.spec import Allocation,Resources
from cuda_runtime.accounting import private_pool_reserved
from cuda_runtime.estimates import forecast,scaling


class CudaMemory:
    def allocated(self):return torch.cuda.memory_allocated()
    def peak(self):return torch.cuda.max_memory_allocated()
    def reset_segment(self):memory_metrics.reset_segment()
    def snapshot(self):return [s for s in torch.cuda.memory_snapshot(include_traces=False) if s['device']==torch.cuda.current_device()]
    def owns(self,tensor):return tensor.is_cuda and tensor.device.index==torch.cuda.current_device()
    def synchronize(self):torch.cuda.synchronize()
    def collect(self):gc.collect();torch.cuda.empty_cache()
    def collect_released(self):gc.collect(0);torch.cuda.empty_cache()
    def capacity(self):return torch.cuda.mem_get_info()[1]
    def ordinary_allocated(self,snapshot):
        return torch.cuda.memory_allocated()-sum(s['allocated_size'] for s in snapshot if tuple(s['segment_pool_id'])!=(0,0))
    def available(self,snapshot):
        # A stale snapshot cannot say how current allocated bytes divide between
        # ordinary and private pools. Charge ALL live bytes against ordinary
        # reserve for a safe lower bound; refresh only if the decision needs it.
        private_reserved=sum(private_pool_reserved().values())
        return torch.cuda.mem_get_info()[0]+max(0,torch.cuda.memory_reserved()-private_reserved-torch.cuda.memory_allocated())
    def exact_available(self,snapshot):
        """Use only immediately after snapshot(), with no intervening work."""
        private=[s for s in snapshot if tuple(s['segment_pool_id'])!=(0,0)]
        private_reserved=sum(s['total_size'] for s in private)
        private_allocated=sum(s['allocated_size'] for s in private)
        ordinary_slack=max(0,torch.cuda.memory_reserved()-private_reserved-
                           (torch.cuda.memory_allocated()-private_allocated))
        return torch.cuda.mem_get_info()[0]+ordinary_slack


@dataclass
class Registration:
    cache: object
    name: str
    size: object
    release: object
    resources: object
    features: object
    dependencies: tuple


@dataclass
class NativeStep:
    """Complete native peak and phase suffixes used to project regional growth."""
    features: dict
    peak: int
    # Native suffix requirements include backward, measured at each phase.
    phases: tuple = ()


class ResidencyManager:
    def __init__(self,memory=None,*,shared_resources=lambda:()):
        self.memory = memory or CudaMemory()
        self.shared_resources = shared_resources
        self.registrations = []
        self.by_cache = {}
        self.by_name = {}

        # Current optimizer step and execution context.
        self.active = self.calibrating = self.measuring = False
        self.step_changed = self.boundary_pressure = False
        self.mode = None
        self.current = set()
        self.proposals = set()
        self.execution = {}
        self.phase_names = {}
        self.requests = {}
        self.features = {}
        self.phase = self.pending = None
        self.segments = []
        self.native_origin = None
        self.operating_features = {}
        self.boundary_capture_need = 0
        self.boundary_admission = None
        self.step_clock = 0

        # Measured complete-step, region and capture requirements.
        self.modes = set()
        self.observations = {}
        self.capture_observations = {}
        self.capture_residency = {}
        self.margin = {}
        self.native_margin = {}
        self.native_steps = []
        self.native_envelope = self.native_base_ordinary = 0
        self.last_calibration = []
        self.operating = {}
        self.error_evidence = {}

        # Physical inventory and lifetime-aware reclamation.
        self.snapshot = []
        self.inventory = {}
        self.dirty = True
        self.owner_tokens = weakref.WeakKeyDictionary()
        self.static_storage = {}
        self.shared_storage = {}
        self.access = {}
        self.clock = self.memory_epoch = 0
        self.entry_signature = None
        self.deferred = {}
        self.pressure_failures = {}
        self.ensure_clock = 0

        # Cumulative telemetry and bounded event history.
        self.events = deque(maxlen=128)
        self.capture_deferrals = self.reclaims = 0
        self.calibration_steps = self.unknown_captures = 0
        self.deferred_skips = self.pressure_skips = 0

    def register(self,cache,name,size,release,*,resources=lambda entry:Resources(),features=None,dependencies=()):
        registration=Registration(cache,name,size,release,resources,features,tuple(dependencies))
        self.registrations.append(registration);self.by_cache[cache]=registration;self.by_name[name]=registration;cache.residency=self
        cache.resources=resources
        cache.residency_name=name

    def _allocation(self,cache,key):
        return cache.allocations.get(key) or Allocation(tuple(self._registration(cache).size(key)))

    def _features(self,name,size):
        base=name.split('|')[0].split('/')[0]
        r=self.by_name.get(base)
        return tuple(r.features(size)) if r is not None and r.features is not None else (*size,math.prod(size))

    @staticmethod
    def _resource_owner(r,entry):return r.resources(entry).owner

    def begin_step(self):
        if self.active:raise RuntimeError('finish the previous step before beginning residency planning')
        mode=str(torch.get_autocast_dtype('cuda')) if torch.is_autocast_enabled('cuda') else 'fp32'
        self.step_clock+=1
        self.mode=mode
        self.active=True;self.calibrating=mode not in self.modes
        self.measuring=self.calibrating
        self.execution={};self.phase_names={};self.operating_features={}
        self.step_changed=False;self.current.clear();self.features={};self.phase=None;self.segments=[];self.native_origin=None
        self.boundary_capture_need=0;self.boundary_admission=None
        if self.measuring:self.memory.reset_segment()

    def begin_chunk(self):
        """One forward/backward chunk within the current optimizer step.

        Keep prior owners and measurement segments until the real optimizer
        boundary. Only execution-context bookkeeping belongs to a single chunk.
        """
        if not self.active:
            self.begin_step()
        else:
            mode=str(torch.get_autocast_dtype('cuda')) if torch.is_autocast_enabled('cuda') else 'fp32'
            if mode!=self.mode:
                raise RuntimeError('optimizer-step chunks must use the same outer autocast mode')
            if self.measuring:self._close_phase()
            self.execution.clear();self.phase_names.clear();self.requests.clear()

    def _ordinary_allocated(self):
        method=getattr(self.memory,'ordinary_allocated',None)
        return method(self.snapshot) if method is not None else self.memory.allocated()

    def _available(self,exact=False):
        method=getattr(self.memory,'exact_available',None) if exact else None
        return method(self.snapshot) if method is not None else self.memory.available(self.snapshot)

    def replay_allowed(self,cache):return not self.calibrating

    def _base_name(self,cache):
        return cache.residency_name if self.mode in (None,'fp32') else cache.residency_name+'/'+self.mode

    def _phase_name(self,cache,allocation):
        base=self._base_name(cache);r=self._registration(cache)
        context=tuple((name,*self.execution[name]) for name in r.dependencies if name in self.execution)
        return base if not context and not allocation.semantic else base+'|'+repr((allocation.semantic,context))

    def _name(self,cache):return self.phase_names.get(cache,self._base_name(cache))

    def _registration(self,cache):
        return self.by_cache[cache]

    def _refresh(self,snapshot=None):
        self.snapshot=self.memory.snapshot() if snapshot is None else snapshot;self.dirty=False
        self._drop_bookkeeping()
        private={tuple(s['segment_pool_id']):0 for s in self.snapshot if tuple(s['segment_pool_id'])!=(0,0)}
        for s in self.snapshot:
            pool=tuple(s['segment_pool_id'])
            if pool in private:private[pool]+=s['total_size']
        entries=self._entries();refs={};static={};eligible=set()
        shared={(t.device,t.untyped_storage().data_ptr()):t.untyped_storage().nbytes() for t in self.shared_resources() if isinstance(t,torch.Tensor)}
        for r,entry in entries.values():
            for t in r.resources(entry).shared_tensors:
                shared[(t.device,t.untyped_storage().data_ptr())]=t.untyped_storage().nbytes()
        self.owner_tokens=weakref.WeakKeyDictionary()
        for token,(r,entry) in entries.items():
            owner=r.resources(entry).owner
            if owner is not None:self.owner_tokens.setdefault(owner,set()).add(token)
        signature=frozenset((cache,key,id(entry)) for (cache,key),(_,entry) in entries.items())
        if signature!=self.entry_signature:
            self.memory_epoch+=1;self.deferred.clear();self.pressure_failures.clear();self.entry_signature=signature
        for token,(r,entry) in entries.items():
            resource=r.resources(entry);owner=resource.owner
            pools=set(resource.pools)
            for pool in pools:refs.setdefault(pool,set()).add(token)
            closure=self._closure(token,entries)
            if not self._protected(closure,entries):eligible.add(token)
            tensors=resource.tensors
            for tensor in tensors:
                if not isinstance(tensor,torch.Tensor):continue
                if not getattr(self.memory,'owns',lambda value:True)(tensor):continue
                storage=tensor.untyped_storage();ptr=storage.data_ptr()
                if (tensor.device,ptr) in shared:continue
                if not any(s.get('address',0)<=ptr<s.get('address',0)+s['total_size'] for s in self.snapshot if tuple(s['segment_pool_id'])!=(0,0)):
                    static[(tensor.device,ptr)]=storage.nbytes()
        self.inventory=dict(private_reserved_bytes=sum(private.values()),
            private_allocated_bytes=sum(s['allocated_size'] for s in self.snapshot if tuple(s['segment_pool_id'])!=(0,0)),
            registered_private_reserved_bytes=sum(private.get(pool,0) for pool in refs),
            idle_private_reserved_upper_bound_bytes=sum(private.get(pool,0) for pool,owners in refs.items() if owners<=eligible),
            static_outside_private_bytes=sum(static.values()),entries=len(entries),idle_entries=len(eligible))
        self.inventory['shared_model_tensor_bytes']=sum(shared.values())
        self.static_storage=static;self.shared_storage=shared

    def _drop_bookkeeping(self):
        """Never keep a removed owner alive until a later allocator snapshot."""
        self.access={token:clock for token,clock in self.access.items() if token[1] in token[0].entries}
        for owner,tokens in list(self.owner_tokens.items()):
            live={token for token in tokens if token[1] in token[0].entries and
                  self._registration(token[0]).resources(token[0].entries[token[1]]).owner is owner}
            if live:self.owner_tokens[owner]=live
            else:del self.owner_tokens[owner]

    def _estimate(self,table,name,size):
        wanted=self._features(name,size)
        groups=[table[name]] if table.get(name) else [values for key,values in table.items() if key.split('|')[0]==name.split('|')[0]]
        estimates=[forecast(wanted,((self._features(name,shape),value) for shape,value in rows)) for rows in groups]
        estimates=[value for value in estimates if value is not None]
        if not estimates:return None
        margin=self.margin if table is self.capture_observations else (self.native_margin if table is self.observations else {})
        kind='capture' if table is self.capture_observations else 'native'
        evidence=self.error_evidence.get((kind,name))
        if evidence is not None:
            clock=self._context_clock(name)
            while evidence and clock-evidence[0][0]>=256:evidence.popleft()
            margin[name]=max((error for _,error in evidence),default=0)
        return max(0,int(max(estimates)+margin.get(name,0)))

    def _context_clock(self,name):
        base=name.split('|')[0].split('/')[0]
        r=self.by_name.get(base)
        return max(self.step_clock,r.cache.demand.clock) if r is not None else self.step_clock

    def _error(self,kind,name,value):
        evidence=self.error_evidence.setdefault((kind,name),deque())
        evidence.append((self._context_clock(name),max(0,value)))

    @staticmethod
    def _remember(table,name,size,value):
        rows=table.setdefault(name,[])
        for i,(shape,old) in enumerate(rows):
            if shape==size:rows[i]=(shape,max(old,value));return
        rows.append((size,value))

    def _close_phase(self):
        if self.phase is not None:
            name,size,allocated,offset,cache=self.phase
            if cache is not None and self.execution.get(cache.residency_name,('native',))[0]=='replay':name+='|replay'
            self.segments.append((name,size,allocated,max(allocated,self.memory.peak()-offset)))
            self.phase=None

    def _mark(self,name,size,cache=None):
        if not self.measuring:return
        # Calibration executes no replay/capture. Cache memory is constant within
        # each native interval; remove it from both the start and peak, even if
        # pressure retirement changes that baseline between intervals.
        self._refresh();raw=self.memory.allocated()
        ordinary=self._ordinary_allocated()-self.inventory.get('static_outside_private_bytes',0)
        if self.native_origin is None:self.native_origin=ordinary
        self.memory.reset_segment();self.phase=(name,size,ordinary,raw-ordinary,cache)

    def _record_demand(self,cache,size):
        history=self.operating.setdefault(cache,deque())
        clock=self.step_clock
        if history and history[-1][:2]==(self.mode,clock):
            prior=history.pop()[2]
            size=tuple(max(a,b) for a,b in zip(prior,size))
        history.append((self.mode,clock,size))
        while history and clock-history[0][1]>=256:history.popleft()
        name=self._base_name(cache)
        self.operating_features[name]=tuple(max(a,b) for a,b in zip(self.operating_features.get(name,size),size))

    def reserve(self,cache,allocation,staging_bytes,stage='staging',*,after=False,serving=None):
        """Metadata-only reservation BEFORE adapter gather/padding allocations."""
        if not self.active:return True
        name=self._phase_name(cache,allocation)
        stage_name=cache.residency_name+'/'+stage+name[len(cache.residency_name):]
        if after:stage_name+='|producer='+repr(self.execution.get(cache.residency_name))
        if serving is not None:stage_name+='|serving='+repr(self._allocation(cache,serving).capacity)
        if self.measuring:self._close_phase()
        size=allocation.capacity
        estimate=self._estimate(self.observations,stage_name,size)
        if estimate is None:
            after=self._estimate(self.observations,name,size)
            estimate=int(staging_bytes)+(self._full_envelope((cache,size)) if after is None else after)
        if serving is not None:self.proposals.add((cache,serving))
        try:fits=self.ensure(estimate,context=dict(path=stage,region=name,capacity=size,staging_bytes=staging_bytes))
        finally:
            if serving is not None:self.proposals.discard((cache,serving))
        self._mark(stage_name,size)
        return fits

    def _full_envelope(self,extra=None):
        wanted={}
        for cache,history in self.operating.items():
            rows=[size for mode,clock,size in history if mode==self.mode and self.step_clock-clock<256]
            if rows:wanted[self._base_name(cache)]=tuple(max(x) for x in zip(*rows))
        if extra is not None:
            cache,size=extra;name=self._base_name(cache)
            wanted[name]=tuple(max(a,b) for a,b in zip(wanted.get(name,size),size))
        eligible=[profile for profile in self.native_steps if wanted.keys()<=profile.features.keys()]
        if not eligible:return self.native_envelope
        names=sorted(set(wanted).union(*(profile.features for profile in eligible)))
        lengths={name:len(self._features(name,next(p.features[name] for p in eligible if name in p.features))) for name in names}
        def vector(features):
            return tuple(value for name in names for value in
                ((1,*self._features(name,features[name])) if name in features else (0,)*(lengths[name]+1)))
        profiles={vector(profile.features):profile for profile in eligible}
        def project(shape,value):
            profile=profiles[shape]
            if not profile.phases:
                return value*scaling(vector(wanted),shape)
            # Growing one region does not multiply the fixed encoder, decoder,
            # optimizer and other regions. Charge the growth of each measured
            # suffix separately, retaining the complete native peak as anchor.
            growth=0
            for name,size,required in profile.phases:
                target=wanted.get(name.split('|')[0],size)
                estimate=self._estimate(self.observations,name,target)
                if estimate is None:return value*scaling(vector(wanted),shape)
                growth+=max(0,estimate-required)
            return value+growth
        estimate=forecast(vector(wanted),((vector(p.features),p.peak) for p in eligible),project=project)
        return self.native_envelope if estimate is None else int(estimate)

    def before(self,cache,key,enabled=True,serving=None):
        if not self.active:return
        r=self._registration(cache);allocation=self._allocation(cache,key);size=allocation.capacity
        name=self._phase_name(cache,allocation);self.phase_names[cache]=name
        self.features[name]=size;self.requests[cache]=key;self._record_demand(cache,size)
        if self.measuring:self._close_phase()
        self.execution[r.name]=('native',size)
        rows=self.observations.get(name,[])
        covered=any(all(a<=b for a,b in zip(size,shape)) for shape,_ in rows)
        hit=(serving is not None or key in cache.entries) and enabled
        if not covered and not self.measuring and not hit:
            # Measure genuinely new native capacity as it occurs. Existing
            # replay stays enabled: a fallback is not permission to rerun the
            # entire pipeline natively or expose unrelated compiler contexts.
            all_rows=[row for n,values in self.observations.items()
                      if n.split('|')[0]==self._base_name(cache) for row in values]
            capacity_known=any(all(a<=b for a,b in zip(size,shape)) for shape,_ in all_rows)
            if not capacity_known:
                self.measuring=True
                self.native_origin=None
        if hit:
            self._mark(name,size,cache);return
        estimate=self._estimate(self.observations,name,size)
        if estimate is not None:self.ensure(estimate,context=dict(path='fallback',region=name,capacity=size))
        self._mark(name,size,cache)

    def accessed(self,cache,key):
        if not self.active:return
        self.clock+=1;token=(cache,key);self.current.add(token);self.access[token]=self.clock
        self.execution[cache.residency_name]=('replay',self._allocation(cache,key).capacity)
        resource=self._registration(cache).resources(cache.entries[key])
        pending=list(resource.dependencies);seen=set()
        while pending:
            owner=pending.pop()
            if owner in seen:continue
            seen.add(owner)
            for producer in self.owner_tokens.get(owner,()):self.access[producer]=self.clock
            pending.extend(getattr(owner,'producers',()))

    def allow_capture(self,cache,key,*,reserve=True):
        if not self.active:return True
        if self.measuring:return False
        if self.dirty:self._refresh()
        r=self._registration(cache);name=self._name(cache);allocation=self._allocation(cache,key);size=allocation.capacity
        deferred=self.deferred.get(cache)
        token=(key,self.memory_epoch,name,allocation.staging_bytes)
        if deferred is not None and deferred[0]==token and cache.demand.clock-deferred[1]<64:
            self.deferred_skips+=1;return False
        remaining=self._estimate(self.observations,name,size)
        if remaining is None:remaining=self._full_envelope()
        forecast=self._estimate(self.capture_observations,name,size)
        retained=self._estimate(self.capture_residency,name,size) or 0
        # Unknown first captures reserve measured fallback headroom, with visible
        # uncertainty; their transient peak is measured, not assumed zero cost.
        full=self._full_envelope()
        # Capture proposals are infrequent memory events. Current private live
        # counters must come from a fresh snapshot, not an earlier forward.
        self._refresh()
        ordinary_live=max(0,self._ordinary_allocated()-self.inventory.get('static_outside_private_bytes',0)-self.native_base_ordinary)
        # Capture warmup and the rest of the real step occur serially. Reserve
        # their maximum, adding the retained new cache only to future cuda_runtime.
        # Ordinary activations already live are released before the next step;
        # graph-private/static buffers are retained and cannot be subtracted.
        needed=max(forecast or 0,retained+remaining,retained+max(0,full-ordinary_live))+self._allocation(cache,key).staging_bytes
        if not reserve:
            # Count replacement happens after the step. Preview its feasibility
            # using exclusively owned pools that have no live autograd consumers.
            # Current/proposed service stays intact; no sync, GC or eviction.
            entries=self._entries();eligible=set();owners={}
            for token,(registration,entry) in entries.items():
                for pool in registration.resources(entry).pools:
                    owners.setdefault(pool,set()).add(token)
                closure=self._closure(token,entries)
                if not any(getattr(self._resource_owner(*entries[t]),'in_use',False) for t in closure):
                    eligible.add(token)
            disposable={pool for pool,tokens in owners.items() if tokens<=eligible}
            credit=sum(s['total_size'] for s in self.snapshot if tuple(s['segment_pool_id']) in disposable)
            return self._available(exact=True)+credit>=needed
        fits=self.ensure(needed,required=False,admission=(cache,key),context=dict(path='capture',region=name,capacity=size,
            remaining_bytes=remaining,transient_bytes=forecast,retained_bytes=retained,ordinary_live_bytes=ordinary_live))
        if not fits and getattr(self,'eviction_veto',False):return False
        if not fits:
            self.capture_deferrals+=1;self.boundary_pressure=True
            self.deferred[cache]=(token,cache.demand.clock)
            # Keep current compatible service. At the completed boundary, plan
            # space for this repeated-demand capture without active-step pins.
            # Don't evict for a forecast that cannot fit even without caches.
            future=max(forecast or 0,retained+full)+allocation.staging_bytes
            capacity=getattr(self.memory,'capacity',lambda:float('inf'))()
            if future+self.native_base_ordinary<=capacity and future>self.boundary_capture_need:
                self.boundary_capture_need=future;self.boundary_admission=(cache,key)
        elif forecast is None:self.unknown_captures+=1
        return fits

    def capture_started(self,cache):
        if not self.active:return
        self._refresh();self.memory.reset_segment()
        pools={}
        for segment in self.snapshot:
            pool=tuple(segment['segment_pool_id'])
            if pool!=(0,0):pools[pool]=pools.get(pool,0)+segment['total_size']
        self.pending=(cache,self.requests[cache],self._allocation(cache,self.requests[cache]).capacity,self.memory.allocated(),pools,set(self.static_storage))

    def capture_finished(self,cache):
        if not self.active or self.pending is None:return
        c,key,size,allocated,before,static_before=self.pending
        if c is not cache:raise RuntimeError('overlapping capture measurements are unsupported')
        peak=max(0,self.memory.peak()-allocated)
        name=self._name(cache);prediction=self._estimate(self.capture_observations,name,size)
        if prediction is not None:self._error('capture',name,peak-prediction)
        self._remember(self.capture_observations,name,size,peak)
        self.pending=None;self.step_changed=True;snapshot=self.memory.snapshot()
        self._refresh(snapshot)
        # Ownership growth, not net free-memory change: unrelated releases must
        # never cancel the candidate's physical footprint.
        entry=cache.entries.get(key)
        if entry is not None:
            resource=self._registration(cache).resources(entry)
            owned_pools=set(resource.pools);pools={}
            for segment in snapshot:
                pool=tuple(segment['segment_pool_id'])
                if pool in owned_pools:pools[pool]=pools.get(pool,0)+segment['total_size']
            static={}
            for tensor in resource.tensors:
                if not isinstance(tensor,torch.Tensor) or not getattr(self.memory,'owns',lambda value:True)(tensor):continue
                storage=tensor.untyped_storage();token=(tensor.device,storage.data_ptr())
                if token not in static_before and token in self.static_storage:static[token]=storage.nbytes()
            retained=sum(max(0,value-before.get(pool,0)) for pool,value in pools.items())+sum(static.values())
            self._remember(self.capture_residency,name,size,retained)

    def _entries(self):
        return {(r.cache,key):(r,entry) for r in self.registrations for key,entry in r.cache.entries.items()}

    def _closure(self,token,entries):
        closure={token}
        while True:
            owners={r.resources(entry).owner for t in closure for r,entry in (entries[t],)};owners.discard(None)
            extra={t for t,(r,entry) in entries.items() if any(p in owners for p in r.resources(entry).dependencies)}
            if extra<=closure:return closure
            closure|=extra

    def _protected(self,closure,entries):
        return any(t in self.current or t in self.proposals or
            getattr(self._resource_owner(*entries[t]),'in_use',False) for t in closure)

    def _pressure_key(self,needed,required,context):
        lifetimes=tuple((id(r.cache),key,id(self._resource_owner(r,entry)),
                         getattr(self._resource_owner(r,entry),'in_use',False))
                        for r in self.registrations for key,entry in r.cache.entries.items())
        return (self.memory_epoch,needed,required,repr(context),frozenset(self.current|self.proposals),lifetimes)

    def _recent_shortage(self,key,available):
        previous=self.pressure_failures.get(key)
        if previous is None:return False
        clock,bound,allocated,gap=previous
        improved=max(available-bound,allocated-self.memory.allocated())
        return self.ensure_clock-clock<64 and improved<gap

    def _shortage(self,key,bound,available,needed):
        self.pressure_failures[key]=(self.ensure_clock,bound,self.memory.allocated(),max(1,needed-available))
        if len(self.pressure_failures)>128:self.pressure_failures.pop(next(iter(self.pressure_failures)))

    def _quiesce(self):
        self._drop_bookkeeping();self.memory.synchronize();self.memory.collect();self._refresh()

    def _release_closure(self,entries,closure):
        """One quiescent transaction; drop every bookkeeping root before GC."""
        retired=[weakref.ref(owner) for token in closure
                 for owner in (self._resource_owner(*entries[token]),) if owner is not None]
        pools={pool for token in closure for pool in entries[token][0].resources(entries[token][1]).pools}
        pools-={pool for token,(r,entry) in entries.items() if token not in closure for pool in r.resources(entry).pools}
        ordered=[];remaining=set(closure)
        while remaining:
            leaf=next(t for t in remaining if not any(self._resource_owner(*entries[t]) in entries[u][0].resources(entries[u][1]).dependencies for u in remaining if u!=t))
            ordered.append(leaf);remaining.remove(leaf)
        for token in ordered:
            r,removed=entries.pop(token);r.release(token[1]);r.cache.evictions+=1
            self.access.pop(token,None);del removed
        self._drop_bookkeeping()
        # Most entries die by reference counting. Avoid rescanning the entire
        # compiler/model Python heap after every victim. Escalate for old cycles
        # or exclusive pools that demonstrably remain after the cheap collection.
        getattr(self.memory,'collect_released',self.memory.collect)();self._refresh()
        remaining={tuple(s['segment_pool_id']) for s in self.snapshot}
        if any(ref() is not None for ref in retired) or pools & remaining:
            self.memory.collect();self._refresh()
        return ordered

    @staticmethod
    def _veto_recent(closure,admission):
        if admission is None:return False
        victims=[(cache,key) for cache,key in closure
                 if cache.exceeds_capacity(key,*admission) and cache.demand.was_required(key)]
        if not victims:return False
        admission[0].remember_veto(admission[1],victims)
        return True

    def count_replacement_vetoed(self,cache,key):
        """A full cache must evict: check that victim before memory forecasting."""
        entries=self._entries()
        for victim in cache.demand.eviction_order(cache.entries):
            closure=self._closure((cache,victim),entries)
            # This is a completed-step proposal: current serving/proposal pins
            # expire there. Live autograd owners still cannot be retired.
            if not any(getattr(self._resource_owner(*entries[t]),'in_use',False) for t in closure):
                return self._veto_recent(closure,(cache,key))
        return False

    def finish_counts(self):
        """Drain all pending count replacements in one completed-step transaction.

        Pressure reclamation remains incremental: only local count replacements
        can select their full release set before physical memory is measured.
        """
        if self.active:return False
        pending = [r.cache for r in self.registrations
                   if r.cache.retirement is not None and r.cache.retirement.needed(r.cache)]
        if not pending:return False
        self.ensure_clock+=1
        context=dict(path='count_replacement',requests=[(c.residency_name,repr(c.retirement.pending)) for c in pending])
        key=self._pressure_key(0,False,context)
        if self._recent_shortage(key,0):
            self.pressure_skips+=1
            return False
        entries=self._entries();selected=set();vetoed=set()
        for cache in pending:
            # A previously chosen producer closure may already free this cache.
            if sum((cache,key) not in selected for key in cache.entries)<cache.limit:
                cache.retirement.pending=None
                continue
            for candidate in cache.demand.eviction_order(cache.entries):
                if (cache,candidate) in selected:continue
                closure=self._closure((cache,candidate),entries)
                if self._protected(closure,entries):continue
                if self._veto_recent(selected|closure,(cache,cache.retirement.pending)):
                    vetoed.add(cache);break
                selected|=closure
                cache.retirement.pending=None
                break
            else:cache.retirement.blocked+=1
        if selected:
            self._quiesce();entries=self._entries()
            self._release_closure(entries,selected)
        # Shared closures may satisfy later requests even when their own oldest
        # candidate was protected. Do not retain obsolete replacement requests.
        blocked=[]
        for cache in pending:
            if len(cache.entries)<cache.limit:cache.retirement.pending=None
            elif cache.retirement.pending is not None and cache not in vetoed:blocked.append(cache)
        if blocked:
            context=dict(path='count_replacement',requests=[(c.residency_name,repr(c.retirement.pending)) for c in blocked])
            self._shortage(self._pressure_key(0,False,context),0,float('-inf'),0)
        return bool(selected)

    def trim(self,cache,*,limit=None,byte_budget=None,footprint=lambda:0,incoming=0,keep=(),admission=None):
        """Reclaim a cache's local excess with one safe synchronization.

        Local limits concern disposable cache residency, not hardware capacity.
        Active autograd owners and their consumers remain protected. Forward-only
        entries may be released after queued uses finish, even if accessed in
        this step; their consumers already own copied results.
        """
        limit=cache.limit if limit is None else limit
        keep=set(keep)
        def excessive():
            return len(cache.entries)>limit or (byte_budget is not None and footprint()+incoming>byte_budget)
        if not excessive():return True
        if set(cache.entries)<=keep:return False
        if admission is not None:
            entries=self._entries()
            for key in cache.demand.eviction_order(cache.entries):
                if key in keep:continue
                closure=self._closure((cache,key),entries)
                if any(c is cache and k in keep for c,k in closure):continue
                pinned={t for t in closure if self._resource_owner(*entries[t]) is not None}
                if self._protected(pinned,entries):continue
                if self._veto_recent(closure,admission):return False
                break
        self._quiesce();entries=self._entries()
        for candidate in cache.demand.eviction_order(cache.entries):
            if not excessive():break
            if candidate in keep:continue
            closure=self._closure((cache,candidate),entries)
            if any(t[0] is cache and t[1] in keep for t in closure):continue
            # No-grad replay has no outstanding autograd owner. Its output use
            # completes at the single synchronization above.
            pinned={t for t in closure if self._resource_owner(*entries[t]) is not None}
            if self._protected(pinned,entries):continue
            if self._veto_recent(closure,admission):return False
            self._release_closure(entries,closure)
        return not excessive()

    def _oldest_closure(self,entries):
        eligible=[]
        for token,(r,entry) in entries.items():
            closure=self._closure(token,entries)
            if self._protected(closure,entries):continue
            rank=(max(self.access.get(t,-1) for t in closure),
                  any(t[1] in entries[t][0].cache.demand.recent for t in closure),len(closure))
            eligible.append((rank,closure))
        return min(eligible,key=lambda item:item[0])[1] if eligible else None

    def ensure(self,needed,required=True,context=None,admission=None):
        self.eviction_veto=False
        self.ensure_clock+=1
        if self.dirty:self._refresh()
        available=self._available()
        if available>=needed:return True
        key=self._pressure_key(needed,required,context)
        if self._recent_shortage(key,available):self.pressure_skips+=1;return False
        bound=available
        self._refresh();available=self._available(exact=True)
        if available>=needed:return True
        # The veto needs only CPU request clocks; run it before quiescence/GC.
        if admission is not None:
            closure=self._oldest_closure(self._entries())
            if closure is not None and self._veto_recent(closure,admission):
                self.eviction_veto=True
                return False
        # Reclamation is an explicit quiescent event, not a per-hit operation.
        self._quiesce();available=self._available(exact=True)
        entries=self._entries()
        while available<needed and entries:
            closure=self._oldest_closure(entries)
            if closure is None:break
            before=available
            if self._veto_recent(closure,admission):
                self.eviction_veto=True
                return False
            ordered=self._release_closure(entries,closure);available=self._available(exact=True)
            self.reclaims+=len(ordered)
            self.events.append(dict(kind='reclaim',context=context,required_bytes=needed,available_before=before,available_after=available,
                victims=[dict(region=self._registration(c).name,capacity=self._allocation(c,k).capacity,key=repr(k)[:160]) for c,k in ordered]))
        if available>=needed:return True
        self.events.append(dict(kind='insufficient_headroom',context=context,required_bytes=needed,available_bytes=available,required=required))
        self._shortage(self._pressure_key(needed,required,context),bound,available,needed)
        # Forecasts guide reclamation, never impose a lower hardware limit.
        # Ordinary execution proceeds; actual allocator OOM remains an error.
        return False

    def end_step(self):
        if not self.active:return
        if self.measuring and self.phase is not None:
            self._close_phase()
            for i,(name,size,allocated,peak) in enumerate(self.segments):
                suffix=max(s[3] for s in self.segments[i:])
                value=max(0,suffix-allocated);prediction=self._estimate(self.observations,name,size)
                if prediction is not None:self._error('native',name,value-prediction)
                self._remember(self.observations,name,size,value)
            observed=max(s[3] for s in self.segments)-self.native_origin
            if self.calibrating:
                self.native_base_ordinary=max(self.native_base_ordinary,self.native_origin)
            self.last_calibration=[dict(region=n,capacity=s,ordinary_start=a,ordinary_suffix_peak=max(x[3] for x in self.segments[i:])) for i,(n,s,a,_) in enumerate(self.segments)]
            if self.calibrating:
                previous=next((i for i,p in enumerate(self.native_steps) if p.features==self.operating_features),None)
                phases=tuple((name,size,max(0,max(x[3] for x in self.segments[i:])-allocated))
                             for i,(name,size,allocated,_) in enumerate(self.segments))
                profile=NativeStep(dict(self.operating_features),observed,phases)
                if previous is None:self.native_steps.append(profile)
                elif observed>=self.native_steps[previous].peak:self.native_steps[previous]=profile
                self.native_envelope=max(self.native_envelope,observed)
            self.modes.add(self.mode);self.calibration_steps+=1
            self.memory_epoch+=1;self.deferred.clear()
        changed=self.measuring or self.step_changed or self.boundary_pressure
        self.active=False;self.calibrating=False;self.measuring=False;self.current.clear();self.boundary_pressure=False
        # No snapshots/mem_get_info on steady replay hits or ordinary boundaries.
        if changed:
            native=self._full_envelope()
            self.ensure(native)
            if self.boundary_capture_need>native:
                self.ensure(self.boundary_capture_need,required=False,admission=self.boundary_admission)
        # Demand-history turnover alone does not require calibration. Native
        # misses measure new capacity in place; forecasts and pressure-driven
        # reclamation continue to reserve the rest of the optimizer step.
        for r in self.registrations:
            keep=set(r.cache.entries)|set(r.cache.demand.recent)
            r.cache.allocations={key:value for key,value in r.cache.allocations.items() if key in keep}

    def clear_step(self):
        """Called by the adapter after its quiescent clear; estimates survive."""
        self.active=self.calibrating=self.measuring=False;self.current.clear();self.pending=None
        self.requests.clear();self.phase=None;self.dirty=True
        self.deferred.clear()
        self.operating.clear();self.proposals.clear()
        self.owner_tokens.clear();self.access.clear();self.entry_signature=None
        self.pressure_failures.clear()
        self.static_storage.clear();self.shared_storage.clear()

    def stats(self):
        return dict(native_complete_step_incremental_bytes=self.native_envelope,
                    capture_deferrals=self.capture_deferrals,reclaimed_entries=self.reclaims,
                    deferred_capture_rechecks_avoided=self.deferred_skips,
                    unchanged_pressure_rechecks_avoided=self.pressure_skips,
                    calibration_steps=self.calibration_steps,unmeasured_capture_forecasts=self.unknown_captures,
                    current_complete_step_incremental_bytes=self._full_envelope(),
                    native_base_ordinary_bytes=self.native_base_ordinary,last_calibration=self.last_calibration,
                    observations={k:len(v) for k,v in self.observations.items()},
                    native_prediction_error_bytes=dict(self.native_margin),capture_prediction_error_bytes=dict(self.margin),
                    inventory_at_last_memory_event=self.inventory,
                    events=list(self.events)[-32:])
