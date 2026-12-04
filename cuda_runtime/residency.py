"""Shared graph residency and empirical complete-step fallback headroom.

One coordinator serves one serialized training pipeline. No model imports,
allocation retry, hardware-fraction budget, or per-hit device synchronization.
Unknown shapes are estimates, never a promise that an arbitrary first step fits.
"""
from dataclasses import dataclass, field, replace
from contextlib import contextmanager
import gc
import math
import weakref
from collections import deque, defaultdict
import torch
from cuda_runtime import memory_metrics
from cuda_runtime.spec import Allocation,Resources
from cuda_runtime.accounting import private_pool_reserved
from cuda_runtime.estimates import forecast,scaling,fixed_work_forecast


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
    serial_working_set: bool = False


@dataclass
class NativeStep:
    """Complete native peak and phase suffixes used to project regional growth."""
    features: dict
    peak: int
    # Native suffix requirements include backward, measured at each phase.
    phases: tuple = ()


@dataclass(frozen=True)
class ExchangePlan:
    allowed: bool
    reason: str
    victims: frozenset
    witness: tuple
    required_bytes: int
    available_bytes: int
    epoch: tuple
    details: dict = field(default_factory=dict)
    additions: tuple = ()
    first: object = None
    completed: bool = False

    def __bool__(self):
        return self.allowed

    @property
    def defer_steps(self):
        stages = self.details.get('stages', ())
        return stages[0]['step_offset'] if stages else 0


class ResidencyManager:
    def __init__(self,memory=None,*,shared_resources=lambda:(),max_order_nodes=64,error_history=256):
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
        self.retained_margin = {}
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
        self.scheduler = None
        self._planning_memo = None
        self.last_exchange_failure = None
        if type(max_order_nodes) is not int or max_order_nodes < 1 or error_history < 1:
            raise ValueError('positive phase-order and error-history bounds required')
        self.max_order_nodes = max_order_nodes
        self.error_history = error_history
        self.estimate_epoch = 0
        self.inventory_epoch = 0
        self.inventory_observations = 0
        self._inventory_signature = None
        self._prepared = None
        self._phase_prefix = {}
        self._capture_transients = {}
        self._retained_errors = defaultdict(deque)
        self._transient_errors = defaultdict(deque)
        self._capture_feedback = None
        self._phase_order = []
        self._last_phase_order = ()
        self.exchange_checks = self.exchange_truncations = 0
        self.feedback_observations = 0
        self.optional_fixed = set()  # caller-declared caches, never region-name inference
        self.shared_caches = set()
        self.invocations = []
        self.last_invocations = ()
        self.request_contexts = {}
        self.capture_pool_metadata = {}
        self.capture_producer_ids = {}
        self._training_requests = {}
        self._standalone_residency = {}
        self._standalone_capture = {}
        self._capture_warmup = {}
        self._pool_marginals = {}
        self._shared_capture_baseline = None
        self._prospective_victims = frozenset()

    def register(self,cache,name,size,release,*,resources=lambda entry:Resources(),features=None,dependencies=(),
                 serial_working_set=False):
        registration=Registration(cache,name,size,release,resources,features,tuple(dependencies),serial_working_set)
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
        self.requests.clear()
        self._phase_order = []
        if self.scheduler is not None:
            self.scheduler.begin_step()
        self.invocations = []
        self.last_invocations = () if not self.last_invocations else self.last_invocations
        self.request_contexts.clear()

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
        mode = self.mode
        if mode is None:
            mode = str(torch.get_autocast_dtype('cuda')) if torch.is_autocast_enabled('cuda') else 'fp32'
        return cache.residency_name if mode == 'fp32' else cache.residency_name+'/'+mode

    def _phase_name(self,cache,allocation):
        base=self._base_name(cache);r=self._registration(cache)
        if not torch.is_grad_enabled():base+='|nograd'
        context=tuple((name,*self.execution[name]) for name in r.dependencies if name in self.execution)
        name = base if not context and not allocation.semantic else base+'|'+repr((allocation.semantic,context))
        invocation = self.request_contexts.get(cache)
        if invocation is not None and invocation[0] in ('ntp', 'capture'):
            invocation = ('ntp',)
        return name if invocation is None else name+'|invocation='+repr(invocation)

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
        # One physical inventory, deduplicated by actual pool/storage identity.
        pools = defaultdict(set)
        storage_owners = defaultdict(set)
        storage_bytes = {}
        for token, (registration, entry) in self._entries().items():
            resource = registration.resources(entry)
            for pool in resource.pools:
                pools[tuple(pool)].add(token)
            for tensor in resource.tensors:
                if not isinstance(tensor, torch.Tensor):
                    continue
                if not getattr(self.memory, 'owns', lambda value: True)(tensor):
                    continue
                storage = tensor.untyped_storage()
                identity = (tensor.device, storage.data_ptr())
                if identity in self.static_storage:
                    storage_owners[identity].add(token)
                    storage_bytes[identity] = storage.nbytes()
        pool_bytes = defaultdict(int)
        for segment in self.snapshot:
            pool = tuple(segment['segment_pool_id'])
            if pool != (0, 0):
                pool_bytes[pool] += segment['total_size']
        self.inventory_observations += 1
        available = int(self._available(exact=True))
        ordinary_live = int(self._ordinary_live_bytes())
        allocated = int(self.memory.allocated())
        self._prepared = dict(available=available, ordinary_live=ordinary_live,
                              available_at_refresh=available,
                              ordinary_live_at_refresh=ordinary_live,
                              allocated_at_refresh=allocated,
                              private_at_refresh=dict(pool_bytes),
                              entry_epoch=self.memory_epoch,
                              entry_signature=self.entry_signature,
                              pool_owners=dict(pools), pool_bytes=dict(pool_bytes),
                              storage_owners=dict(storage_owners), storage_bytes=storage_bytes)
        # Marginal growth belongs to a physical pool, not its reservation size.
        # Prune only after a real inventory refresh, never for a hypothetical
        # retirement that may be vetoed and leave its pool intact.
        live_pools = set(pools) & set(pool_bytes)
        self._pool_marginals = {name: kept for name, rows in self._pool_marginals.items()
                               if (kept := [row for row in rows if row[1] in live_pools])}
        self._record_inventory_state()

    def _drop_bookkeeping(self):
        """Never keep a removed owner alive until a later allocator snapshot."""
        self.access={token:clock for token,clock in self.access.items() if token[1] in token[0].entries}
        for owner,tokens in list(self.owner_tokens.items()):
            live={token for token in tokens if token[1] in token[0].entries and
                  self._registration(token[0]).resources(token[0].entries[token[1]]).owner is owner}
            if live:self.owner_tokens[owner]=live
            else:del self.owner_tokens[owner]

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

    def before(self,cache,key,enabled=True,serving=None,*,context=None):
        self.note_invocation(cache,key=key,context=context)
        if self.active and cache in self.shared_caches and context is not None and context[0] == 'ntp':
            name=self._phase_name(cache,self._allocation(cache,key))
            size=self._allocation(cache,key).capacity
            covered=any(shape==size for phase in (name,name+'|replay') for shape,_ in self.observations.get(phase,()))
            if not covered and not self.measuring:
                self.measuring=True;self.native_origin=None
        if cache not in self._phase_order:
            self._phase_order.append(cache)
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
                      if n.split('|')[0]==self._base_name(cache)
                      and ('nograd' in n.split('|'))==('nograd' in name.split('|'))
                      for row in values]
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
        """Stable-region admission through the shared whole-exchange authority.

        Economic regions submit their scored plan directly. For a stable region,
        select disposable LRU closures, then preflight before any destruction.
        """
        if not self.active:return True
        if self.measuring:return False
        if key in cache.entries:return True
        if self.dirty:self._refresh()
        allocation=self._allocation(cache,key)
        if key not in cache.allocations:
            cache.describe(key,allocation.capacity,allocation.semantic,allocation.staging_bytes)
        context=(key,self.memory_epoch,self._name(cache),allocation.staging_bytes)
        prior=self.deferred.get(cache)
        if prior is not None and prior[0]==context and cache.demand.clock-prior[1]<64:
            self.deferred_skips+=1
            return False
        self.prepare_inventory()
        entries=self._entries();victims=set()
        def eligible(closure):
            if any(c in self.optional_fixed for c,k in closure):return False
            if any(getattr(self._resource_owner(*entries[t]),'in_use',False) for t in closure):return False
            return not reserve or not closure & (self.current|self.proposals)
        if cache.limit is not None and len(cache.entries)>=cache.limit:
            for old in cache.demand.eviction_order(cache.entries):
                closure=self._closure((cache,old),entries)
                if eligible(closure):
                    victims.update(closure)
                    break
            else:
                # Queueing a count replacement does not itself release memory.
                return not reserve
        while True:
            plan=self.preview_exchange(victims,((cache,key),),
                first=(cache,key) if reserve else None,completed=not reserve)
            if plan:
                if not reserve:return True
                if not plan.defer_steps and (not plan.victims or self.execute_exchange(plan)):
                    self.deferred.pop(cache,None)
                    return True
                break
            if not reserve or plan.reason not in ('capture_headroom','remaining_step_headroom'):break
            choices=[]
            for token in entries:
                if token in victims:continue
                closure=self._closure(token,entries)
                if eligible(closure):
                    choices.append(((max(self.access.get(t,-1) for t in closure),len(closure)),closure))
            if not choices:break
            victims.update(min(choices,key=lambda row:row[0])[1])
        self.capture_deferrals+=1
        self.deferred[cache]=(context,cache.demand.clock)
        self.events.append(dict(kind='capture_refused',region=cache.residency_name,
            capacity=allocation.capacity,reason=plan.reason,
            details=plan.details))
        return False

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

    def finish_counts(self):
        changed = self._finish_counts()
        if self.scheduler is not None and not self.active:
            self.scheduler.boundary()
        return changed

    def _finish_counts(self):
        """Preflight stable count replacements and retire their closures once."""
        if self.active:return False
        pending=[r.cache for r in self.registrations
            if r.cache.retirement is not None and r.cache.retirement.needed(r.cache)]
        if not pending:return False
        entries=self._entries();selected=set();additions=[]
        for cache in pending:
            key=cache.retirement.pending
            if key not in cache.allocations:
                allocation=self._allocation(cache,key)
                cache.describe(key,allocation.capacity,allocation.semantic,allocation.staging_bytes)
            if sum(c is cache for c,k in selected)<len(cache.entries)-cache.limit+1:
                for old in cache.demand.eviction_order(cache.entries):
                    closure=self._closure((cache,old),entries)
                    if any(c in self.optional_fixed for c,k in closure):continue
                    if self._protected(closure,entries):continue
                    selected.update(closure)
                    break
                else:
                    cache.retirement.blocked+=1
                    continue
            additions.append((cache,key))
        if not additions:return False
        self.prepare_inventory()
        plan=self.preview_exchange(selected,additions,completed=True)
        if not plan or not self.execute_exchange(plan):
            for cache,key in additions:cache.retirement.blocked+=1
            return False
        for cache,key in additions:
            if cache.limit is None or len(cache.entries)<cache.limit:cache.retirement.pending=None
        return bool(selected)

    def trim(self,cache,*,limit=None,byte_budget=None,footprint=lambda:0,incoming=0,keep=()):
        """Reclaim a cache's local excess with one safe synchronization.

        Local limits concern disposable cache residency, not hardware capacity.
        Active autograd owners and their consumers remain protected. Forward-only
        entries may be released after queued uses finish, even if accessed in
        this step; their consumers already own copied results.
        """
        limit=cache.limit if limit is None else limit
        keep=set(keep)
        def excessive():
            return (limit is not None and len(cache.entries)>limit) or (byte_budget is not None and footprint()+incoming>byte_budget)
        if not excessive():return True
        if set(cache.entries)<=keep:return False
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
        self.ensure_clock+=1
        if self.dirty:self._refresh()
        available=self._available()
        if available>=needed:return True
        key=self._pressure_key(needed,required,context)
        if self._recent_shortage(key,available):self.pressure_skips+=1;return False
        bound=available
        self._refresh();available=self._available(exact=True)
        if available>=needed:return True
        # Reclamation is an explicit quiescent event, not a per-hit operation.
        self._quiesce();available=self._available(exact=True)
        entries=self._entries()
        while available<needed and entries:
            closure=self._oldest_closure(entries)
            if closure is None:break
            before=available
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
        if self.invocations:self.last_invocations=tuple(self.invocations)
        measuring=self.measuring
        baseline=self.native_origin if self.calibrating else self.native_base_ordinary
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
        if measuring and self.segments and baseline is not None:
            for name,size,allocated,_ in self.segments:
                self._remember(self._phase_prefix,name,size,max(0,allocated-baseline))
            self.estimate_epoch+=1
        if self._phase_order:self._last_phase_order=tuple(self._phase_order)

    def clear_step(self):
        """Called by the adapter after its quiescent clear; estimates survive."""
        self.active=self.calibrating=self.measuring=False;self.current.clear();self.pending=None
        self.requests.clear();self.phase=None;self.dirty=True
        self.deferred.clear()
        self.operating.clear();self.proposals.clear()
        self.owner_tokens.clear();self.access.clear();self.entry_signature=None
        self.pressure_failures.clear()
        self.static_storage.clear();self.shared_storage.clear()
        self._prepared=None;self._inventory_signature=None
        self._phase_order=[];self._last_phase_order=()
        self._planning_memo=None;self._capture_feedback=None
        self.invocations.clear();self.last_invocations=();self.request_contexts.clear()
        self._prospective_victims=frozenset();self._shared_capture_baseline=None
        self._pool_marginals.clear()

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
                    retained_prediction_error_bytes=dict(self.retained_margin),
                    inventory_at_last_memory_event=self.inventory,
                    events=list(self.events)[-32:],
                    optional_exchange_checks=self.exchange_checks,
                    optional_order_search_truncations=self.exchange_truncations,
                    observed_capture_error_samples=self.feedback_observations,
                    planning_estimate_epoch=self.estimate_epoch,
                    planning_inventory_epoch=self.inventory_epoch,
                    inventory_observations=self.inventory_observations)

    def _estimate_base(self,table,name,size):
        wanted=self._features(name,size)
        groups=[table[name]] if table.get(name) else [values for key,values in table.items() if key.split('|')[0]==name.split('|')[0]
            and ('nograd' in key.split('|'))==('nograd' in name.split('|'))]
        registration=self.by_name.get(name.split('|')[0].split('/')[0])
        fixed_work=(registration is not None and registration.serial_working_set
                    and (table is self.capture_observations or table is self.capture_residency))
        estimates=[fixed_work_forecast(size,rows,features=lambda shape:self._features(name,shape))
                   if fixed_work else forecast(wanted,((self._features(name,shape),value) for shape,value in rows))
                   for rows in groups]
        estimates=[value for value in estimates if value is not None]
        if not estimates:return None
        if table is self.capture_observations:kind,margin='capture',self.margin
        elif table is self.capture_residency:kind,margin='retained',self.retained_margin
        else:kind,margin='native',self.native_margin
        evidence=self.error_evidence.get((kind,name))
        if evidence is not None:
            clock=self._context_clock(name)
            while evidence and clock-evidence[0][0]>=256:evidence.popleft()
            margin[name]=max((error for _,error in evidence),default=0)
        return max(0,int(max(estimates)+margin.get(name,0)))

    def _estimate(self, table, name, size):
        value = self._estimate_base(table, name, size)
        if value is None or table is not self.capture_residency:
            return value
        # Never inflate an exact measured requirement with extrapolation error.
        if any(shape == size for shape, _ in table.get(name, ())):
            return value
        return int(math.ceil(value*self._error_bound(self._retained_errors, name, 1.)))

    def _error_bound(self, rows, name, default):
        evidence = rows.get(name)
        if not evidence:
            return default
        clock = self._context_clock(name)
        while evidence and clock-evidence[0][0] >= self.error_history:
            evidence.popleft()
        return max((value for _, value in evidence), default=default)

    def _profile_estimate(self, table, name, size):
        rows = table.get(name, ())
        if not rows:
            return None
        value = forecast(self._features(name, size),
                         ((self._features(name, shape), amount) for shape, amount in rows))
        return None if value is None else int(math.ceil(value))

    def _ordinary_live_bytes(self):
        return max(0, self._ordinary_allocated()
                   - self.inventory.get('static_outside_private_bytes', 0)
                   - self.native_base_ordinary)

    def _record_inventory_state(self):
        """Version physical feasibility, independently of observation freshness.

        Use primitive ownership identities/capacities, never replay owners,
        tensors, entries or their ephemeral Python object references. A repeated
        allocator observation cannot reset otherwise-stable investment evidence.
        """
        prepared = self._prepared
        def owners(tokens):
            return frozenset((id(cache), cache.residency_name, repr(key),
                              tuple(self._allocation(cache, key).capacity))
                             for cache, key in tokens)
        signature = (prepared['available'], prepared['ordinary_live'],
            frozenset((tuple(pool), size,
                       owners(prepared['pool_owners'].get(pool, ())))
                      for pool, size in prepared['pool_bytes'].items()),
            frozenset((str(storage[0]), storage[1], size,
                       owners(prepared['storage_owners'].get(storage, ())))
                      for storage, size in prepared['storage_bytes'].items()))
        if signature != self._inventory_signature:
            self._inventory_signature = signature
            self.inventory_epoch += 1

    def completed_inventory(self):
        """Rebase a completed-boundary planning view without a snapshot/sync.

        Only call after the cheap policy gate says a real decision is due. All
        replay pool allocations are persistent between tracked capture/release
        events in this serialized runtime. Native reservation counters verify
        that the pool map remains unchanged; they do not measure private live
        allocations. Actual execute_exchange always refreshes/revalidates before
        retirement, independently of this advisory scoring view.

        Return False if the lifecycle/private-pool context is stale: no positive
        credit is then granted. A real memory-event refresh is required before
        optional execution; logical dictionary deletion never supplies credit.
        """
        prepared = self._prepared
        if self.active or prepared is None or self.dirty:
            return False
        signature = frozenset((cache, key, id(entry))
                              for (cache, key), (_, entry) in self._entries().items())
        if (prepared['entry_epoch'] != self.memory_epoch
                or signature != prepared['entry_signature']):
            return False
        counter = getattr(self.memory, 'private_reserved', None)
        if counter is not None:
            current_private = counter()
        elif isinstance(self.memory, CudaMemory):
            current_private = private_pool_reserved()
        else:
            return False
        current_private = {tuple(pool): int(value) for pool, value in current_private.items()
                           if tuple(pool) != (0, 0) and value > 0}
        if current_private != prepared['private_at_refresh']:
            return False
        allocated = int(self.memory.allocated())
        delta = prepared['allocated_at_refresh']-allocated
        available = max(0, prepared['available_at_refresh']+delta)
        ordinary_live = max(0, prepared['ordinary_live_at_refresh']-delta)
        if (available, ordinary_live) != (prepared['available'], prepared['ordinary_live']):
            prepared['available'] = available
            prepared['ordinary_live'] = ordinary_live
        self._record_inventory_state()
        prepared['completed_counter_view'] = True
        return True

    def prepare_inventory(self):
        """Call once at a genuine planning/capture/reclamation memory event."""
        self._refresh()
        # An actual admission opportunity also observes its mixed-path prefix.
        # Reuse the counters already obtained by this memory event; all-native
        # calibration alone cannot cover borrowed/replay upstream semantics.
        if self.active and self._phase_order:
            cache = self._phase_order[-1]
            key = self.requests.get(cache)
            if key is not None:
                name = self._name(cache)
                size = self._allocation(cache, key).capacity
                prefix = self._prepared['ordinary_live']
                prior = max((value for shape, value in self._phase_prefix.get(name, ())
                             if shape == size), default=None)
                if prior is None or prefix > prior:
                    self._remember(self._phase_prefix, name, size, prefix)
                    self.estimate_epoch += 1
        return self.planning_epoch

    def _release_credit(self, victims):
        prepared = self._prepared
        return sum(prepared['pool_bytes'].get(pool, 0)
                   for pool, owners in prepared['pool_owners'].items() if owners <= victims) + sum(
                       prepared['storage_bytes'][storage]
                       for storage, owners in prepared['storage_owners'].items() if owners <= victims)

    def execute_exchange(self, plan):
        """Revalidate before destructive retirement, then verify physical release."""
        self.last_exchange_failure = None
        if (not plan.allowed or plan.completed and self.active
                or plan.first is not None and self.active and plan.defer_steps):
            self.last_exchange_failure = plan if not plan else replace(
                plan, allowed=False, reason='capture_opportunity')
            return False
        self.prepare_inventory()
        checked = self.preview_exchange(plan.victims, plan.additions,
                                        first=plan.first, completed=plan.completed)
        if not checked or checked.first is not None and self.active and checked.defer_steps:
            self.last_exchange_failure = checked if not checked else replace(
                checked, allowed=False, reason='capture_opportunity')
            return False
        if checked.victims:
            self._quiesce()
            checked = self.preview_exchange(checked.victims, checked.additions,
                                            first=checked.first, completed=checked.completed)
            if not checked or checked.first is not None and self.active and checked.defer_steps:
                self.last_exchange_failure = checked if not checked else replace(
                    checked, allowed=False, reason='capture_opportunity')
                return False
            self._release_closure(self._entries(), checked.victims)
        # Logical ownership is not release evidence. Revalidate the COMPLETE
        # remaining witness against actual post-release availability, including
        # future phase prefixes; checking only its first byte requirement could
        # miss a later-stage or partial-release shortage.
        verified = self.preview_exchange((), checked.additions, first=checked.first,
                                         completed=checked.completed)
        if not verified:
            self.last_exchange_failure = verified
            self.events.append(dict(kind='exchange_release_shortfall',
                                    required_bytes=checked.required_bytes,
                                    available_bytes=int(self._prepared['available']),
                                    reason=verified.reason))
            return False
        return verified

    @property
    def planning_epoch(self):
        # No allocator call, owner retention, or opaque-key inspection.
        lifetimes = tuple((id(cache), key, id(self._resource_owner(reg, entry)),
                           bool(getattr(self._resource_owner(reg, entry), 'in_use', False)))
                          for (cache, key), (reg, entry) in self._entries().items())
        context = tuple((r.name, self.requests.get(r.cache), self.phase_names.get(r.cache))
                        for r in self.registrations if r.cache in self.requests)
        return (self.memory_epoch, self.estimate_epoch, self.inventory_epoch,
                self.mode, context, frozenset(self.current | self.proposals), lifetimes)

    def candidate_profile(self,cache,key):
        context = (self._pool_context(cache,key),self._capture_stream_id(cache,key),
                   self._reusable_pool_bytes(cache,key)) if cache in self.capture_pool_metadata else None
        token = ('candidate_profile',cache,key,context)
        memo = self._planning_memo
        if memo is None:return self._candidate_profile(cache,key)
        if token not in memo:memo[token]=self._candidate_profile(cache,key)
        return memo[token]

    def _full_envelope(self,extra=None):
        token=('full_envelope',extra,self._prospective_victims)
        memo=self._planning_memo
        if memo is None:return self._forecast_full_step(extra)
        if token not in memo:memo[token]=self._forecast_full_step(extra)
        return memo[token]

    @contextmanager
    def readonly_planning(self):
        """Reuse primitive forecasts within one review; never authorize execution."""
        if self._planning_memo is not None:
            raise RuntimeError('nested planning views are unsupported')
        self._planning_memo={}
        try:yield
        finally:self._planning_memo=None

    def note_invocation(self,cache,*,key=None,context=None):
        invocation = ('region', 0) if context is None else tuple(context)
        if context is None:
            self.request_contexts.pop(cache, None)
        else:
            self.request_contexts[cache] = invocation
        token = (cache, invocation)
        if token not in self.invocations:
            self.invocations.append(token)
        if cache in self.shared_caches and invocation[0] == 'ntp' and key is not None:
            self._training_requests[cache] = key


    def _native_step_forecast(self,extra=None):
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
            # Suffixes overlap. Repeated calls may share one scratch working
            # set only when the adapter explicitly guarantees serial lifetimes.
            # The complete native peak already includes persistent outputs and
            # the one live backward. Never infer this from shared pool IDs.
            serial_baselines={}
            for name,size,required in profile.phases:
                registration=self.by_name.get(name.split('|')[0].split('/')[0])
                if registration is not None and registration.serial_working_set:
                    token=(name,size)
                    serial_baselines[token]=max(serial_baselines.get(token,0),required)
            growth={}
            for index,(name,size,required) in enumerate(profile.phases):
                base=name.split('|')[0]
                target=wanted.get(base,size)
                estimate=self._estimate(self.observations,name,target)
                if estimate is None:return value*scaling(vector(wanted),shape)
                serial=(name,size) in serial_baselines
                baseline=serial_baselines[(name,size)] if serial else required
                token=('serial',base) if serial else ('phase',index)
                growth[token]=max(growth.get(token,0),max(0,estimate-baseline))
            return value+sum(growth.values())
        estimate=forecast(vector(wanted),((vector(p.features),p.peak) for p in eligible),project=project)
        return self.native_envelope if estimate is None else int(estimate)

    def _profile_capture(self, cache, key):
        """Primitive forecast inputs for an occasional policy decision; no I/O."""
        allocation = self._allocation(cache, key)
        name = self._phase_name(cache, allocation)
        size = allocation.capacity
        retained = self._estimate(self.capture_residency, name, size)
        transient = self._profile_estimate(self._capture_transients, name, size)
        if transient is not None:
            transient += int(self._error_bound(self._transient_errors, name, 0))
        remaining = self._estimate(self.observations, name, size)
        prefix = self._profile_estimate(self._phase_prefix, name, size)
        capture = self._estimate(self.capture_observations, name, size)
        full = self._full_envelope((cache, size))
        return dict(region=cache.residency_name, name=name, capacity=size,
                    semantic=allocation.semantic, staging_bytes=allocation.staging_bytes,
                    retained_bytes=retained, transient_bytes=transient,
                    capture_peak_bytes=capture, remaining_bytes=remaining,
                    prefix_bytes=prefix, full_step_bytes=full,
                    uncertain=retained is None or transient is None or prefix is None or remaining is None)

    def _registered_phase_positions(self):
        order = self._phase_order or self._last_phase_order
        # Unobserved regions can use declared dependency order, but that is not
        # evidence of a measured saved-activation prefix (marked uncertain).
        positions = {cache: index for index, cache in enumerate(order)}
        pending = [r for r in self.registrations if r.cache not in positions]
        while pending:
            ready = next((r for r in pending if all(self.by_name[name].cache in positions
                         for name in r.dependencies if name in self.by_name)), None)
            if ready is None:
                ready = pending[0]
            positions[ready.cache] = len(positions)
            pending.remove(ready)
        return positions

    def _preview_exchange(self, victims, additions, *, first=None, completed=False,
                         max_order_nodes=None):
        """Preview a complete optional closure without refresh, sync or mutation.

        ``prepare_inventory`` must run once before shortlisted previews. Unknown
        estimates remain visible; they preserve the existing first-capture
        uncertainty rather than inventing a permanent admission prohibition.
        """
        self.exchange_checks += 1
        additions = tuple(dict.fromkeys(additions))
        victims = frozenset(victims)
        epoch = self.planning_epoch
        limit = self.max_order_nodes if max_order_nodes is None else max_order_nodes
        if type(limit) is not int or limit < 1:
            raise ValueError('positive capture-order bound required')

        def no(reason, **details):
            return ExchangePlan(False, reason, frozenset(), (), 0,
                                0 if self._prepared is None else self._prepared['available'],
                                epoch, details, additions, first, completed)

        if self.measuring:
            return no('native_measurement')
        if self._prepared is None or self.dirty:
            return no('inventory_required')
        entries = self._entries()
        if not victims <= entries.keys():
            return no('residency_changed')
        closure = set()
        for token in victims:
            closure.update(self._closure(token, entries))
        closure = frozenset(closure)
        if any(cache in self.optional_fixed for cache, key in closure):
            return no('fixed_allocation')
        if any(getattr(self._resource_owner(*entries[token]), 'in_use', False) for token in closure):
            return no('active_owner')
        if not completed and closure & (self.current | self.proposals):
            return no('serving_owner')
        if first is not None and first not in additions:
            return no('not_an_addition')
        if any(cache not in self.by_cache or key not in cache.allocations or (cache, key) in entries
               for cache, key in additions):
            return no('undescribed_or_resident_candidate')
        profiles = {token: self.candidate_profile(*token) for token in additions}
        positions = self._phase_positions()
        available = self._prepared['available'] + self._release_credit(closure)
        full = max([self._full_envelope(), *(p['full_step_bytes'] for p in profiles.values())])
        current_prefix = self._prepared['ordinary_live'] if self.active and not completed else 0
        # Future completed boundaries release ordinary activations, never graph
        # pools/static storage. Actual execution revalidates at its opportunity.
        baseline_available = available + current_prefix
        current_position = positions.get(self._phase_order[-1], -1) if self._phase_order else -1
        nodes = 0
        truncated = False
        failed = set()
        failure = None

        def visit(remaining, order, retained, step_offset, cursor, stages):
            nonlocal nodes, truncated, failure
            if not remaining:
                return order, stages
            state = (remaining, retained, step_offset, cursor)
            if state in failed:
                return None
            choices = (first,) if not order and first is not None else sorted(
                remaining, key=lambda token: (positions[token[0]], token[0].residency_name, repr(token[1])))
            for token in choices:
                if token not in remaining:
                    continue
                # Region dependencies govern capture input opportunity order,
                # not an invented key-to-key producer binding relationship.
                if nodes >= limit:
                    truncated = True
                    return None
                nodes += 1
                profile = profiles[token]
                position = positions[token[0]]
                offset = step_offset + int(position < cursor)
                if offset > len(additions):
                    continue
                is_now = not order and first is not None and not completed and self.active and offset == 0
                phase_full = profile.get('phase_envelope_bytes', full)
                prefix = current_prefix if is_now else profile['prefix_bytes']
                # Unknown future prefix uses the full measured native envelope;
                # this is a visible conservative estimate, not synthetic bytes.
                if prefix is None:
                    prefix = phase_full
                region_remaining = profile['remaining_bytes']
                if region_remaining is None:
                    region_remaining = max(0, phase_full-prefix)
                new_retained = profile['retained_bytes'] or 0
                transient = profile['transient_bytes'] or 0
                needed = retained + max(profile['capture_peak_bytes'] or 0,
                    new_retained+transient,
                    new_retained+region_remaining,
                    new_retained+max(0, phase_full-prefix)) + profile['staging_bytes']
                stage_available = available if is_now else baseline_available-prefix
                if needed > stage_available:
                    if failure is None:
                        failure = dict(region=profile['region'], capacity=profile['capacity'],
                                       needed_bytes=int(needed), available_bytes=int(stage_available),
                                       prefix_bytes=int(prefix), uncertain=profile['uncertain'])
                    continue
                stage = dict(region=profile['region'], capacity=profile['capacity'],
                             step_offset=offset, phase=position, required_bytes=int(needed),
                             available_bytes=int(stage_available), prefix_bytes=int(prefix),
                             uncertain=profile['uncertain'])
                answer = visit(remaining-{token}, order+(token,), retained+new_retained,
                               offset, position+1, stages+(stage,))
                if answer is not None:
                    return answer
                if truncated:
                    return None
            failed.add(state)
            return None

        answer = visit(frozenset(additions), (), 0, 0,
                       current_position if first is not None and self.active and not completed else 0, ())
        if answer is None:
            if truncated:
                self.exchange_truncations += 1
            return no('order_search_limit' if truncated else 'capture_headroom',
                      order_nodes=nodes, order_node_limit=limit, failure=failure,
                      proposed_victims=[dict(region=cache.residency_name,
                          capacity=self._allocation(cache, key).capacity, key=repr(key)[:160])
                          for cache, key in closure])
        witness, stages = answer
        needed = stages[0]['required_bytes'] if stages else full
        if not additions and baseline_available < full:
            return no('remaining_step_headroom', required_bytes=full,
                      projected_available_bytes=baseline_available)
        return ExchangePlan(True, 'feasible', closure, witness, int(needed), int(available),
                            epoch, dict(stages=stages, order_nodes=nodes,
                                        order_node_limit=limit, order_search_truncated=False,
                                        release_credit_bytes=self._release_credit(closure),
                                        uncertain=any(p['uncertain'] for p in profiles.values())),
                            additions, first, completed)

    def _begin_capture_measurement(self,cache,*,key=None):
        """Record real capture resources, including explicit offline preparation.

        Outside an optimizer step, callers must supply a described key. This
        records capture-only evidence without fabricating a native training step.
        """
        explicit = key is not None
        if not self.active and not explicit:
            return
        if explicit and (cache not in self.by_cache or key not in cache.allocations):
            raise ValueError('offline capture needs a registered, described allocation')
        if key is None:
            key = self.requests[cache]
        if self.pending is not None:
            raise RuntimeError('overlapping capture measurements are unsupported')
        allocation = self._allocation(cache,key)
        size = allocation.capacity
        name = self._name(cache) if self.active else self._phase_name(cache,allocation)
        self.phase_names[cache] = name
        raw = self._estimate_base(self.capture_residency,name,size)
        transient = self._profile_estimate(self._capture_transients,name,size)
        self._refresh();self.memory.reset_segment()
        pools={}
        for segment in self.snapshot:
            pool=tuple(segment['segment_pool_id'])
            if pool!=(0,0):pools[pool]=pools.get(pool,0)+segment['total_size']
        self.pending=(cache,key,size,self.memory.allocated(),pools,set(self.static_storage))
        self._capture_feedback=(name,size,raw,transient,self.pending)

    def _finish_capture_measurement(self,cache):
        if self.pending is None:return
        feedback=self._capture_feedback
        before_allocated=self.pending[3]
        observed_peak=max(0,self.memory.peak()-before_allocated)
        after_allocated=self.memory.allocated()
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
            prediction=self._estimate(self.capture_residency,name,size)
            if prediction is not None:self._error('retained',name,retained-prediction)
            self._remember(self.capture_residency,name,size,retained)
        self._capture_feedback=None
        if feedback is None:return
        name,size,prediction,transient_prediction,pending=feedback
        peak=observed_peak
        if self.pending is not None or cache.entries.get(pending[1]) is None:
            return
        # The base method measures physical ownership before unrelated retirement.
        retained = next((value for shape, value in self.capture_residency.get(name, ())
                         if shape == size), None)
        if retained is not None and prediction is not None and prediction > 0:
            self._retained_errors[name].append((self._context_clock(name), max(1., retained/prediction)))
        # Allocate/reserve units are deliberately kept separate: retained pool
        # reservation is never subtracted from an allocated-byte peak.
        transient = max(0, peak-max(0, after_allocated-before_allocated))
        self._remember(self._capture_transients, name, size, transient)
        if transient_prediction is not None:
            self._transient_errors[name].append((self._context_clock(name), max(0, transient-transient_prediction)))
        self.feedback_observations += 1
        self.estimate_epoch += 1
        # The adapter still needs its fresh entry immediately after this hook.
        token = (cache, pending[1])
        already_proposed = token in self.proposals
        self.proposals.add(token)
        try:
            remaining = self._estimate(self.observations, name, size)
            if remaining is None:
                remaining = max(0, self._full_envelope()-self._ordinary_live_bytes())
            self.ensure(remaining, context=dict(path='post_capture_suffix', region=name, capacity=size))
        finally:
            if not already_proposed:
                self.proposals.discard(token)

    def register_shared(self, cache, *, capture_pool_metadata=None, capture_producer_ids=None):
        self.shared_caches.add(cache)
        if capture_pool_metadata is not None:
            self.capture_pool_metadata[cache] = capture_pool_metadata
        if capture_producer_ids is not None:
            self.capture_producer_ids[cache] = capture_producer_ids
        self.by_cache[cache].serial_working_set = True

    def _pool_context(self, cache, key):
        callback = self.capture_pool_metadata.get(cache)
        if callback is None or self._prepared is None:
            return (), 0
        value = callback(key)
        if isinstance(value, dict):
            value = value.get('pool')
        if value is None:
            return (), 0
        pool = tuple(value)
        owners = self._prepared['pool_owners'].get(pool, ())
        survivors = set(owners) - self._prospective_victims
        if not survivors:
            return (), 0
        return pool, self._prepared['pool_bytes'].get(pool, 0)

    def _reusable_pool_bytes(self, cache, key):
        pool, reserve = self._pool_context(cache, key)
        if not pool:
            return 0
        stream_id = self._capture_stream_id(cache, key)
        if stream_id is None:
            return 0
        owners = self._prepared['pool_owners'].get(pool, ())
        entries = self._entries()
        for token in set(owners) - self._prospective_victims:
            if token not in entries:
                return 0
            owner = self._resource_owner(*entries[token])
            actual_stream = getattr(owner, 'capture_stream', None)
            if (owner is None or owner.in_use or actual_stream is None
                    or int(actual_stream.cuda_stream) != stream_id):
                return 0
        # Free allocator blocks only, never live outputs/static storage or the
        # entire reservation. Same-stream serial capture can reuse these blocks;
        # backend thresholds and fragmentation remain empirical uncertainty.
        return sum(block['size'] for segment in self.snapshot
                   if tuple(segment['segment_pool_id']) == pool and int(segment.get('stream', -1)) == stream_id
                   for block in segment.get('blocks', ()) if block.get('state') == 'inactive')

    def _capture_stream_id(self, cache, key):
        metadata = self.capture_pool_metadata[cache](key)
        stream = metadata.get('stream') if isinstance(metadata, dict) else None
        return None if stream is None else int(getattr(stream, 'cuda_stream', stream))

    def _standalone_estimate(self, table, name, size):
        rows = table.get(name, ())
        if not rows:
            return None
        value = fixed_work_forecast(size, rows, features=lambda shape: self._features(name, shape))
        return None if value is None else int(math.ceil(value))

    @contextmanager
    def training_context(self, cache, invocation=0):
        previous = self.request_contexts.get(cache)
        self.request_contexts[cache] = ('ntp', invocation)
        try:
            with torch.enable_grad():
                yield
        finally:
            if previous is None:
                self.request_contexts.pop(cache, None)
            else:
                self.request_contexts[cache] = previous

    def observe_training_prefix(self, cache, key):
        """One real preparation observation; no synthetic demand/backward probe."""
        with self.training_context(cache):
            name = self._phase_name(cache, self._allocation(cache, key))
        size = self._allocation(cache, key).capacity
        if any(shape == size for shape, _ in self._phase_prefix.get(name, ())):
            return
        self.prepare_inventory()
        self._remember(self._phase_prefix, name, size, self._prepared['ordinary_live'])
        self.estimate_epoch += 1

    def _mixed_pipeline_envelope(self, cache):
        """Use complete measured suffixes only behind the same surviving producers."""
        key = self._training_requests.get(cache)
        callback = self.capture_producer_ids.get(cache)
        if key is None or callback is None or key not in cache.allocations:
            return None
        identities = set(callback(key))
        if not identities:
            return None
        entries = self._entries()
        proof = []
        for identity in identities:
            matches = [(token, reg, entry) for token, (reg, entry) in entries.items()
                       if getattr(self._resource_owner(reg, entry), 'identity', None) == identity]
            if len(matches) != 1:
                return None
            token, reg, entry = matches[0]
            if token in self._prospective_victims:
                return None
            service = self.execution.get(reg.name)
            if service != ('replay', self._allocation(*token).capacity):
                return None
            proof.append((reg.name, identity, self._allocation(*token).capacity))
        with self.training_context(cache):
            name = self._phase_name(cache, self._allocation(cache, key))
        size = self._allocation(cache, key).capacity
        observations = [self._estimate(self.observations, phase, size)
                        for phase in (name, name+'|replay')
                        if any(shape == size for shape, _ in self.observations.get(phase, ()))]
        prefixes = [amount for phase in (name, name+'|replay')
                    for shape, amount in self._phase_prefix.get(phase, ()) if shape == size]
        if not observations or not prefixes:
            return None
        # Suffix measurements already extend through upstream backward/optimizer.
        # Private producer work remains counted in retained physical residency.
        prefix, remaining = max(prefixes), max(observations)
        return dict(prefix_bytes=prefix, remaining_bytes=remaining,
                    phase_envelope_bytes=prefix+remaining, training_capacity=size,
                    producer_evidence=tuple(sorted(proof)))

    def _forecast_full_step(self, extra=None):
        if extra is None or extra[0] in self.shared_caches:
            proofs = [self._mixed_pipeline_envelope(cache) for cache in self.shared_caches]
            if proofs and all(proof is not None for proof in proofs):
                return max(proof['phase_envelope_bytes'] for proof in proofs)
        return self._native_step_forecast(extra)

    def _candidate_profile(self, cache, key):
        if cache not in self.shared_caches:
            return self._profile_capture(cache, key)
        with self.training_context(cache):
            profile = self._profile_capture(cache, key)
        if cache not in self.capture_pool_metadata:
            return profile
        name, size = profile['name'], profile['capacity']
        envelope = self._mixed_pipeline_envelope(cache)
        if envelope is not None:
            profile.update(envelope)
        pool, reserve = self._pool_context(cache, key)
        stream_id = self._capture_stream_id(cache, key)
        rows = [(shape, retained, capture, transient) for shape, origin_pool, origin_stream,
                baseline, retained, capture, transient in self._pool_marginals.get(name, ())
                if pool and origin_pool == pool and origin_stream == stream_id and reserve >= baseline]
        if rows:
            # Current shared reservation must cover the measured baseline.
            # Keep existing forecast rules; do not infer free sharing from ID.
            for field, column in (('retained_bytes', 1), ('capture_peak_bytes', 2), ('transient_bytes', 3)):
                value = fixed_work_forecast(size, [(row[0], row[column]) for row in rows],
                                           features=lambda shape: self._features(name, shape))
                profile[field] = None if value is None else int(math.ceil(value))
            profile['capture_storage_context'] = 'marginal'
        else:
            retained = self._standalone_estimate(self._standalone_residency, name, size)
            peak = self._standalone_estimate(self._standalone_capture, name, size)
            # No measured standalone evidence is unknown, never the old near-zero
            # marginal observation masquerading as fresh-pool footprint.
            reusable = self._reusable_pool_bytes(cache, key)
            profile['retained_bytes'] = None if retained is None else max(0, retained-reusable)
            warmup = self._standalone_estimate(self._capture_warmup, name, size)
            profile['capture_peak_bytes'] = peak if warmup is None or peak is None or profile['retained_bytes'] is None else max(warmup, max(0, peak-reusable), profile['retained_bytes'])
            profile['reusable_pool_bytes'] = reusable
            profile['capture_storage_context'] = 'reusable' if reusable else 'standalone'
        # Graph-private workspace is already in retained pool reservation. The
        # capture peak is the maximum of ordinary warmup and retained capture
        # residency, not their sum. Preserve this distinction in core previews.
        if profile['retained_bytes'] is not None and profile['capture_peak_bytes'] is not None:
            profile['capture_peak_bytes'] = max(profile['capture_peak_bytes'], profile['retained_bytes'])
            profile['transient_bytes'] = max(0, profile['capture_peak_bytes']-profile['retained_bytes'])
        context_name = name + '|capture_storage=' + profile['capture_storage_context']
        for field, kind in (('retained_bytes', 'retained'), ('capture_peak_bytes', 'capture')):
            evidence = self.error_evidence.get((kind, context_name))
            if evidence:
                clock = self._context_clock(name)
                while evidence and clock - evidence[0][0] >= self.error_history:
                    evidence.popleft()
                if profile[field] is not None:
                    profile[field] += max((value for _, value in evidence), default=0)
        if profile['retained_bytes'] is not None and profile['capture_peak_bytes'] is not None:
            profile['capture_peak_bytes'] = max(profile['capture_peak_bytes'], profile['retained_bytes'])
            profile['transient_bytes'] = max(0, profile['capture_peak_bytes']-profile['retained_bytes'])
        profile['uncertain'] |= any(profile[field] is None for field in
                                    ('retained_bytes', 'capture_peak_bytes', 'transient_bytes'))
        return profile

    def _phase_positions(self):
        fallback = self._registered_phase_positions()
        invocations = self.invocations or self.last_invocations
        positions = {}
        for index, (cache, context) in enumerate(invocations):
            if cache not in self.shared_caches:
                positions[cache] = index
        for cache in self.shared_caches:
            training = [i for i, (c, context) in enumerate(invocations)
                        if c is cache and context[0] in ('ntp', 'capture')]
            # Unseen future training is after copied reward invocations; the
            # first reward touch is never substituted for training preparation.
            positions[cache] = max(training) if training else len(invocations)
        # Unseen downstream regions follow the same full timeline, rather than
        # mixing unique-cache ordinals with repeated-invocation positions.
        next_index = max(positions.values(), default=-1) + 1
        for cache in sorted(fallback, key=fallback.get):
            if cache not in positions:
                positions[cache] = next_index
                next_index += 1
        return positions

    def preview_exchange(self, victims, additions, **kwargs):
        entries = self._entries()
        closure = set(victims)
        for token in tuple(closure):
            if token in entries:
                closure.update(self._closure(token, entries))
        previous = self._prospective_victims
        self._prospective_victims = frozenset(closure)
        try:
            plan = self._preview_exchange(victims, additions, **kwargs)
            if not plan:
                profiles = [self.candidate_profile(cache, key) for cache, key in additions
                            if cache in self.shared_caches]
                plan = replace(plan, details={**plan.details, 'capture_profiles': profiles})
            return plan
        finally:
            self._prospective_victims = previous

    def capture_started(self, cache, *, key=None):
        actual = self.requests.get(cache) if key is None else key
        baseline = None
        if cache in self.capture_pool_metadata and actual is not None:
            self.prepare_inventory()
            pool, reserve = self._pool_context(cache, actual)
            baseline = pool, self._capture_stream_id(cache, actual), reserve
            prediction = self.candidate_profile(cache, actual)
        self._begin_capture_measurement(cache, key=key)
        if baseline is not None and self.pending is not None:
            self._shared_capture_baseline = (cache, actual, baseline, self._name(cache), self.pending, prediction)

    def capture_finished(self, cache):
        recording = self._shared_capture_baseline
        before_pending = self.pending
        observed_peak = None if before_pending is None else max(0, self.memory.peak()-before_pending[3])
        self._finish_capture_measurement(cache)
        if recording is None or recording[0] is not cache:
            return
        self._shared_capture_baseline = None
        _, key, (prior_pool, prior_stream, baseline), name, pending, prediction = recording
        entry = cache.entries.get(key)
        if entry is None:
            return
        resource = self.by_cache[cache].resources(entry)
        pools = set(resource.pools)
        standalone = sum(self._prepared['pool_bytes'].get(tuple(pool), 0) for pool in pools)
        storages = set()
        for tensor in resource.tensors:
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                storages.add((tensor.device, storage.data_ptr()))
        standalone += sum(self.static_storage.get(token, 0) for token in storages)
        size = self._allocation(cache, key).capacity
        self._remember(self._standalone_residency, name, size, standalone)
        raw_peak = observed_peak
        owner = resource.owner
        warmup_peak = getattr(owner, 'capture_memory', {}).get('warmup_peak_allocated')
        warmup_need = raw_peak if warmup_peak is None else max(0, warmup_peak-pending[3])
        self._remember(self._standalone_capture, name, size, max(standalone, warmup_need))
        self._remember(self._capture_warmup, name, size, warmup_need)
        retained = sum(max(0, self._prepared['pool_bytes'].get(tuple(pool), 0)-pending[4].get(tuple(pool), 0))
                       for pool in pools)
        retained += sum(self.static_storage.get(token, 0) for token in storages if token not in pending[5])
        storage_kind = prediction['capture_storage_context']
        context_name = name + '|capture_storage=' + storage_kind
        if prediction['retained_bytes'] is not None:
            observed = retained if storage_kind in ('marginal', 'reusable') else standalone
            self._error('retained', context_name, observed - prediction['retained_bytes'])
        if prediction['capture_peak_bytes'] is not None:
            observed = max(retained, warmup_need) if storage_kind in ('marginal', 'reusable') else max(standalone, warmup_need)
            self._error('capture', context_name, observed - prediction['capture_peak_bytes'])
        actual_stream = getattr(owner, 'capture_stream', None)
        actual_stream = None if actual_stream is None else int(actual_stream.cuda_stream)
        if prior_pool in pools and prior_stream == actual_stream:
            capture_need = max(retained, warmup_need)
            transient = max(0, capture_need-retained)
            rows = self._pool_marginals.setdefault(name, [])
            rows.append((size, prior_pool, prior_stream, baseline, retained, capture_need, transient))
            if len(rows) > 256:
                del rows[:-256]
        self.estimate_epoch += 1

    def reward_copied(self, cache, serving, *, context):
        if context[0] != 'reward':
            raise ValueError('only copied no-grad reward service releases a request pin')
        if serving is not None and serving in cache.entries:
            owner = self._resource_owner(self.by_cache[cache], cache.entries[serving])
            if owner is not None:
                owner.assert_reusable()
            self.current.discard((cache, serving))
