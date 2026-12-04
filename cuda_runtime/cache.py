"""Common cache bookkeeping; adapters own semantics, padding and execution."""
import time
from dataclasses import dataclass
from cuda_runtime.replay_policy import Demand,smallest_compatible
from cuda_runtime.spec import Allocation,Resources


@dataclass
class Replacement:
    """Deferred count replacement, serviced only at a completed-step boundary."""
    pending: object = None
    blocked: int = 0

    def propose(self, request):
        self.pending = request

    def needed(self, cache):
        if (self.pending is None or cache.limit is None or cache.limit < 1 or self.pending in cache.entries
                or len(cache.entries) < cache.limit or self.pending not in cache.demand.recent):
            self.pending = None
            return False
        return True


class ReplayCache:
    """Physical-memory-managed by default; explicit quotas are for scoped controls."""
    def __init__(self, limit=None, *, admission_hits=4, training=True, entries=None,resources=None):
        self.limit=limit;self.entries={} if entries is None else entries
        self.demand=Demand(admission_hits=admission_hits)
        self.retirement=Replacement() if training else None
        self.requests=self.captures=self.replays=self.hits=self.compatible_hits=self.evictions=0
        self.capture_ms=0.
        self.residency=None
        self.allocations={};self.approved=None
        self.economic=None
        self.byte_budget=None
        self.refusal_backoff=64
        self.resources=resources or (lambda entry:Resources(owner=entry))

    def describe(self,key,capacity,semantic=(),staging_bytes=0):
        self.allocations[key]=Allocation(tuple(capacity),tuple(semantic),int(staging_bytes))

    def observe(self,request,hits=None):
        self.requests+=1
        admitted=self.demand.observe(request,hits)
        return admitted and (self.residency is None or not self.residency.measuring)

    def serving_key(self,request,*,enabled=True,signature=None,minimum=(),capacity=None,cost=None):
        """Metadata-only lookup; no admission, demand or access side effects."""
        if not enabled:return None
        if request in self.entries:return request
        return None if signature is None else smallest_compatible(self.entries,signature(request),minimum,signature,capacity,cost)

    def resolve(self,request,admit,*,enabled=True,signature=None,minimum=(),capacity=None,cost=None):
        """Observe demand first; compatible service never erases requested demand.

        Training replacements wait for finish; forward-only adapters separately
        release victims according to their existing byte/count budgets.
        """
        self.approved=None
        if self.economic is not None:
            return self.economic.resolve(self,request,admit,enabled,signature,minimum,capacity,cost)
        serving=self.serving_key(request,enabled=enabled,signature=signature,minimum=minimum,capacity=capacity,cost=cost)
        manager=self.residency
        if manager is not None:
            manager.before(self,request,enabled=enabled,serving=serving)
            if serving is not None:manager.proposals.add((self,serving))
        try:
            candidate=enabled and admit and request not in self.entries and (self.limit is None or self.limit>0)
            if candidate:
                full=self.retirement is not None and self.limit is not None and len(self.entries)>=self.limit
                # A deferred count replacement cannot capture on this call.
                # Preview feasibility without reclaiming another region's graphs.
                if full:
                    if manager is None or manager.allow_capture(self,request,reserve=False):
                        self.retirement.propose(request)
                elif manager is None or manager.allow_capture(self,request):
                    self.approved=(request,self.demand.clock)
                    return request
            if serving is not None:
                self.compatible_hits+=int(serving!=request)
                return serving
            return request
        finally:
            if manager is not None and serving is not None:manager.proposals.discard((self,serving))

    @property
    def replay_allowed(self):return self.residency is None or not self.residency.active or self.residency.replay_allowed(self)

    def allow_capture(self,key):
        return self.residency is None or self.approved==(key,self.demand.clock)

    def captured(self):
        if self.residency is not None:self.residency.capture_started(self)
        self.demand.captured();self.captures+=1
        return time.perf_counter()

    def capture_finished(self,started):
        elapsed=(time.perf_counter()-started)*1000
        self.capture_ms+=elapsed
        if self.residency is not None:self.residency.capture_finished(self)
        return elapsed

    def accessed(self,key,*,hit=True):
        self.replays+=1;self.hits+=int(hit);self.demand.accessed(key)
        if self.residency is not None:self.residency.accessed(self,key)
        if self.economic is not None:self.economic.policy.accessed(self,key)

    def finish(self):
        if self.retirement is None:
            return False
        if self.residency is None:
            if not self.retirement.needed(self):
                return False
            # Standalone regions use the same lifetime/dependency transaction.
            # Without begin_step(), this coordinator does no calibration or
            # forward-path headroom planning.
            from cuda_runtime.residency import ResidencyManager
            manager = ResidencyManager()
            def release(key):
                del self.entries[key]
                self.demand.forget(key)
            manager.register(self, 'standalone', lambda key: (), release,
                             resources=self.resources)
        return self.residency.finish_counts()

    def stats(self):
        return dict(calls=self.requests,hits=self.hits,replays=self.replays,
                    captures=self.captures,capture_ms=self.capture_ms,
                    compatible_hits=self.compatible_hits,evictions=self.evictions,
                    shapes=len(self.entries),
                    eviction_waits=self.retirement.blocked if self.retirement else 0)

    def reset(self):
        """Clear residency/demand after the adapter's safe completion strategy.

        Lifetime counters remain cumulative, as in the original adapters.
        Live autograd owners remain pinned by their contexts after removal.
        Forward-only adapters must synchronize/copy outputs before calling.
        """
        self.entries.clear();self.demand.reset()
        self.allocations.clear();self.approved=None
        if self.residency is not None:self.residency.dirty=True
        if self.retirement is not None:self.retirement.pending=None
