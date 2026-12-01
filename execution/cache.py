"""Common cache bookkeeping; adapters own semantics, padding and CUDA execution."""
import time
from execution.replay_policy import BucketDemand,smallest_compatible
from execution.lifetime import BoundaryEviction


class ReplayCache:
    def __init__(self, limit, *, admission_hits=4, training=True, entries=None):
        self.limit=limit;self.entries={} if entries is None else entries
        self.demand=BucketDemand(admission_hits=admission_hits)
        self.retirement=BoundaryEviction() if training else None
        self.requests=self.captures=self.replays=self.compatible_hits=0
        self.capture_ms=0.

    def observe(self,request,hits=None):
        self.requests+=1
        return self.demand.observe(request,hits)

    def resolve(self,request,admit,*,enabled=True,signature=None,minimum=(),capacity=None,cost=None,
                prefer_admitted=False):
        """Observe demand first; compatible service never erases requested demand.

        Training replacements wait for finish; forward-only adapters separately
        release victims according to their existing byte/count budgets.
        """
        if enabled and admit and request not in self.entries and self.limit>0 and len(self.entries)>=self.limit and self.retirement is not None:
            self.retirement.propose(request)
        if not enabled or request in self.entries or signature is None:return request
        key=smallest_compatible(self.entries,signature(request),minimum,signature,capacity,cost)
        if key is not None and not (admit and (prefer_admitted or len(self.entries)<self.limit)):
            self.compatible_hits+=1
            return key
        return request

    def captured(self):
        self.demand.captured();self.captures+=1
        return time.perf_counter()

    def capture_finished(self,started):
        elapsed=(time.perf_counter()-started)*1000
        self.capture_ms+=elapsed
        return elapsed

    def accessed(self,key):
        self.replays+=1;self.demand.accessed(key)

    def finish(self,owner=lambda entry:entry[0]):
        if self.retirement is not None:
            return self.retirement.finish(self.entries,self.demand,self.limit,owner)
        return False

    def reset(self):
        """Clear residency/demand after the adapter's safe completion strategy.

        Lifetime counters remain cumulative, as in the original adapters.
        Live autograd owners remain pinned by their contexts after removal.
        Forward-only adapters must synchronize/copy outputs before calling.
        """
        self.entries.clear();self.demand.reset()
        if self.retirement is not None:self.retirement.pending=None
