"""Pure-Python replay admission and eviction policy.

Keys are opaque hashable values supplied by adapters. The policy owns neither
models nor tensors, CUDA graphs, capture, synchronization, or memory allocation.
Adapters must include execution semantics in keys and supply compatible capacities.
"""
from collections import deque


def smallest_compatible(keys, requested_signature, minimum, signature, capacity, cost):
    """Choose a retained entry with matching semantics and sufficient capacity."""
    candidates = [key for key in keys
                  if signature(key) == requested_signature
                  and all(have >= need for have, need in zip(capacity(key), minimum))]
    return min(candidates, key=cost) if candidates else None


class BucketDemand:
    """Repeated requested-shape demand plus cooldown and demand-aware LRU.

    Call observe once per request before resolving any compatible fallback.
    Call captured when beginning a capture attempt, accessed on actual replay,
    and forget after safe eviction. GPU resource lifetime remains the caller's job.
    """
    def __init__(self, *, admission_hits=4, history_size=32, cooldown=64):
        if not 1 <= admission_hits <= history_size or cooldown < 0:
            raise ValueError("require 1 <= admission_hits <= history_size and cooldown >= 0")
        self.admission_hits = admission_hits
        self.history_size = history_size
        self.cooldown = cooldown
        self.recent = deque(maxlen=history_size)
        self.required = {}
        self.required_calls = deque()
        self.access = {}
        self.clock = 0
        self.last_capture = -cooldown

    def observe(self, key, hits=None):
        hits = self.admission_hits if hits is None else hits
        if not 1 <= hits <= self.history_size:
            raise ValueError("admission hits must fit the history window")
        self.clock += 1
        if len(self.required_calls)==64:
            old,clock=self.required_calls.popleft()
            if self.required.get(old)==clock:self.required.pop(old,None)
        self.required_calls.append((key,self.clock));self.required[key]=self.clock
        self.recent.append(key)
        return self.recent.count(key) >= hits and self.clock - self.last_capture >= self.cooldown

    def was_required(self,key):
        return key in self.required

    def accessed(self, key):
        self.access[key] = self.clock

    def eviction_order(self, keys):
        """Least recently served first; exact demand breaks unused/access ties.

        A larger graph can serve every request without its own key appearing in
        requested demand. Such compatible service is still real cache use.
        """
        return sorted(keys, key=lambda key: (self.access.get(key, -1), key in self.recent))

    def victim(self, keys):
        ordered = self.eviction_order(keys)
        if not ordered:
            raise ValueError("cannot choose a victim from an empty cache")
        return ordered[0]

    def captured(self):
        self.last_capture = self.clock

    def forget(self, key):
        """Drop access metadata; preserve demand so evicted shapes can return."""
        self.access.pop(key, None)

    def reset(self):
        self.recent.clear();self.required.clear();self.required_calls.clear()
        self.access.clear()
        self.clock = 0
        self.last_capture = -self.cooldown
