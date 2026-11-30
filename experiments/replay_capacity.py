"""Shared capacity planning; ownership/eviction stays with each replay cache."""


def smallest_compatible(keys, requested_signature, minimum, signature, capacity, cost):
    """Choose a retained entry with matching semantics and sufficient capacity."""
    candidates = [key for key in keys
                  if signature(key) == requested_signature
                  and all(have >= need for have, need in zip(capacity(key), minimum))]
    return min(candidates, key=cost) if candidates else None


class SavingsScheduler:
    """Bounded request history and marginal coverage value, in milliseconds.

    Timing events are harvested only after completion; no host/device wait is
    added. Training caches may use admission without permitting eviction.
    """
    def __init__(self, signature, capacity, work, horizon=256):
        from collections import deque
        self.signature, self.capacity, self.work = signature, capacity, work
        self.requests = deque(maxlen=256)
        self.pending = deque()
        self.times = {}
        self.replay_eager_ratio = .65
        self.ratio_updates = 0
        self.capture_ms = 100.  # Cold prior, replaced by measured capture wall time.
        self.horizon = horizon
        self.clock = 0
        self.last_change = -64
        self.replacements = 0
        self.last_decision = None

    def observe(self, request):
        self.clock += 1
        self.requests.append(request)
        while self.pending and self.pending[0][2].query():
            key, begin, end = self.pending.popleft()
            value = begin.elapsed_time(end)
            self.record_timing(key[0],key[1],value)

    def record_timing(self, key, replay, milliseconds):
        self.times[(key,replay)]=.8*self.times.get((key,replay),milliseconds)+.2*milliseconds
        eager=self.times.get((key,False));graph=self.times.get((key,True))
        if eager is not None and graph is not None and eager>0:
            ratio=graph/eager
            self.replay_eager_ratio=.8*self.replay_eager_ratio+.2*ratio
            self.ratio_updates+=1

    def start(self):
        # Measure one call in eight, bounding event and Python overhead.
        if self.clock % 8:return None
        import torch
        begin = torch.cuda.Event(enable_timing=True)
        begin.record()
        return begin

    def finish(self, begin, key, replay):
        if begin is None:return
        import torch
        end = torch.cuda.Event(enable_timing=True);end.record()
        self.pending.append(((key,replay),begin,end))

    def covers(self, graph, request):
        return (self.signature(graph)==self.signature(request)
                and all(a>=b for a,b in zip(self.capacity(graph),self.capacity(request))))

    def estimate(self, key, replay):
        exact=self.times.get((key,replay))
        if exact is not None:return exact
        choices=[(k,t) for (k,r),t in self.times.items()
                 if r==replay and self.signature(k)==self.signature(key)]
        if choices:
            k,t=min(choices,key=lambda pair:abs(self.work(pair[0])-self.work(key)))
            return t*self.work(key)/max(1,self.work(k))
        # Cold prior is replaced gradually by a single measured ratio from
        # same-key eager/replay timing pairs. Exact and same-mode evidence wins.
        return self.estimate(key,False)*self.replay_eager_ratio if replay else 10.

    def value(self, graphs):
        from collections import Counter
        slow=Counter(self.requests);fast=Counter(list(self.requests)[-32:])
        value=0.
        for request in slow:
            probability=.5*slow[request]/len(self.requests)+.5*fast[request]/min(32,len(self.requests))
            eager=self.estimate(request,False)
            best=min([eager]+[self.estimate(g,True) for g in graphs if self.covers(g,request)])
            value+=probability*(eager-best)*self.horizon
        return value

    def plan(self, candidate, graphs, sizes, required=0, full=False):
        """Return victims, or None when capture does not repay its cost.

        Greedy removal compares marginal coverage loss per byte, then measures
        the complete replacement against the original cache. No mutation here.
        """
        if self.clock-self.last_change<64:return None
        before=list(graphs);remaining=list(before);victims=[];freed=0
        while freed<required or (full and not victims):
            if not remaining:return None
            base=self.value(remaining+[candidate])
            victim=min(remaining,key=lambda k:(base-self.value([g for g in remaining if g!=k]+[candidate]))/max(1,sizes[k]))
            remaining.remove(victim);victims.append(victim);freed+=sizes[victim]
        gain=self.value(remaining+[candidate])-self.value(before)
        cost=1.25*self.capture_ms  # Hysteresis pays capture plus a margin.
        self.last_decision=dict(gain_ms=gain,capture_cost_ms=cost,victims=len(victims))
        return victims if gain>cost else None

    def captured(self, milliseconds, replaced=False):
        self.capture_ms=.5*self.capture_ms+.5*milliseconds
        self.last_change=self.clock
        self.replacements+=int(replaced)


class TrainingRetirement:
    """Retire only through the owner's explicit completed-step boundary.

    The caller must finish backward and release results. There is no automatic
    eviction during forward. Recapture remains possible after retirement.
    """
    def __init__(self):
        self.pending = []
        self.evictions = 0

    def propose(self, key, graphs, scheduler):
        if not self.pending and scheduler.clock%32==0:
            victims=scheduler.plan(key,graphs,{k:1 for k in graphs},full=True)
            if victims:self.pending=victims

    def step_boundary(self, graphs):
        if not self.pending:return
        import gc
        import torch
        torch.cuda.synchronize()
        for key in self.pending:
            if key in graphs:
                del graphs[key];self.evictions+=1
        self.pending.clear()
        gc.collect()
        torch.cuda.empty_cache()
