"""Pure-Python replay admission and eviction policy.

Keys are opaque hashable values supplied by adapters. The policy owns neither
models nor tensors, CUDA graphs, capture, synchronization, or memory allocation.
Adapters must include execution semantics in keys and supply compatible capacities.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from math import floor, isfinite


def smallest_compatible(keys, requested_signature, minimum, signature, capacity, cost):
    """Choose a retained entry with matching semantics and sufficient capacity."""
    candidates = [key for key in keys
                  if signature(key) == requested_signature
                  and all(have >= need for have, need in zip(capacity(key), minimum))]
    return min(candidates, key=cost) if candidates else None


class Demand:
    """Requested-shape admission and LRU for non-economic fixed regions.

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
        self.access = {}
        self.clock = 0
        self.last_capture = -cooldown

    def observe(self, key, hits=None):
        hits = self.admission_hits if hits is None else hits
        if not 1 <= hits <= self.history_size:
            raise ValueError("admission hits must fit the history window")
        self.clock += 1
        self.recent.append(key)
        return self.recent.count(key) >= hits and self.clock - self.last_capture >= self.cooldown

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
        self.recent.clear()
        self.access.clear()
        self.clock = 0
        self.last_capture = -self.cooldown


@dataclass(frozen=True)
class RoleRequest:
    """Request-only metadata; resident providers remain physical (region,key)."""
    provider: tuple
    role: object


@dataclass(frozen=True)
class _Description:
    capacity: tuple
    semantic: object
    native: float | None
    replay: float | None
    capture: float | None


@dataclass(frozen=True)
class Exchange:
    incumbent: frozenset
    target: frozenset
    order: tuple
    saving_rate: float
    transition_cost: float
    horizon: float
    net_savings: float

    @property
    def additions(self):
        return self.target-self.incumbent

    @property
    def retirements(self):
        return self.incumbent-self.target


class EconomicPolicy:
    """Bounded whole-exchange allocation under shared physical safety.

    ``region`` and ``key`` are opaque hashable metadata. Compatibility defaults
    to equal region/semantic context and componentwise covering capacities; an
    optional ``compatible(request_token, provider_token)`` overrides that rule.
    Dependencies and physical resources never come from key interpretation.
    Capture opportunities are a separate contract: the default requires exact
    request/candidate tokens. An adapter that can safely capture covering shapes
    may supply ``capture_opportunity(request_token, candidate_token)`` explicitly.

    Costs have one caller-declared unit and remain frozen until an explicit
    description/context change. None means unknown, particularly for capture;
    unknown transition costs never become free optional capture. No timings are
    collected here. A callable retirement proxy receives each retired token.
    """

    def __init__(self, history=256, interval=32, margin=1.25, *,
                 max_keys=256, max_candidates=4, max_states=64, shortlist=3,
                 drift=.05, retire_cost=0., compatible=None,
                 capture_opportunity=None, role_costs=None, capture_probability=None):
        if min(history, interval, max_keys, max_candidates, max_states, shortlist) < 1:
            raise ValueError('positive history, interval and bounds required')
        if not 0 <= drift < 1 or margin < 0:
            raise ValueError('invalid drift or margin')
        self.history, self.interval, self.margin = history, interval, margin
        self.max_keys, self.max_candidates = max_keys, min(4, max_candidates)
        self.max_states, self.shortlist = min(64, max_states), min(3, shortlist)
        self.drift = drift
        self.retire_cost, self.compatible = retire_cost, compatible
        self.capture_opportunity = capture_opportunity or (lambda request, candidate: request == candidate)
        self.request_costs = role_costs
        self.role_descriptions = {}
        self.capture_chance = capture_probability
        self.rho = 1-1/history
        self.step, self.normalizer = -1, 0.
        self.descriptions, self.history_rows = {}, {}
        self.ordinals, self.next_ordinal = {}, 0
        self.resident, self.access = frozenset(), {}
        self.recent, self.counts, self.calls, self.hits = {}, {}, {}, {}
        self.metadata_generation = self.access_clock = 0
        self.last_check = -interval
        self.last_context, self.last_economic_context, self.last_weights = None, None, {}
        self.investments = OrderedDict()
        self.stats = Counter()

    def begin_step(self, step=None):
        step = self.step+1 if step is None else step
        if step < self.step:
            raise ValueError('optimizer clock must not move backwards')
        if step != self.step:
            gap = 1 if self.step < 0 else step-self.step
            decay = self.rho**gap
            self.normalizer = self.normalizer*decay+(1-decay)/(1-self.rho)
            self.step = step

    @staticmethod
    def _cost(value):
        if value is None:
            return None
        value = float(value)
        if not isfinite(value) or value < 0:
            raise ValueError('frozen costs must be finite and nonnegative or None')
        return value

    def describe(self, region, key, capacity, semantic=(), *,
                 native_cost=None, replay_cost=None, capture_cost=None):
        token = (region, key)
        hash(token)
        hash(semantic)
        capacity = tuple(capacity)
        if not capacity or any(type(v) is not int or v < 0 for v in capacity):
            raise ValueError('capacity must contain nonnegative integer dimensions')
        row = _Description(capacity, semantic, self._cost(native_cost),
                           self._cost(replay_cost), self._cost(capture_cost))
        if token not in self.ordinals:
            self.ordinals[token] = self.next_ordinal
            self.next_ordinal += 1
        if self.descriptions.get(token) != row:
            self.descriptions[token] = row
            self.metadata_generation += 1
        if self.request_costs is not None:
            roles = self.request_costs(region,capacity)
            if roles is not None:
                rows = {role: tuple(self._cost(value) for value in values)
                        for role,values in roles.items()}
                if any(len(values)!=2 for values in rows.values()):
                    raise ValueError('role costs require native/replay pairs')
                if self.role_descriptions.get(token)!=rows:
                    self.role_descriptions[token]=rows
                    self.metadata_generation+=1
        return token

    def observe(self, region, key, capacity, semantic=None, *, native_cost=None,
                replay_cost=None, capture_cost=None, admission_hits=4, role=None):
        if not 1 <= admission_hits <= 32:
            raise ValueError('admission hits must fit 32 requested calls')
        if self.step < 0:
            self.begin_step(0)
        token = (region, key)
        previous = self.descriptions.get(token)
        if semantic is None:
            semantic = previous.semantic if previous is not None else ()
        if previous is not None:
            native_cost = previous.native if native_cost is None else native_cost
            replay_cost = previous.replay if replay_cost is None else replay_cost
            capture_cost = previous.capture if capture_cost is None else capture_cost
        self.describe(region, key, capacity, semantic, native_cost=native_cost,
                      replay_cost=replay_cost, capture_cost=capture_cost)
        request = token if role is None else RoleRequest(token,role)
        if role is not None and role not in self.role_descriptions.get(token,{}):
            raise ValueError('request role has no frozen cost description')
        value, stamp = self.history_rows.get(request, (0., self.step))
        self.history_rows[request] = (value*self.rho**(self.step-stamp)+1., self.step)
        recent = self.recent.setdefault(region, deque())
        counts = self.counts.setdefault(region, Counter())
        if len(recent) == 32:
            old = recent.popleft()
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
        recent.append(token)
        counts[token] += 1
        self.calls[region] = self.calls.get(region, 0)+1
        self.hits[region] = admission_hits
        if len(self.history_rows) > self.max_keys:
            self._prune_history()
        return token

    def _prune_history(self):
        def utility(token):
            count, stamp = self.history_rows[token]
            return count*self.rho**(self.step-stamp)*(self.native_cost(token) or 0.)
        keep = set(sorted(self.history_rows, key=utility, reverse=True)[:self.max_keys])
        self.history_rows = {token: row for token, row in self.history_rows.items() if token in keep}
        self.stats['history_prunes'] += 1

    def sync_resident(self, tokens):
        self.resident = frozenset(tokens)
        keep = self.resident | {self.request_provider(request) for request in self.history_rows} | set().union(*(set(v) for v in self.recent.values()))
        self.descriptions = {token: row for token, row in self.descriptions.items() if token in keep}
        self.ordinals = {token: value for token, value in self.ordinals.items() if token in keep}
        self.role_descriptions = {token: row for token,row in self.role_descriptions.items() if token in keep}
        self.access = {token: value for token, value in self.access.items() if token in self.resident}

    def accessed(self, region, key):
        self.access_clock += 1
        self.access[(region, key)] = self.access_clock

    def _compatible(self, request, provider):
        if request[0] != provider[0]:
            return False
        if self.compatible is not None:
            return bool(self.compatible(request, provider))
        a, b = self.descriptions[request], self.descriptions[provider]
        return (a.semantic == b.semantic and len(a.capacity) == len(b.capacity)
                and all(have >= need for have, need in zip(b.capacity, a.capacity)))

    def weighted_requests(self):
        """Optimizer-step-normalized requested demand; keys are request metadata."""
        return {token: value*self.rho**(self.step-stamp)/self.normalizer
                for token, (value, stamp) in self.history_rows.items()}

    def request_provider(self, request):
        """Physical provider identity associated with a requested capacity."""
        return request.provider if isinstance(request,RoleRequest) else request

    def native_cost(self, request):
        origin = self.request_provider(request)
        if isinstance(request,RoleRequest):
            return self.role_descriptions.get(origin,{}).get(request.role,(None,None))[0]
        row = self.descriptions.get(origin)
        return None if row is None else row.native

    def replay_cost(self, request, provider):
        row = self.descriptions.get(provider)
        origin = self.request_provider(request)
        if row is None or not self._compatible(origin,provider):
            return None
        if isinstance(request,RoleRequest):
            return self.role_descriptions.get(provider,{}).get(request.role,(None,None))[1]
        return row.replay

    def request_weight(self, provider, weights):
        return sum(weight for request, weight in weights.items()
                   if self.request_provider(request) == provider)

    def capture_probability(self, provider, weights):
        if self.capture_chance is not None:
            probability=self._cost(self.capture_chance(provider,weights))
            return 0. if probability is None else min(1.,probability)
        return min(1., sum(weight for request, weight in weights.items()
                           if self.capture_opportunity(self.request_provider(request), provider)))

    def cost_for_request(self, request, resident=None):
        """Return (frozen serving cost, physical provider or None for native).

        Request metadata may distinguish execution roles while residency always
        uses one physical (region,key). These lookups have no demand side effects.
        """
        origin = self.request_provider(request)
        if origin not in self.descriptions:
            return None, None
        best, provider = self.native_cost(request), None
        for token in self.resident if resident is None else resident:
            if token not in self.descriptions:
                continue
            replay = self.replay_cost(request, token)
            if replay is None:
                continue
            tie = (token != origin, self.ordinals[token])
            previous_tie = ((provider != origin, self.ordinals[provider])
                            if provider is not None else None)
            if (best is None or replay < best or
                    replay == best and previous_tie is not None and tie < previous_tie):
                best, provider = replay, token
        return best, provider

    def cost_for(self, region, key, resident=None):
        return self.cost_for_request((region,key), resident)

    def preparation_worthwhile(self, provider, remaining):
        """Cheap payback evidence for observing a real training prefix.

        This permits a memory observation, never admission or retirement. Reuse
        evaluated exchanges' extended horizons; before an exchange is feasible,
        aggregate savings across all compatible request roles and invocations.
        Remaining-run potential permits observation before physical feasibility
        can establish an extended investment. It does not shorten payback.
        """
        for target, (since, last, rate, charged, _) in self.investments.items():
            if provider not in target-self.resident or self.step-last > 2*self.history:
                continue
            if min(remaining, self.history+self.step-since)*rate > charged:
                return True
        capture = self.descriptions[provider].capture
        if capture is None:
            return False
        rate = 0.
        for request, weight in self.weighted_requests().items():
            replay = self.replay_cost(request, provider)
            if replay is not None:
                current, _ = self.cost_for_request(request)
                if current is not None:
                    rate += weight*max(0., current-replay)
        return rate*remaining > self.margin*capture

    @property
    def next_review(self):
        # Refresh a stable investment before a long observation gap invalidates
        # it. Matured-but-unrepaid exchanges have one bounded future deadline.
        return min((min(row[4], row[1]+2*self.history) for row in self.investments.values()
                    if row[4] is not None), default=None)

    def _horizon(self, target, rate, cost, remaining):
        base = min(self.history, remaining)
        old = self.investments.get(target)
        if (old is None or self.step-old[1] > 2*self.history
                or abs(rate-old[2]) > .1*max(abs(old[2]), 1e-12)
                or abs(cost-old[3]) > .1*max(abs(old[3]), 1e-12)):
            old = (self.step, self.step, rate, cost, None)
        since = old[0]
        horizon = min(remaining, base+self.step-since)
        deadline = None
        if horizon*rate <= cost+1e-9 and rate > 0 and remaining > cost/rate:
            deadline = max(self.step+1, since+floor(cost/rate-base)+1)
        self.investments[target] = (since, self.step, rate, cost, deadline)
        self.investments.move_to_end(target)
        while len(self.investments) > 32:
            self.investments.popitem(last=False)
        return horizon

    @staticmethod
    def _order(answer, additions):
        if answer is None or answer is False or not getattr(answer, 'allowed', True):
            return None
        witness = getattr(answer, 'witness', answer)
        order = tuple(witness)
        if len(order) != len(additions) or frozenset(order) != additions:
            raise ValueError('feasibility must return each added token exactly once in capture order')
        return order

    def propose(self, resident_tokens=None, *, feasible, add_closure=lambda tokens: tokens,
                retire_closure=lambda state, victims: state-frozenset(victims),
                access=None, protected=(), fixed=(), generation=None,
                remaining=None, force=False):
        """Return <=3 complete exchanges after metadata-only phase approval.

        ``add_closure(tokens)`` returns a dependency-closed allocation.
        ``retire_closure(state,victims)`` removes victims and their consumers.
        ``feasible(target)`` returns None/refusal or a phase-approved ordered
        tuple of all additions (or an object with allowed/witness fields).
        It must not synchronize, snapshot, allocate, retire, or inspect future
        inputs. Actual memory reservation/execution remains caller-owned.
        ``generation`` wakes physical revalidation; changing it alone does not
        erase otherwise-stable economic investment evidence.
        """
        if resident_tokens is not None:
            self.sync_resident(resident_tokens)
        S = self.resident
        if any(token not in self.descriptions for token in S):
            return ()
        if not force and self.step-self.last_check < self.interval:
            return ()
        self.last_check = self.step
        remaining = self.history if remaining is None else remaining
        if remaining <= 0:
            return ()
        weights = self.weighted_requests()
        protected = frozenset(add_closure(frozenset(protected)|frozenset(fixed)))
        fixed = frozenset(fixed)
        # Requested-hit eligibility can change while normalized
        # demand weights and residency remain identical. Include its bounded
        # set so an ineligible first review cannot memoize native forever.
        eligible = frozenset(token for region, counts in self.counts.items()
            for token, count in counts.items() if count >= self.hits.get(region, 4))
        economic_context = (S, protected, fixed, self.metadata_generation, eligible)
        context = (economic_context, generation)
        drift = sum(abs(weights.get(token, 0.)-self.last_weights.get(token, 0.))
                    for token in weights.keys() | self.last_weights.keys())
        demand_changed = drift >= self.drift*max(1., sum(weights.values()))
        changed = context != self.last_context or demand_changed
        if economic_context != self.last_economic_context or demand_changed:
            self.investments.clear()
        maturity = self.next_review
        if not force and not changed and (maturity is None or self.step < maturity):
            self.stats['skipped_decisions'] += 1
            return ()
        self.last_context, self.last_economic_context, self.last_weights = context, economic_context, weights
        self.stats['decisions'] += 1
        if not weights or any(self.native_cost(request) is None for request in weights):
            return ()
        access = self.access if access is None else access
        frozen_regions = {token[0] for token in fixed}
        catalog = tuple(self.descriptions)
        # Weighted provider maxima give exact independent native-bypass costs.
        native = sum(weight*self.native_cost(request) for request, weight in weights.items())
        benefit = {provider: tuple(weight*max(0., self.native_cost(request)-replay)
                   if replay is not None else 0.
                   for request, weight in weights.items()
                   for replay in (self.replay_cost(request,provider),))
                   for provider in self.descriptions}
        zero = (0.,)*len(weights)
        costs = {}
        indexes = {token: i for i, token in enumerate(catalog)}

        def serving(target):
            target = frozenset(target)
            if target not in costs:
                vector = zero
                for token in target:
                    if token not in benefit:
                        return None
                    vector = tuple(max(a, b) for a, b in zip(vector, benefit[token]))
                costs[target] = max(0., native-sum(vector))
            return costs[target]

        old_rate, protected_rate = serving(S), serving(protected)
        if protected_rate is None:
            return ()
        rows = []
        for token in catalog:
            if token in S or token[0] in frozen_regions:
                continue
            if token not in eligible:
                continue
            locked = frozenset(add_closure(protected|{token}))
            if any(k not in self.descriptions for k in locked) or any(k[0] in frozen_regions and k not in fixed for k in locked):
                continue
            if any(self.descriptions[k].capture is None for k in locked-S):
                continue
            gross = protected_rate-serving(locked)
            if gross <= 0:
                continue
            rows.append((token, self.request_weight(token,weights), gross))
        rows.sort(key=lambda row: (-row[1], -row[2], indexes[row[0]]))
        incoming = tuple(row[0] for row in rows[:self.max_candidates])
        bundles = [(token,) for token in incoming]
        if len(incoming) >= 2:
            bundles.append(incoming[:2])
        seen, plans = {S}, []

        def consider(target, locked):
            target = frozenset(target)
            if target in seen or len(seen)-1 >= self.max_states:
                return
            seen.add(target)
            if not locked <= target or any(k[0] in frozen_regions and k not in fixed for k in target):
                return
            final_rate = serving(target)
            if final_rate is None or old_rate-final_rate <= 0:
                self.investments.pop(target, None)
                return
            additions = target-S
            if any(self.descriptions[k].capture is None for k in additions):
                return
            cost = sum(self.descriptions[k].capture for k in additions)
            retirement = [self.retire_cost(k) if callable(self.retire_cost) else self.retire_cost for k in S-target]
            if any(value is None for value in retirement):
                return
            cost += sum(self._cost(value) for value in retirement)
            answer = feasible(target)
            order = self._order(answer, additions)
            if order is None:
                self.investments.pop(target, None)
                return
            # Finite input opportunities and temporarily worse capture prefixes
            # pay for the complete transition, using recent stationary demand.
            live, wait, probabilities = S & target, 0., []
            worst = max(old_rate, serving(live))
            for i, token in enumerate(order):
                probability = self.capture_probability(token,weights)
                if probability <= 0:
                    self.investments.pop(target, None)
                    return
                rate = old_rate if i == 0 else serving(live)
                wait += max(0., rate-final_rate)/probability
                live |= {token}
                worst = max(worst, serving(live))
                probabilities.append(probability)
            share = max(1, 32//max(1, len(order)))
            failure = min(1., sum((1-value)**share for value in probabilities))
            rate = old_rate-final_rate-max(0., worst-final_rate)*failure
            defer = max(0, getattr(answer, 'defer_steps', 0))
            wait += defer*max(0., serving(S & target)-final_rate)
            if rate <= 0:
                self.investments.pop(target, None)
                return
            charged = self.margin*cost+wait
            horizon = self._horizon(target, rate, charged, remaining)
            net = horizon*rate-charged
            if net > 1e-9:
                plans.append(Exchange(S, target, order, old_rate-final_rate, cost, horizon, net))

        for bundle in bundles:
            if len(seen)-1 >= self.max_states:
                break
            locked = frozenset(add_closure(protected|frozenset(bundle)))
            start = frozenset(add_closure(S|locked))
            consider(start, locked)
            victims = []
            for token in S-locked:
                after = frozenset(retire_closure(start, (token,)))
                if not locked <= after:
                    continue
                rank = (access.get(token, -1), indexes[token])
                victims.append((rank, token))
            state = start
            for _, token in sorted(victims, key=lambda row: row[0]):
                if token not in state:
                    continue
                state = frozenset(retire_closure(state, (token,)))
                if not locked <= state:
                    break
                consider(state, locked)
        self.stats['states'] += len(seen)-1
        self.stats['candidates'] += len(incoming)
        self.stats['investment_peak'] = max(self.stats['investment_peak'], len(self.investments))
        plans.sort(key=lambda plan: (-plan.net_savings, len(plan.additions), len(plan.target)))
        return tuple(plans[:self.shortlist])
