"""One lean economic allocation coordinator over registered replay regions.

Model adapters supply frozen costs and producer dependencies. This module owns
no model math and never removes entries merely to select native execution.
"""
from collections import Counter, deque, OrderedDict
from dataclasses import replace
from contextlib import contextmanager
import time

from cuda_runtime.cache import ReplayCache
from cuda_runtime.replay_policy import EconomicPolicy, RoleRequest


class ReplayAllocation:
    def __init__(self, manager, regions, costs, *, producers=(), horizon,
                 request_roles=None, capture_context=None):
        if not regions or type(horizon) is not int or horizon <= 0:
            raise ValueError('economic replay needs regions and a positive training horizon')
        self.manager = manager
        self.dynamic = frozenset(regions)
        self.stable = frozenset(r.cache for r in manager.registrations) - self.dynamic
        self.producers = tuple(producers)
        self.costs = costs
        self.request_roles = {cache:tuple(roles) for cache,roles in (request_roles or {}).items()}
        if any(cache not in self.dynamic or not roles for cache,roles in self.request_roles.items()):
            raise ValueError('request roles must describe registered economic regions')
        if self.request_roles and capture_context is None:
            raise ValueError('role providers require an explicit training capture context')
        self.capture_context = capture_context
        self.policy = self._new_policy()
        self.pending = self.source_generation = None
        self.native = Counter()
        self.role_calls = Counter()
        self.role_native = Counter()
        self.role_native_reasons = Counter()
        self.role_served = Counter()
        self._prefix_checked = {}
        self.counts = Counter()
        self.events = deque(maxlen=128)
        self.decision_seconds = deque(maxlen=256)
        self.cpu_seconds = self.wall_seconds = 0.
        self.depth = 0
        self.remaining = horizon
        self._state_cache = self._fixed_description_stamp = self._sync_stamp = None
        self.native_reasons = Counter()
        self._native_context = {}
        # Bounded physical refusals are separate from economic payback evidence.
        self._refusals = OrderedDict()
        self._refusal_generation = 0
        self.refusal_retry_steps = 64
        for cache in self.dynamic:
            cache.economic = self
            cache.demand.cooldown = 0
        manager.scheduler = self

    def _new_policy(self):
        return EconomicPolicy(role_costs=self._provider_costs,
            capture_probability=self._capture_probability,
            capture_opportunity=lambda request, candidate: request == candidate,
            retire_cost=lambda token: self.costs.retire(token[0].residency_name))

    def _provider_costs(self, cache, capacity):
        roles=self.request_roles.get(cache)
        return None if roles is None else {
            role:self.costs.get(cache.residency_name,capacity,role=role)[:2] for role in roles}

    def _capture_probability(self, provider, weights):
        if provider[0] in self.request_roles:
            # Registered preparation opportunities follow real family batches.
            return min(1.,sum(weight for request,weight in weights.items()
                if self.policy.request_provider(request)[0] is provider[0]))
        return min(1.,sum(weight for request,weight in weights.items()
            if self.policy.request_provider(request)==provider))

    def begin_step(self):
        self.policy.begin_step(self.manager.step_clock)

    @contextmanager
    def timing(self):
        outer = self.depth == 0
        self.depth += 1
        if outer:
            cpu, wall = time.thread_time(), time.perf_counter()
        try:
            yield
        finally:
            self.depth -= 1
            if outer:
                self.cpu_seconds += time.thread_time()-cpu
                self.wall_seconds += time.perf_counter()-wall

    def _tokens(self):
        # Identity-only change detection avoids rehashing large opaque keys on
        # every lookup, while detecting capture, release and temporary hiding.
        stamp = tuple((id(r.cache), tuple((id(k), id(v)) for k,v in r.cache.entries.items()))
                      for r in self.manager.registrations)
        if self._state_cache is None or self._state_cache[0] != stamp:
            tokens = frozenset(self.manager._entries())
            fixed = frozenset(t for t in tokens if t[0] in self.stable)
            self._state_cache = (stamp, tokens, fixed)
        return self._state_cache[1]

    def _sync_policy(self):
        tokens = self._tokens()
        stamp = (id(self.policy), tokens, self.policy.metadata_generation)
        if (self._sync_stamp is None or self._sync_stamp[0] != stamp[0]
                or self._sync_stamp[1] is not tokens or self._sync_stamp[2] != stamp[2]):
            self.policy.sync_resident(tokens)
            self._sync_stamp = stamp

    def _fixed(self):
        self._tokens()
        return self._state_cache[2]

    def _describe_fixed(self):
        fixed = self._fixed()
        stamp = (id(self.policy), fixed)
        if (self._fixed_description_stamp is not None
                and self._fixed_description_stamp[0] == stamp[0]
                and self._fixed_description_stamp[1] is fixed):
            return
        self._fixed_description_stamp = stamp
        for cache, key in fixed:
            allocation = self.manager._allocation(cache, key)
            # This work is constant across the optional predictor allocations;
            # it cancels from their difference, but still runs in timed steps.
            self.policy.describe(cache, key, allocation.capacity, key,
                                 native_cost=0., replay_cost=0., capture_cost=0.)

    def _retire(self, state, victims):
        result = set(state)-set(victims)
        entries = self.manager._entries()
        for token in victims:
            if token in entries:
                result.difference_update(self.manager._closure(token, entries))
        return frozenset(result)

    def _footprint(self, target):
        prepared = self.manager._prepared
        if prepared is None:
            return float('inf')
        total = sum(size for pool, size in prepared['pool_bytes'].items()
                    if prepared['pool_owners'].get(pool, set()) & target)
        total += sum(size for storage, size in prepared['storage_bytes'].items()
                     if prepared['storage_owners'].get(storage, set()) & target)
        for cache, key in target-self._tokens():
            total += self.manager.candidate_profile(cache, key)['retained_bytes'] or 0
        return total

    def _refusal_signature(self):
        """Existing host evidence only; observation refresh itself is not change."""
        manager = self.manager
        owners = tuple((id(cache), key, id(manager._resource_owner(reg, entry)),
                        bool(getattr(manager._resource_owner(reg, entry), 'in_use', False)))
                       for (cache, key), (reg, entry) in manager._entries().items())
        limits = tuple((id(cache), cache.limit, cache.byte_budget) for cache in self.dynamic)
        return (manager.memory_epoch, manager.estimate_epoch, manager.inventory_epoch,
                manager.mode, owners, frozenset(manager.current | manager.proposals), limits)

    def _refused(self, target, signature=None, *, first=None, completed=True):
        key = (target, first, completed)
        record = self._refusals.get(key)
        if record is None:
            return None
        signature = self._refusal_signature() if signature is None else signature
        if (record['signature'] != signature
                or self.manager.step_clock >= record['retry_at']):
            del self._refusals[key]
            self._refusal_generation += 1
            return None
        self.counts['memory_refusal_rechecks_avoided'] += 1
        return record

    def _target(self, target):
        return frozenset(t for t in target if t[0] in self.dynamic) | self._fixed()

    def _request_refusal(self, token, target=None):
        if target is None:
            target = None if self.pending is None else self.pending['target']
        if target is None or not self._refusals:
            return None
        # A refusal concerns the complete exchange as well as its first capture
        # and execution phase; a rejected larger plan cannot block a smaller one.
        return self._refused(self._target(target), first=token, completed=False)

    def _remember_refusal(self, target, plan, *, first=None, completed=True, reason=None):
        target = self._target(target)
        reason = reason or plan.reason
        refused = plan if not plan and reason == plan.reason else replace(plan, allowed=False, reason=reason)
        key = (target, first, completed)
        self._refusals[key] = dict(signature=self._refusal_signature(),
            retry_at=self.manager.step_clock + self.refusal_retry_steps, plan=refused)
        self._refusals.move_to_end(key)
        while len(self._refusals) > 128:
            self._refusals.popitem(last=False)
        self.events.append(dict(step=self.manager.step_clock, kind='memory_refusal',
            reason=reason, first=None if first is None else self._token(first),
            completed_boundary=completed, required_bytes=plan.required_bytes,
            available_bytes=plan.available_bytes, details=plan.details,
            target=[self._token(token) for token in target],
            retry_at=self.manager.step_clock + self.refusal_retry_steps))

    def _preview(self, target, *, first=None, completed=True):
        target = self._target(target)
        refused = self._refused(target, first=first, completed=completed)
        if refused is not None:
            return refused['plan']
        current = self._tokens()
        if any(cache not in self.dynamic and (cache,key) not in current for cache,key in target):
            return None
        for cache in self.dynamic:
            members = {(c,k) for c,k in target if c is cache}
            if cache.limit is not None and len(members) > cache.limit:
                return None
            if any(key not in cache.allocations for _,key in members):
                return None
            if cache.byte_budget is not None:
                budget = cache.byte_budget
                if budget is not None and self._footprint(frozenset(members)) > budget:
                    return None
        plan = self.manager.preview_exchange(current-target, tuple(target-current),
                                             first=first, completed=completed)
        if not plan:
            self._remember_refusal(target, plan, first=first, completed=completed)
        return plan

    def resolve(self, cache, request, admit, enabled, signature, minimum, capacity, cost):
        with self.timing():
            return self._resolve(cache, request, admit, enabled, signature, minimum, capacity, cost)

    def boundary(self):
        with self.timing():
            return self._boundary()

    def _resolve(self, cache, request, admit, enabled, signature, minimum, capacity, cost):
        cache.approved = None
        serving = ReplayCache.serving_key(cache, request, enabled=enabled, signature=signature,
                                           minimum=minimum, capacity=capacity, cost=cost)
        compatible_serving = serving
        semantic = signature(request) if signature is not None else request
        allocation = cache.allocations[request]
        native, replay, capture = self.costs.get(cache.residency_name, allocation.capacity)
        self.policy.observe(cache, request, allocation.capacity, semantic,
                            native_cost=native, replay_cost=replay, capture_cost=capture,
                            admission_hits=cache.demand.admission_hits)
        self._describe_fixed()
        self._sync_policy()
        if enabled and native is not None and replay is not None:
            _, chosen = self.policy.cost_for(cache, request, self._tokens())
            serving = chosen[1] if chosen is not None else None
        elif not enabled:
            serving = None
        # Reasons are buffered host metadata, aggregated by shape/context;
        # no device reads, timers or per-call file I/O.
        if serving is None:
            available = tuple(sorted(self.policy.descriptions[(cache,k)].capacity for k in cache.entries
                                     if (cache,k) in self.policy.descriptions))
            best_replay = min((self.policy.descriptions[(cache,k)].replay
                              for k in cache.entries if (cache,k) in self.policy.descriptions
                              and self.policy._compatible((cache,request),(cache,k))
                              and self.policy.descriptions[(cache,k)].replay is not None), default=None)
            reason = ('disabled' if not enabled else 'missing_compatible_graph'
                      if compatible_serving is None else 'cost_based_bypass' if serving is None else 'replay')
            admission = ('disabled' if not enabled else 'native_measurement' if self.manager.measuring
                         else 'eligible' if admit else 'insufficient_recent_demand_or_adapter_backoff')
            if admission == 'eligible':
                admission = ('pending_exact_opportunity' if self.pending is not None else
                             'awaiting_economic_review' if max(0,native-replay)*min(256,max(0,self.remaining-self.manager.step_clock)) > 1.25*capture else
                             'insufficient_estimated_payback') if native is not None and replay is not None and capture is not None else 'unknown_cost'
            self._native_context[cache] = (cache.residency_name, allocation.capacity, reason,
                available, native, best_replay, admission)
        else:
            self._native_context.pop(cache, None)
        # Native bypass must reserve its actual suffix while all old owners
        # remain registered. The reservation may legitimately reclaim one.
        self.manager.before(cache, request, enabled=enabled and serving is not None, serving=serving)
        self._sync_policy()
        refusal = self._request_refusal((cache, request))
        if refusal is not None and cache in self._native_context:
            context = self._native_context[cache]
            self._native_context[cache] = (*context[:-1], 'backoff:' + refusal['plan'].reason)
        if (enabled and admit and refusal is None and request not in cache.entries and not self.manager.measuring
                and native is not None and replay is not None and capture is not None
                and max(0,native-replay)*min(256,max(0,self.remaining-self.manager.step_clock)) > 1.25*capture):
            profile = self.manager.candidate_profile(cache, request)
            if profile['prefix_bytes'] is None:
                self.manager.prepare_inventory()
                self.counts['admission_prefix_observations'] += 1
        if enabled and admit and self._consume_capture(cache,request):
            return request
        if serving is not None and serving in cache.entries:
            cache.compatible_hits += int(serving != request)
            return serving
        if serving is not None:
            context = self._native_context.get(cache, (cache.residency_name, allocation.capacity, None, (), native, None, 'physical_release_shortfall'))
            self._native_context[cache] = (*context[:2], 'provider_lost_after_reservation', *context[3:])
            # A physically rechecked exchange may have retired this provider
            # before discovering a shortfall. Its original replay reservation
            # does not cover the native suffix we now actually execute.
            self.manager.before(cache, request, enabled=False, serving=None)
        self.native[cache.residency_name] += 1
        context = self._native_context.get(cache)
        if context is not None:
            self.native_reasons[context] += 1
        return None

    def record_request(self, cache, key, role, *, enabled=True, signature=None,
                       invocation=0, select=True):
        """Observe each actual B-row call once; this never starts a capture."""
        if role not in self.request_roles.get(cache,()):
            raise ValueError('unknown shared-provider request role')
        with self.timing():
            allocation = cache.allocations[key]
            semantic = signature(key) if signature is not None else key
            native, replay, capture_cost = self.costs.get(cache.residency_name, allocation.capacity)
            cache.observe(key)
            self.policy.observe(cache,key,allocation.capacity,semantic,role=role,
                native_cost=native,replay_cost=replay,capture_cost=capture_cost,
                admission_hits=cache.demand.admission_hits)
            self.role_calls[role] += 1
            if not select:
                self.manager.note_invocation(cache,key=key,context=(role,invocation))
                return None
            return self.serving(cache,key,role,enabled=enabled,invocation=invocation)

    def serving(self, cache, key, role, *, enabled=True, invocation=0):
        """Re-evaluate service without another demand sample after preparation."""
        with self.timing():
            self._describe_fixed()
            self._sync_policy()
            request = RoleRequest((cache,key),role)
            _, provider = self.policy.cost_for_request(request,self._tokens()) if enabled else (None,None)
            serving = provider[1] if provider is not None else None
            self.manager.before(cache,key,enabled=enabled and serving is not None,
                                serving=serving,context=(role,invocation))
            self._sync_policy()
            if role=='ntp' and enabled:
                self.observe_preparation(cache,key)
            if serving is not None and serving not in cache.entries:
                self.manager.before(cache,key,enabled=False,serving=None,
                                    context=(role,invocation))
                serving = None
            if serving is None:
                compatible = tuple(token for token in self._tokens() if token[0] is cache
                                   and self.policy._compatible((cache,key),token))
                reason = 'disabled' if not enabled else 'cost_based_bypass' if compatible else 'missing_compatible_graph'
                caps = tuple(sorted(self.policy.descriptions[token].capacity for token in compatible))
                self._native_context[cache] = (cache.residency_name,cache.allocations[key].capacity,
                    reason,caps,self.policy.native_cost(request),
                    min((self.policy.replay_cost(request,t) for t in compatible),default=None),
                    'shared_training_opportunity_only')
            else:
                self._native_context.pop(cache,None)
            return serving

    def executed(self, cache, key, role, provider):
        """Record one actual dispatch; selection/preparation never counts as work."""
        if provider is None:
            self.native[cache.residency_name] += 1
            self.role_native[role] += 1
            context = self._native_context.get(cache)
            if context is not None:
                self.native_reasons[context] += 1
                self.role_native_reasons[(role,context)] += 1
        else:
            self.role_served[(role,cache.allocations[key].capacity,
                              cache.allocations[provider].capacity)] += 1

    def preparation_candidates(self, cache):
        """Recent qualified physical keys; caller validates current input recipes."""
        required=cache.demand.admission_hits
        return tuple(key for (region,key),count in self.policy.counts.get(cache,{}).items()
                     if region is cache and count>=required and key not in cache.entries
                     and key in cache.allocations)

    def observe_preparation(self, cache, key):
        """Observe an unknown real training prefix once; no demand or capture."""
        if (not self.manager.active or self.manager.measuring or key in cache.entries
                or self.policy.counts.get(cache,{}).get((cache,key),0)<cache.demand.admission_hits):
            return False
        stamp=(id(self.policy),self.manager.estimate_epoch,self.manager.mode)
        token=(cache,key)
        if self._prefix_checked.get(token)==stamp:
            return False
        approved = self.pending is not None and token in self.pending['target']-self._tokens()
        if not approved and not self.policy.preparation_worthwhile(
                token, max(0,self.remaining-self.manager.step_clock)):
            # Demand, payback maturity or a pending exchange can change without
            # a memory-estimate update. Only cache completed prefix checks.
            return False
        with self.manager.training_context(cache):
            profile=self.manager.candidate_profile(cache,key)
            if profile['prefix_bytes'] is None:
                self.manager.observe_training_prefix(cache,key)
                self.counts['admission_prefix_observations']+=1
                observed=True
            else:
                observed=False
        self._prefix_checked[token]=(id(self.policy),self.manager.estimate_epoch,self.manager.mode)
        if len(self._prefix_checked)>self.policy.max_keys:
            self._prefix_checked={token:value for token,value in self._prefix_checked.items()
                                  if token in self.policy.descriptions}
        return observed

    def prepare_capture(self, cache, key):
        """Consume validated training preparation without another demand call."""
        if cache not in self.request_roles:
            raise ValueError('preparation requires an explicitly registered role provider')
        with self.timing(), self.capture_context(cache):
            return self._consume_capture(cache,key)

    def _consume_capture(self, cache, key):
        cache.approved=None
        if self.pending is None or self.manager.measuring:
            return False
        current=self._tokens()
        missing=tuple(token for token in self.pending['order'] if token not in current)
        intended=frozenset(t for t in self.pending['target'] if t[0] in self.dynamic)-current
        token=(cache,key)
        if intended!=frozenset(missing):
            self.pending=None
            return False
        if not missing or missing[0]!=token:
            return False
        if self.manager.step_clock-self.pending['created']>32:
            self.pending=None
            self.policy.last_context=None
            self.counts['pending_timeouts']+=1
            return False
        if self._request_refusal(token, self.pending['target']) is not None:
            return False
        plan=self._preview(self.pending['target'],first=token,completed=False)
        verified=self.manager.execute_exchange(plan) if plan else False
        if verified:
            self.pending['order']=verified.witness
            allocation=cache.allocations[key]
            self.manager.requests[cache]=key
            self.manager.phase_names[cache]=self.manager._phase_name(cache,allocation)
            self.manager.features[self.manager.phase_names[cache]]=allocation.capacity
            cache.approved=(key,cache.demand.clock)
            if cache in self.request_roles:
                self.counts['training_preparations_approved']+=1
            return True
        failure=self.manager.last_exchange_failure if plan else plan
        if failure is None and plan is not None:
            failure=replace(plan,allowed=False,reason='physical_release_shortfall')
        if plan is not None and plan.reason in ('active_owner','serving_owner'):
            self.pending['retire_at_end']=True
        else:
            self.counts['capture_preflight_refusals']+=1
            if failure is not None:
                self._remember_refusal(self.pending['target'],failure,first=token,completed=False)
            context=self._native_context.get(cache)
            if context is not None:
                self._native_context[cache]=(*context[:-1], 'preflight:' +
                    (failure.reason if failure is not None else 'local_limit_or_budget'))
            self.pending=None
        return False

    def _boundary(self):
        if not all(cache.entries for cache in self.producers):
            self.pending = None
            return
        source = tuple((id(cache), key, id(entry)) for cache in self.producers for key, entry in cache.entries.items())
        if source != self.source_generation:
            self.source_generation = source
            self.pending = None
            # Old producer bindings can never become capture inputs again.
            previous = {token:self.policy.descriptions[token] for token in self._tokens()
                        if token in self.policy.descriptions}
            self.policy = self._new_policy()
            for (cache,key),row in previous.items():
                self.policy.describe(cache,key,row.capacity,row.semantic,
                    native_cost=row.native,replay_cost=row.replay,capture_cost=row.capture)
            self.policy.begin_step(self.manager.step_clock)
            self.counts['producer_context_resets'] += 1
        if (self.pending is None and self.policy.step-self.policy.last_check < self.policy.interval):
            return
        self._describe_fixed()
        current = self._tokens()
        self._sync_policy()
        if self.pending is not None:
            missing = tuple(token for token in self.pending['order'] if token not in current)
            if not missing:
                self.pending = None
            elif self.manager.step_clock-self.pending['created'] > 32:
                self.pending = None
                self.policy.last_context = None
                self.counts['pending_timeouts'] += 1
            elif self.pending.pop('retire_at_end', False):
                plan = self._preview(self.pending['target'])
                verified = self.manager.execute_exchange(plan) if plan else False
                if verified:
                    self.pending['order'] = verified.witness
                else:
                    if plan:
                        failure = self.manager.last_exchange_failure
                        if failure is None:
                            failure = replace(plan, allowed=False, reason='physical_release_shortfall')
                        self._remember_refusal(self.pending['target'], failure)
                    self.pending = None
                    self.counts['exchange_execution_refusals'] += 1
                return
            else:
                return
        if self.policy.step-self.policy.last_check >= self.policy.interval:
            self.manager.completed_inventory()
            if self._refusals:
                signature = self._refusal_signature()
                for target, first, completed in tuple(self._refusals):
                    self._refused(target, signature, first=first, completed=completed)
        before = time.perf_counter()
        decisions_before = self.policy.stats['decisions']
        with self.manager.readonly_planning():
            plans = self.policy.propose(current, fixed=self._fixed(),
                feasible=lambda target:self._preview(target),
                retire_closure=self._retire,
                generation=(self.manager.memory_epoch, self.manager.estimate_epoch,
                            self.manager.inventory_epoch, self._refusal_generation),
                remaining=max(0,self.remaining-self.manager.step_clock))
        if self.policy.stats['decisions'] > decisions_before:
            self.decision_seconds.append(time.perf_counter()-before)
        for exchange in plans:
            plan = self._preview(exchange.target)
            if not plan:
                continue
            # Keep incumbents until the first usable capture input actually
            # arrives. A forecast does not justify retiring now and hoping.
            self.pending = dict(target=exchange.target, order=plan.witness,
                                created=self.manager.step_clock)
            self.counts['exchanges'] += 1
            self.events.append(dict(step=self.manager.step_clock,kind='exchange',
                victims=[self._token(t) for t in plan.victims],
                additions=[self._token(t) for t in plan.witness],
                net_estimated_savings=exchange.net_savings))
            break

    def _token(self, token):
        cache,key = token
        return dict(region=cache.residency_name,
                    capacity=cache.allocations[key].capacity if key in cache.allocations else None,
                    key=repr(key)[:180])

    def stats(self):
        values=sorted(self.decision_seconds)
        return dict(role_calls=dict(self.role_calls),role_native=dict(self.role_native),
            role_native_reasons=[dict(role=role,region=c[0],requested_capacity=c[1],reason=c[2],
                available_capacities=c[3],native_estimated_ms=c[4],best_compatible_replay_ms=c[5],
                admission=c[6],calls=n) for (role,c),n in self.role_native_reasons.items()],
            role_served=[dict(role=role,requested=req,served=served,calls=n)
                for (role,req,served),n in self.role_served.items()],
            mode='lean',scope='registered economic regions; fixed-region lifecycle retained',
            costs=self.costs.values,counts=dict(self.counts),native_fallbacks=dict(self.native),
            native_reasons=[dict(region=k[0],requested_capacity=k[1],reason=k[2],
                available_capacities=k[3],native_estimated_ms=k[4],best_compatible_replay_ms=k[5],
                admission=k[6],calls=v) for k,v in self.native_reasons.items()],
            control_thread_cpu_seconds=self.cpu_seconds,control_wall_seconds=self.wall_seconds,
            decision_mean_ms=sum(values)/len(values)*1000 if values else None,
            decision_p95_ms=values[int(.95*(len(values)-1))]*1000 if values else None,
            decision_max_ms=max(values)*1000 if values else None,
            policy=dict(self.policy.stats),events=list(self.events))

