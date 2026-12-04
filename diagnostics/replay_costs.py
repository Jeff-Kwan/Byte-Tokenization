"""Explicit offline native/replay/capture cost preparation from real input anchors.

Run python -m diagnostics.replay_costs --config CONFIG --output COSTS, or
call prepare_costs(model, selected=..., reward=...) in an isolated setup.
It never runs from training, constructs a scheduler or invents bootstrap costs.
Two initial plus at most two repeated captures produce the accepted four-capture
protocol. Actual model methods, capture helpers and shared retirement are used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from types import SimpleNamespace
import time

import torch

from cuda_runtime.regions import ForwardEntry, TrainingEntry
from cuda_runtime.residency import ResidencyManager
from model.runtime.backbone_graph import RewardGraphs
from model.runtime.region_graph import SelectedGraphs
from model.runtime.region_graph import SelectedRegion, attention_resources, capture_region
from diagnostics.setup import compiler_delta, compiler_snapshot


@dataclass
class Inputs:
    region: str
    key: object
    capacity: tuple
    semantic: tuple
    tensors: tuple
    borrowed: dict
    shared_key: object = None


def _zero(model, inputs):
    model.zero_grad(set_to_none=True)
    for tensor in inputs:
        if tensor.requires_grad:
            tensor.grad = None


def _event_cost(function, prepare):
    """One untimed call, then one synchronized CUDA-event observation."""
    prepare()
    began = time.perf_counter()
    function()
    torch.cuda.synchronize()
    untimed_ms = (time.perf_counter()-began)*1000
    prepare()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    began = time.perf_counter()
    start.record()
    function()
    end.record()
    end.synchronize()
    return dict(ms=start.elapsed_time(end), untimed_host_ms=untimed_ms,
                timed_host_ms=(time.perf_counter()-began)*1000,
                observations=1, untimed_calls=1)



def _measure_selected(graph, data):
    model = graph.model
    entry = graph.selected.cache.entries[data.key]
    owner = entry.owner
    owner.assert_reusable()
    # Use a fresh actual production region so its diagnostic score field cannot
    # keep the retired entry's graph-pool output alive during recapture.
    region = SelectedRegion(model, data.capacity[2], data.semantic[0], data.semantic[1])

    def run(function):
        with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            costs = function(*data.tensors)
            costs.mean().backward()
        del costs
        owner.assert_reusable()

    prepare = lambda: _zero(model, data.tensors)
    native = _event_cost(lambda: run(region), prepare)
    replay = _event_cost(lambda: run(owner), prepare)
    prepare()
    # The fresh native region holds only its diagnostic logits, no model state.
    region.scores = None
    return native, replay


def _reward_function(graph, data):
    model = graph.model
    ablate = data.semantic[0]
    slots = data.capacity[2]

    def forward(*values):
        return model._packed_route_objective(*values[:4],
            lambda index, sequence: model.stages[index](sequence), ablate,
            slots=slots, prepared=values[4:] or None)[1]
    return forward


def _measure_reward(graph, data):
    entry = graph.reward.cache.entries[data.key]
    function = _reward_function(graph, data)

    def native():
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            output = function(*data.tensors)
        del output

    def replay():
        # All existing static buffers already contain the calibration values.
        # Direct replay avoids altering borrowed producers through generic copy.
        with torch.no_grad():
            entry.graph.replay()

    return _event_cost(native, lambda: None), _event_cost(replay, lambda: None)


def _resources(model, data):
    result = []
    if data.capacity[2]:
        result.extend(attention_resources([model.stages[1]],
            model.coarse_slots(data.capacity[2], data.capacity[1]), data.tensors[0].device))
    if model.post is not None:
        result.extend(attention_resources([model.post], data.capacity[1], data.tensors[0].device))
    return result


def _capture_entry(graph, data):
    """Actual production captures, preserving each adapter's entry bookkeeping."""
    adapter = getattr(graph, data.region)
    cache = adapter.cache
    started = cache.captured()
    if not cache.residency.active:
        # Offline callers have no optimizer-step/native calibration lifecycle.
        # Explicit capture measurement still records real transient/retained
        # observations for recapture feasibility and physical-release checks.
        cache.residency.capture_started(cache, key=data.key)
        started = time.perf_counter()
    from cuda_runtime.capture import prepare_capture
    prepare_capture()  # Approved offline capture; before resources/static surfaces.
    if data.region == 'selected':
        module = SelectedRegion(graph.model, data.capacity[2], data.semantic[0], data.semantic[1])
        resources = tuple(_resources(graph.model, data))
        cache.entries[data.key] = TrainingEntry(capture_region(module, data.tensors, data.borrowed, prepare_capture=None),
                                               resources, module)
    else:
        resources = [binding.owner for binding in data.borrowed.values()]
        resources.extend(_resources(graph.model, data))
        cache.entries[data.key] = ForwardEntry.capture(_reward_function(graph, data), data.tensors,
            static=data.tensors, borrowed=data.borrowed, resources=resources, dtype=torch.bfloat16)
        shared = data.shared_key
        if shared not in adapter.shared_inputs:
            adapter.shared_inputs[shared] = {index: value for index, value in enumerate(data.tensors)
                                            if index not in (2, 3)}
        adapter.shared_refs[shared] = adapter.shared_refs.get(shared, 0)+1
        adapter.entry_shared_key[data.key] = shared
    elapsed = cache.capture_finished(started)
    cache.residency.dirty = True
    if data.region == 'reward':
        adapter._trim(keep=(data.key,))
        if adapter.byte_budget is not None and adapter.cache_footprint()['total_bytes'] > adapter.byte_budget:
            raise RuntimeError('calibration recapture exceeds the existing reward-cache byte budget')
    return elapsed


def _steady_capture(graph, data, ordinal):
    """Preflight before destruction; actual physical release gates recapture."""
    manager = graph.residency
    adapter = getattr(graph, data.region)
    cache = adapter.cache
    if data.key not in cache.entries:
        return dict(status='unavailable', reason='entry_already_reclaimed')
    if manager.active:
        return dict(status='unavailable', reason='optimizer_step_still_active')
    owner = getattr(cache.entries[data.key], 'owner', None)
    if owner is not None:
        owner.assert_reusable()
        if owner.in_use:
            return dict(status='unavailable', reason='owner_still_referenced_by_autograd')
    # The old key is resident, so preview an explicit metadata alias first. It
    # carries the identical Allocation and is never executed or inserted.
    alias = ('offline-cost-calibration', data.region, ordinal)
    allocation = cache.allocations[data.key]
    cache.describe(alias, allocation.capacity, allocation.semantic, allocation.staging_bytes)
    try:
        manager.prepare_inventory()
        plan = manager.preview_exchange({(cache, data.key)}, ((cache, alias),), completed=True)
        if not plan:
            return dict(status='unavailable', reason=plan.reason, details=plan.details)
        # Avoid strong local roots in the physical-release transaction.
        del owner
        began = time.perf_counter()
        released = manager.execute_exchange(plan)
        retire_ms = (time.perf_counter()-began)*1000
        if not released:
            return dict(status='unavailable', reason='post_release_feasibility_denied', retire_ms=retire_ms)
        if data.key in cache.entries:
            return dict(status='unavailable', reason='incumbent_not_released', retire_ms=retire_ms)
        # Now revalidate the real absent key. This does not rely on an alias to
        # authorize a different execution or on logical bytes implying release.
        manager.prepare_inventory()
        final = manager.preview_exchange((), ((cache, data.key),), completed=True)
        if not final:
            return dict(status='unavailable', reason=final.reason, details=final.details,
                        retire_ms=retire_ms)
        compiled_before = compiler_snapshot()
        capture_ms = _capture_entry(graph, data)
        torch.cuda.synchronize()
        compiler = compiler_delta(compiled_before, compiler_snapshot())
        manager.prepare_inventory()
        return dict(status='measured', capture_ms=capture_ms, retire_ms=retire_ms,
                    capture_is_steady=not bool(compiler['frame_compile_seconds']),
                    compiler=compiler,
                    retire_scope='Inclusive completed-step exchange/release transaction, including physical verification',
                    capture_scope='Actual repeated production capture, including helper warmup/instantiation and cache accounting')
    finally:
        cache.allocations.pop(alias, None)


def _calibrate_costs(graph, *, max_predictor_captures=4, snapshots):
    if graph is None or graph.reward is None:
        raise ValueError('selected and reward hierarchy replay are required for calibration')
    if graph.residency.active:
        raise RuntimeError('finish the optimizer step before offline cost calibration')
    torch.cuda.synchronize()
    captures_before = {name: getattr(graph, name).cache.captures for name in ('selected', 'reward')}
    if sum(captures_before.values()) > max_predictor_captures:
        raise RuntimeError('preparation already exceeded the predictor capture allowance')
    result = dict(status='measured', regions={}, predictor_captures_before=captures_before,
        scope='Explicit offline preparation from caller-selected real predictor inputs; no route sampling or optimizer updates. Native/replay anchors each have one untimed and one CUDA-event call. Selected includes backward; reward is forward only. Gradient zeroing is outside event timing.')
    model = graph.model
    observer = getattr(model, 'training_observer', None)
    model.training_observer = None
    try:
        for name, data in snapshots.items():
            cache = getattr(graph, name).cache
            native, replay = (_measure_selected(graph, data) if name == 'selected'
                              else _measure_reward(graph, data))
            result['regions'][name] = dict(capacity=list(data.capacity), native_ms=native['ms'],
                replay_ms=replay['ms'], capture_ms=cache.capture_ms/max(1, cache.captures),
                retire_ms=None, native_observation=native, replay_observation=replay,
                provenance=dict(capture='Existing first-capture mean; may include compilation. Replaced only by successful repeated-capture observation.',
                                inputs='Caller-provided real packed predictor tensors and explicit borrowed-buffer bindings',
                                semantic=repr(data.semantic)))
        # At most one repeated capture per predictor, with the original capture
        # counts included in the global four-capture preparation allowance.
        for ordinal, (name, data) in enumerate(snapshots.items()):
            remaining = max_predictor_captures-sum(getattr(graph, region).cache.captures
                                                for region in ('selected', 'reward'))
            repeat = (_steady_capture(graph, data, ordinal) if remaining > 0 else
                      dict(status='unavailable', reason='four_predictor_capture_allowance_exhausted'))
            result['regions'][name]['repeat_capture'] = repeat
            if repeat['status'] == 'measured':
                result['regions'][name].update(capture_ms=repeat['capture_ms'], retire_ms=repeat['retire_ms'])
                result['regions'][name]['provenance']['capture'] = (
                    'Repeated production capture without new compiler frames' if repeat['capture_is_steady'] else
                    'Repeated production capture included new compilation; not a steady capture estimate')
                if not repeat['capture_is_steady']:
                    result['status'] = 'partial'
            else:
                result['status'] = 'partial'
        result['predictor_captures_after'] = {name: getattr(graph, name).cache.captures
                                            for name in ('selected', 'reward')}
        if sum(result['predictor_captures_after'].values()) > max_predictor_captures:
            raise RuntimeError('offline calibration exceeded four predictor captures')
        return result
    finally:
        _zero(model, tuple(value for data in snapshots.values() for value in data.tensors))
        model.training_observer = observer


@dataclass(frozen=True)
class PredictorInputs:
    """Real packed predictor arguments, not a shape-only or fabricated cost anchor.

    capacity=(route_rows, byte_length, padded_coarse_slots). tensors are exactly
    (tokens, fine, route_rows, emission_masks, *shared_pool_preparation), with the
    appropriate differentiable selected inputs and detached reward inputs.
    borrowed uses the normal BufferBinding contract; it is optional when no
    producer storage is borrowed. The caller retains these inputs until return.
    """
    capacity: tuple
    tensors: tuple
    ablate: bool = False
    identity_rows: bool = False
    borrowed: dict = field(default_factory=dict)


def _anchor(name, data):
    tensors = tuple(data.tensors)
    if len(tensors) < 4 or len(data.capacity) != 3:
        raise ValueError('capacity must have three dimensions and predictor inputs at least four tensors')
    rows, length, slots = data.capacity
    if rows < 1 or length < 1 or slots < 1:
        raise ValueError('cost anchors require positive route rows, byte length and coarse slots')
    if any(not isinstance(value, torch.Tensor) or not value.is_cuda for value in tensors):
        raise ValueError('all predictor inputs must be actual CUDA tensors')
    if tensors[0].ndim != 2 or tensors[0].size(1) != length or tensors[2].numel() != rows:
        raise ValueError('tokens/row inputs do not match the advertised capacity')
    if tuple(tensors[3].shape) != (rows, length):
        raise ValueError('emission masks must match (route_rows, byte_length)')
    metadata = tuple((x.device, x.dtype, x.shape) for x in tensors)
    if name == 'selected':
        semantic = (data.ablate, data.identity_rows, bool(data.borrowed), False,
                    tuple(x.requires_grad for x in tensors))
        key = (metadata, slots, data.ablate, data.identity_rows)
    else:
        if any(value.requires_grad for value in tensors):
            raise ValueError('reward inputs must be detached')
        semantic = (data.ablate, bool(data.borrowed), False)
        key = (metadata, slots, data.ablate)
    return Inputs(name, key, tuple(data.capacity), semantic, tensors, dict(data.borrowed),
                  shared_key=('offline-cost', name))


def prepare_costs(model, *, selected, reward, output=None):
    """Prepare anchors without an existing scheduler or cost artifact.

    Run in an isolated model instance after preparing real predictor inputs.
    Native selected forward/backward and no-grad reward are measured once after
    one untimed call. Capture/retirement use the production helpers. No optimizer
    or sampling runs here. Native warmup may compile; a repeated capture containing
    new compilation is explicitly marked partial. Partial artifacts must not be
    used as complete economic-scheduling inputs.

    The first unknown workspace remains empirical uncertainty: CUDA/OOM errors
    propagate. The callable never decreases the supplied workload. It owns and
    releases its temporary caches and restores model observer/training mode;
    existing gradients are cleared, so do not call it amid a training step.
    """
    if output is not None and Path(output).exists():
        raise FileExistsError('refusing to overwrite an existing cost artifact')
    anchors = {name: _anchor(name, data) for name, data in
               (('selected', selected), ('reward', reward))}
    training = model.training
    model.train()
    graph = SimpleNamespace(model=model,
        selected=SelectedGraphs(model, 1, 128),
        reward=RewardGraphs(model, 1),
        residency=ResidencyManager(shared_resources=lambda: (
            *model.parameters(), *model.buffers(),
            *(value for data in anchors.values() for value in data.tensors))))
    manager = graph.residency
    for name in anchors:
        adapter = getattr(graph, name)
        def release(key, adapter=adapter):
            if adapter is graph.reward:
                adapter._release(key)
            else:
                del adapter.cache.entries[key]
                adapter.cache.demand.forget(key)
        manager.register(adapter.cache, name, lambda key, cache=adapter.cache: cache.allocations[key].capacity,
            release, resources=lambda entry: entry.inventory(),
            features=lambda size: (*size, size[0]*size[1], size[0]*size[2]))
    began = time.perf_counter()
    try:
        # Explicit initial capture, not admission through a temporary scheduler.
        for name, data in anchors.items():
            cache = getattr(graph, name).cache
            cache.describe(data.key, data.capacity, data.semantic)
            manager.prepare_inventory()
            plan = manager.preview_exchange((), ((cache, data.key),), completed=True)
            if not plan:
                raise RuntimeError(f'initial {name} cost capture refused: {plan.reason}')
            _capture_entry(graph, data)
            torch.cuda.synchronize()
        result = _calibrate_costs(graph, snapshots=anchors)
        from model.runtime.replay_costs import artifact_identity
        result.update(**artifact_identity(model), wall_seconds=time.perf_counter()-began,
            scope_note='Offline explicit input anchors, fresh predictor caches; no optimizer updates. Input preparation and initial compilation are outside native/replay event timings.')
        if output is not None:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x') as stream:
                stream.write(json.dumps(result, indent=2)+'\n')
        return result
    finally:
        torch.cuda.synchronize()
        graph.selected.cache.reset()
        graph.reward.cache.reset()
        graph.reward.shared_inputs.clear()
        graph.reward.shared_refs.clear()
        graph.reward.entry_shared_key.clear()
        manager.clear_step()
        model.train(training)


def prepare_shared_costs(model, selected, *, output=None):
    """Measure real native/replay role costs without constructing a scheduler.

    Inputs remain detached encoder/preparation output leaves, matching the prior
    accepted stage-timing protocol. Standalone inputs are staged normally unless
    the caller supplies genuine producer bindings. Forward-only native and replay
    both include one independent cost copy. NTP includes predictor backward, not
    encoder/preparation backward or optimizer. No parameter updates occur.
    """
    if output is not None and Path(output).exists():
        raise FileExistsError('refusing to overwrite an existing shared cost artifact')
    if getattr(model, 'deduplicate_routes', False):
        raise ValueError('shared-protocol preparation requires explicit dedup off')
    from cuda_runtime.cache import ReplayCache
    from cuda_runtime.lifetime import PoolLease
    from model.runtime.replay_costs import artifact_identity
    data = _anchor('selected', selected)
    cache = ReplayCache(1, resources=lambda entry: entry.inventory())
    lease = PoolLease(data.tensors[0].device)
    manager = ResidencyManager(shared_resources=lambda: (
        *model.parameters(), *model.buffers(), *data.tensors))
    def release(key):
        lease.unregister(cache.entries[key].owner)
        del cache.entries[key]
        cache.demand.forget(key)
    manager.register(cache, 'selected', lambda key: cache.allocations[key].capacity,
        release, resources=lambda entry: entry.inventory(),
        features=lambda size: (*size,size[0]*size[1],size[0]*size[2]), serial_working_set=True)
    manager.register_shared(cache,capture_pool_metadata=lambda key:lease._pool)
    cache.describe(data.key,data.capacity,data.semantic)
    native = SelectedRegion(model,data.capacity[2],data.semantic[0],data.semantic[1])
    training = model.training
    model.train()
    began = time.perf_counter()
    try:
        def capture():
            manager.capture_started(cache,key=data.key)
            started = cache.captured()
            with lease.capture():
                owner = capture_region(SelectedRegion(model,data.capacity[2],data.semantic[0],data.semantic[1]),
                    data.tensors,data.borrowed,pool=lease.pool,prepare_capture=lease.prepare_capture,
                    stream=lease.capture_stream,lease=lease)
                resources = _resources(model, data)
                cache.entries[data.key] = TrainingEntry(owner,tuple(resources),owner.module)
            elapsed = cache.capture_finished(started)
            torch.cuda.synchronize()
            return elapsed

        manager.prepare_inventory()
        plan = manager.preview_exchange((),((cache,data.key),),completed=True)
        if not plan:
            raise RuntimeError(f'initial full-training cost capture refused: {plan.reason}')
        initial_compile = compiler_snapshot()
        initial_ms = capture()
        initial_compiler = compiler_delta(initial_compile,compiler_snapshot())

        def forward(function, owner=None):
            with lease.reward(owner), torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                value = function(*data.tensors)
                copied = value.clone()
            del value,copied

        def training_call(function, owner=None):
            lease.acquire_ntp(owner)
            with torch.enable_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                value = lease.track_ntp(function(*data.tensors))
                value.mean().backward()
            del value
            lease.complete_step()

        prepare = lambda: _zero(model,data.tensors)
        roles = {}
        for role, execute in (('reward',forward),('ntp',training_call)):
            native_observation = _event_cost(lambda: execute(native),prepare)
            # Lookup on every call avoids a local owner reference surviving the
            # later physical retirement transaction.
            replay_observation = _event_cost(lambda: execute(cache.entries[data.key].owner,
                                                            cache.entries[data.key].owner),prepare)
            roles[role] = dict(native_ms=native_observation['ms'],replay_ms=replay_observation['ms'],
                native_observation=native_observation,replay_observation=replay_observation,
                scope='forward plus independent byte-cost copy' if role=='reward' else
                      'predictor forward/backward; gradient clearing outside event timing')
        prepare()
        native.scores = None
        # A metadata-only alias represents the same absent recapture capacity.
        # It is never executed, inserted or counted as a demand request.
        alias = ('offline-shared-recapture',)
        cache.describe(alias,data.capacity,data.semantic)
        manager.prepare_inventory()
        plan = manager.preview_exchange({(cache,data.key)},((cache,alias),),completed=True)
        repeat = dict(status='unavailable',reason=plan.reason)
        if plan:
            retire_started = time.perf_counter()
            released = manager.execute_exchange(plan)
            retire_ms = (time.perf_counter()-retire_started)*1000
            repeat.update(retire_ms=retire_ms)
            if released:
                manager.prepare_inventory()
                recheck = manager.preview_exchange((),((cache,data.key),),completed=True)
                if recheck:
                    before = compiler_snapshot()
                    capture_ms = capture()
                    compiler = compiler_delta(before,compiler_snapshot())
                    repeat = dict(status='measured',capture_ms=capture_ms,retire_ms=retire_ms,
                        compiler=compiler,capture_is_steady=not bool(compiler['frame_compile_seconds']))
                else:
                    repeat['reason'] = 'post_release:'+recheck.reason
            else:
                repeat['reason'] = 'physical_release_or_suffix_refusal'
        cache.allocations.pop(alias,None)
        complete = repeat['status']=='measured' and repeat['capture_is_steady']
        row = dict(capacity=list(data.capacity),roles=roles,
            native_ms=roles['ntp']['native_ms'],replay_ms=roles['ntp']['replay_ms'],
            capture_ms=repeat.get('capture_ms',initial_ms),retire_ms=repeat.get('retire_ms'),
            initial_capture_ms=initial_ms,initial_compiler=initial_compiler,repeat_capture=repeat)
        result = dict(status='measured' if complete else 'partial',execution_protocol='reward-first-shared-training-v1',
            **artifact_identity(model),regions=dict(selected=row),
            predictor_captures=cache.captures,units='milliseconds',
            preparation=dict(capacity=list(data.capacity),shared_provider_count=1,
                reward_invocation_rows=data.capacity[0],capture_budget=4,
                borrowed_inputs=sorted(data.borrowed),
                input_surface='Detached real encoder/preparation leaves. Independent CLI inputs use staging; genuine caller producer bindings are retained when provided.',
                reward_copy='One independent byte-cost copy included for both native and replay forward-only timings.',
                capture_scope='Full differentiable forward/backward capture including approved trim, native warmup, staging, instantiation and physical suffix reconciliation.',
                retirement_scope='Complete quiescent dependency/physical release transaction; no estimated retirement timer.'),
            wall_seconds=time.perf_counter()-began)
        if cache.captures>4:
            raise RuntimeError('shared preparation exceeded four-capture budget')
        if output is not None:
            target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
            with target.open('x') as stream:stream.write(json.dumps(result,indent=2)+'\n')
        return result
    finally:
        torch.cuda.synchronize()
        lease.idle()
        for key in tuple(cache.entries):release(key)
        cache.reset();manager.clear_step()
        _zero(model,data.tensors)
        model.train(training)


def _build_parser():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execution-protocol',choices=('separate-predictors','reward-first-shared-training-v1'),default='separate-predictors')
    parser.add_argument('--config', required=True, help='one saved hierarchy model configuration')
    parser.add_argument('--checkpoint', help='optional named-model weights; otherwise use configured seeded initialization')
    parser.add_argument('--output', required=True, help='new frozen cost JSON artifact; never overwritten')
    parser.add_argument('--batch-index', type=int, default=0,
                        help='full batch in the deterministic shuffled training-window order')
    return parser


def _route_anchors(model, config, tokens):
    """Use the production sampling/ceiling/dedup math, without replay or training."""
    from model.objective.routed import sample_emission_actions, ceiling_masks
    from model.runtime.route_dedup import route_layout
    batch, length = tokens.shape
    if config.group_size < 2:
        raise ValueError('offline predictor preparation requires reward trajectories (G >= 2)')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        fine, logits = model.encode_policy_level(0, tokens)
        available = torch.ones(batch, 1, length, dtype=torch.bool, device=tokens.device).expand(
            batch, config.group_size, length)
        expanded = logits.float().expand_as(available)
        actions = sample_emission_actions(model.policy_probability(expanded), torch.rand_like(expanded)) & available
        masks, rejected = ceiling_masks(actions, available, model.emission_ceiling)
        native_layout = getattr(route_layout, '_torchdynamo_orig_callable', route_layout)
        first, compact, metadata = native_layout(masks, config.deduplicate_routes)
    # Match the original detached graph-input surfaces: selected measurement
    # includes predictor backward, not encoder/preparation backward.
    fine = fine.detach().requires_grad_(True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        prepared = tuple(value.detach().requires_grad_(value.requires_grad)
                         for value in model.pooling[0].prepare(fine))
    reward_count, selected_n, reward_n = metadata.cpu().tolist()
    if selected_n == 0 or reward_n == 0 or reward_count == 0:
        raise ValueError('this sampled batch has no selected/reward coarse work; choose another --batch-index')
    remaining = compact[:reward_count]
    reward_rows = remaining // config.group_size
    reward_masks = masks.flatten(0, 1).index_select(0, remaining)
    if config.deduplicate_routes and rejected is not None:
        keep = ~rejected.index_select(0, reward_rows)
        reward_rows, reward_masks = reward_rows[keep], reward_masks[keep]
    count = reward_rows.numel()
    if not count:
        raise ValueError('all sampled reward routes were rejected; choose another --batch-index')
    if config.bucket_reward_rows:
        target = min(1 << (count-1).bit_length(), batch*(config.group_size-1))
        reward_rows = torch.nn.functional.pad(reward_rows, (0, target-count))
        reward_masks = torch.nn.functional.pad(reward_masks, (0, 0, 0, target-count))
    selected_rows = torch.arange(batch, device=tokens.device)
    selected = PredictorInputs(
        capacity=(batch, length, model.coarse_slots(selected_n, length, config.coarse_bucket_size)),
        tensors=(tokens, fine, selected_rows, masks[:, 0], *prepared), identity_rows=True)
    reward = PredictorInputs(
        capacity=(reward_rows.numel(), length,
                  model.coarse_slots(reward_n, length, config.coarse_bucket_size)),
        tensors=tuple(value.detach() for value in (tokens, fine, reward_rows, reward_masks, *prepared)))
    return selected, reward, dict(group_size=config.group_size,
        sampled_counts=actions.sum(-1).cpu().tolist(), deduplicate=config.deduplicate_routes,
        ceiling=model.emission_ceiling,
        rejected_windows=0 if rejected is None else int(rejected.sum()),
        actual_reward_rows=count, padded_reward_rows=reward_rows.numel())


def main(argv=None):
    import hashlib
    import numpy as np
    from experiments.data import open_bytes, training_windows
    from experiments.tools.config import load_config
    from experiments.tools.input_pipeline import PinnedWindowLoader
    from experiments.tools.model_factory import models

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.batch_index < 0:
        parser.error('--batch-index must be nonnegative')
    output = Path(args.output)
    if output.exists():
        raise FileExistsError('refusing to overwrite an existing cost artifact')
    config = load_config(args.config)
    if len(config.layers_per_scale) != 1:
        raise ValueError('exactly one hierarchy model must be configured')
    if args.execution_protocol=='reward-first-shared-training-v1' and config.deduplicate_routes:
        raise ValueError('shared-protocol preparation requires explicit dedup off')
    if config.microbatch_size is not None and config.microbatch_size != config.batch_size:
        raise ValueError('offline preparation preserves the configured full batch; microbatch substitution is not supported')
    if config.cpu_threads is not None:
        torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    name, model = next(iter(models(config, torch.device('cuda')).items()))
    model.train()
    if not model.gates or len(model.gates) != 1:
        raise ValueError('offline predictor preparation requires one emission stage')
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(saved[name])
        del saved
    data = open_bytes(config.data, 'train')
    lengths, excluded = training_windows(config, data)
    valid = ([start for start, length in lengths.items() if length == config.length]
             if lengths is not None else list(range(0, len(data)-config.length+1, config.length)))
    order = np.random.default_rng(config.seed).permutation(valid)
    start = args.batch_index*config.batch_size
    starts = order[start:start+config.batch_size].tolist()
    if len(starts) != config.batch_size:
        raise ValueError('--batch-index must identify a complete configured training batch')
    with PinnedWindowLoader(data, config.batch_size, config.length, 'cuda') as loader:
        tokens = loader.load(starts)
        selected, reward, sampling = _route_anchors(model, config, tokens)
        if args.execution_protocol=='reward-first-shared-training-v1':
            del reward
            result=prepare_shared_costs(model,selected)
        else:
            result=prepare_costs(model,selected=selected,reward=reward)
        loader.mark_consumed()
    result.update(model=name, config=vars(config), sampling=sampling,
        data=dict(split='train', source_byte_offsets=starts, excluded_all_nul_windows=len(excluded)),
        config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest())
    if args.checkpoint:
        digest = hashlib.sha256()
        with Path(args.checkpoint).open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        result['checkpoint_sha256'] = digest.hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(status=result['status'], output=str(output),
        captures=result.get('predictor_captures_after', result.get('predictor_captures')))), flush=True)
    if result['status'] != 'measured':
        raise SystemExit('Partial preparation artifact is not accepted for economic training; see recorded reason.')


if __name__ == '__main__':
    main()
