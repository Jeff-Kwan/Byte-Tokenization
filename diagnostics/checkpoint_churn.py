"""Measure learned-checkpoint replay churn through the production runtime.

Direct invocation only: python -m diagnostics.checkpoint_churn --help.
Saved model/config settings, real training data, and full LR0 AdamW steps.
Clean main timing, optional separate tracing, then a clean final timing window.
No model construction, instrumentation or checks run on import.
"""
from __future__ import annotations

import time
PROCESS_STARTED = time.perf_counter()

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from experiments.data import open_bytes, training_windows
from experiments.tools.config import load_config
from experiments.tools.input_pipeline import PinnedWindowLoader
from experiments.tools.model_factory import models
from experiments.tools.optimizer import make_training_optimizer, optimizer_step
from experiments.tools.training_telemetry import TrainingTelemetry
from model.runtime.execution import TrainingExecution
from profiling.training import TrainingProfiler


ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def oom_in_chain(error):
    seen = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, torch.OutOfMemoryError):
            return True
        seen.add(id(error))
        error = error.__cause__ or error.__context__
    return False


def write_location(path):
    path = Path(path).resolve()
    if not any(path.is_relative_to(ROOT / name) for name in ('tmp', 'runs')):
        raise ValueError('diagnostic artifacts must stay within repository tmp/ or runs/')
    return path


def rng_signature():
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all()
    return dict(cpu=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                cuda=[hashlib.sha256(state.numpy().tobytes()).hexdigest() for state in cuda])


def restore_rng(seed, path=None):
    """Restore a shared initial state AFTER all model/runtime construction."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if path is not None:
        path = write_location(path)
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True)
            torch.set_rng_state(saved['cpu'])
            torch.cuda.set_rng_state_all(saved['cuda'])
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all()), path)
    return rng_signature()


def source_identity():
    paths = [path for folder in ('model', 'cuda_runtime')
             for path in (ROOT / folder).rglob('*.py') if not any(p.startswith('.') for p in path.parts)]
    paths.extend(ROOT / folder for folder in (
        'profiling/training.py', 'profiling/setup.py', 'profiling/metrics.py',
        'experiments/tools/config.py', 'experiments/tools/model_factory.py',
        'experiments/tools/optimizer.py', 'experiments/tools/input_pipeline.py',
        'experiments/tools/training_telemetry.py', 'experiments/data.py'))
    paths.append(Path(__file__))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(set(paths))}


class StepTelemetry(TrainingTelemetry):
    """Hash only host metadata already transferred by the real routing path."""

    def __init__(self, path, *, model_name):
        super().__init__(path, model_name=model_name)
        self.records = []
        self.current = None

    def begin_step(self, step, starts, phase):
        context = [dict(batch_row=i, source_byte_offset=int(start)) for i, start in enumerate(starts)]
        super().begin(step, context)
        self.current = dict(step=step, phase=phase,
                            source_byte_offsets=[int(start) for start in starts],
                            routes=[], served_capacities=[])

    def observe(self, level, counts, eligible, first, rejected, ceiling):
        super().observe(level, counts, eligible, first, rejected, ceiling)
        self.current['routes'].append(dict(level=level, counts=counts, eligible=eligible,
                                           representatives=first, rejected=rejected))

    def capacity(self, region, rows, slots):
        super().capacity(region, rows, slots)
        self.current['served_capacities'].append(dict(region=region, rows=int(rows), slots=int(slots)))

    def finish_step(self, host_seconds):
        row = self.current
        row['host_callable_seconds'] = host_seconds
        row['input_signature'] = signature(row['source_byte_offsets'])
        row['routing_metadata_signature'] = signature(row['routes'])
        # This is aggregate metadata identity, not a hash of every sampled mask.
        self.records.append(row)
        self.current = None

    def trace_summary(self, start, stop):
        rows = [row for row in self.records if start < row['step'] <= stop]
        capacities = {}
        for row in rows:
            for value in row['served_capacities']:
                region = value['region']
                target = capacities.setdefault(region, dict(calls=0, rows=0, token_slots=0,
                                                            max_rows=0, max_slots=0))
                target['calls'] += 1
                target['rows'] += value['rows']
                target['token_slots'] += value['rows'] * value['slots']
                target['max_rows'] = max(target['max_rows'], value['rows'])
                target['max_slots'] = max(target['max_slots'], value['slots'])
        return dict(start_step_exclusive=start, stop_step_inclusive=stop, steps=len(rows),
                    input_signature=signature([row['input_signature'] for row in rows]),
                    routing_metadata_signature=signature([row['routing_metadata_signature'] for row in rows]),
                    served_capacities=capacities,
                    host_callable_seconds=sum(row['host_callable_seconds'] for row in rows),
                    timing_scope='Host callable submission interval; final GPU drain is in TrainingProfiler wall time.')


def window_metrics(measurement):
    """Reduce existing host counters; no timing, device reads or policy changes."""
    before, after = measurement['state_before'], measurement['state_after']
    steps = measurement['steps']
    p0, p1 = before['policy'], after['policy']
    region_stats = {}
    for name, row in after['replay'].items():
        if not isinstance(row, dict) or 'captures' not in row:
            continue
        old = before['replay'].get(name) or {}
        region_stats[name] = {key: row.get(key, 0) - old.get(key, 0)
            for key in ('calls', 'replays', 'hits', 'compatible_hits', 'captures', 'evictions', 'capture_ms')}
        region_stats[name]['resident_shapes'] = row.get('shapes')
    reasons = {}
    for sign, policy in ((-1, p0), (1, p1)):
        for row in policy.get('native_reasons', ()):
            metadata = {k: v for k, v in row.items() if k != 'calls'}
            key = json.dumps(metadata, sort_keys=True)
            item = reasons.setdefault(key, dict(metadata, calls=0))
            item['calls'] += sign * row['calls']
    counters = {key: value-p0.get('counts', {}).get(key, 0)
                for key, value in p1.get('counts', {}).items()}
    decisions = {key: value-p0.get('policy', {}).get(key, 0)
                 for key, value in p1.get('policy', {}).items()}
    return dict(steps=steps, mean_ms=measurement['wall_ms_per_step'],
        median_ms=measurement['stream']['median_ms'], p95_ms=measurement['stream']['p95_ms'],
        gpu_utilization=measurement['gpu_utilization'],
        peak_allocated_GiB=measurement['peak_allocated_bytes']/2**30,
        peak_reserved_GiB=measurement['peak_reserved_bytes']/2**30,
        regions=region_stats, counters=counters, decisions=decisions,
        native_calls={key: value-p0.get('native_fallbacks', {}).get(key, 0)
                      for key, value in p1.get('native_fallbacks', {}).items()},
        scheduler_cpu_ms_per_step=(p1['control_thread_cpu_seconds']-p0['control_thread_cpu_seconds'])*1000/steps,
        scheduler_wall_ms_per_step=(p1['control_wall_seconds']-p0['control_wall_seconds'])*1000/steps,
        native_reasons=[row for row in reasons.values() if row['calls']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--costs', required=True, help='Frozen native/replay/capture cost anchors; no online calibration')
    parser.add_argument('--separate-predictors', action='store_true',
                        help='Diagnostic reference: separate NTP/reward caches, preserving B/T/G and dedup')
    parser.add_argument('--output', required=True)
    parser.add_argument('--rng-state', help='Shared initial CPU/CUDA RNG file under tmp/ or runs/; create once, then restore')
    parser.add_argument('--warmup', type=int, default=200)
    parser.add_argument('--steps', type=int, default=800)
    parser.add_argument('--trace-steps', type=int, default=0,
                        help='Separate diagnostic trace after the main measurement; excluded from clean timing')
    parser.add_argument('--final-steps', type=int, default=200, help='Clean timing after detailed trace on the same runtime')
    parser.add_argument('--scheduler-horizon', type=int, required=True, help='Declared execution horizon; must cover warmup, measurement, trace and final timing')
    parser.add_argument('--late-steps', type=int, default=200)
    args = parser.parse_args()
    if args.warmup < 0 or args.steps < 1 or args.trace_steps < 0 or not 1 <= args.late_steps <= args.steps:
        parser.error('warmup/trace must be nonnegative; measured/late steps must be positive and late <= measured')
    total_steps = args.warmup + args.steps + args.trace_steps + args.final_steps
    horizon = args.scheduler_horizon
    if args.final_steps < 0 or horizon <= total_steps:
        parser.error('scheduler horizon must extend beyond ALL diagnostic windows')
    config = load_config(args.config)
    if len(config.layers_per_scale) != 1:
        raise ValueError('exactly one saved model configuration is required')
    if config.microbatch_size is not None and config.microbatch_size != config.batch_size:
        raise ValueError('this focused harness requires the checkpoint full-batch execution setting')
    config.replay_costs = str(Path(args.costs).resolve())
    config.replay_horizon = horizon
    output = write_location(args.output)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(arguments=vars(args), config=vars(config), status='starting',
        config_sha256=file_hash(args.config), checkpoint_sha256=file_hash(args.checkpoint),
        sources=source_identity(),
        controls='Fresh process/cache/AdamW state; exact checkpoint/config B/T/G, routing, dedup and ceiling. BF16, LR0 full forward/backward/optimizer. Real filtered training windows, deterministic shuffled inputs. No workload reduction or recovery after OOM.')
    observer = None
    losses = []
    snapshots = []
    step_number = 0
    try:
        report.update(frozen_costs=json.loads(Path(args.costs).read_text()),
                      frozen_costs_sha256=file_hash(args.costs))
        with ExitStack() as resources:
            meter = resources.enter_context(TrainingProfiler('cuda', started_at=PROCESS_STARTED))
            if config.cpu_threads is not None:
                torch.set_num_threads(config.cpu_threads)
            torch.manual_seed(config.seed)
            with meter.region('model_setup'):
                name, model = next(iter(models(config, torch.device('cuda')).items()))
                saved = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
                model.load_state_dict(saved[name])
                del saved
                model.train()
            initial = {key: value.detach().cpu().clone() for key, value in model.named_parameters()}
            report.update(model=name, parameters=sum(p.numel() for p in model.parameters()),
                          gpu=torch.cuda.get_device_name(), torch=torch.__version__)
            with meter.region('data_setup'):
                data = open_bytes(config.data, 'train')
                lengths, excluded = training_windows(config, data)
                valid = ([start for start, length in lengths.items() if length == config.length]
                         if lengths is not None else list(range(0, len(data)-config.length+1, config.length)))
                if len(valid) < config.batch_size:
                    raise ValueError('not enough complete training windows for the requested batch')
                order = np.random.default_rng(config.seed).permutation(valid)
                batches = len(order) // config.batch_size
                report['data'] = dict(split='train', eligible_complete_windows=len(valid),
                                      excluded_all_nul_windows=len(excluded),
                                      window_order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                                      repeats_after_batches=batches)
            loader = resources.enter_context(PinnedWindowLoader(data, config.batch_size, config.length, 'cuda'))
            with meter.region('runtime_setup'):
                optimizer = make_training_optimizer(model, config, lr=0.)
                execution = TrainingExecution(model, optimizer, config,
                    shared_downstream=False if args.separate_predictors else None)
                resources.callback(execution.close)
            graph = execution.backbone
            if graph is None:
                raise ValueError('checkpoint churn requires configured hierarchy replay')
            policy_runtime = graph.allocation
            observer = StepTelemetry(output/'ceiling_events.jsonl', model_name=name)
            model.training_observer = observer
            resources.callback(observer.flush)
            initial_rng = restore_rng(config.seed, args.rng_state)
            report['initial_rng_signature'] = initial_rng
            measured_end = args.warmup + args.steps
            snapshot_steps = {args.warmup, measured_end-args.late_steps, measured_end}

            def state():
                value = dict(step=step_number, replay=graph.stats(), telemetry=observer.summary(),
                             policy=policy_runtime.stats() if callable(getattr(policy_runtime, 'stats', None)) else None,
                             rng_signature=rng_signature())
                snapshots.append(value)
                return value

            def step():
                nonlocal step_number
                began = time.perf_counter()
                offset = (step_number % batches) * config.batch_size
                step_number += 1
                starts = order[offset:offset+config.batch_size].tolist()
                observer.begin_step(step_number, starts, meter.phase)
                with meter.region('input'):
                    tokens = loader.load(starts)
                if execution.static_step is None:
                    optimizer.zero_grad(set_to_none=True)
                with meter.region('forward'), torch.autocast('cuda', dtype=torch.bfloat16):
                    result = execution(tokens)
                if not execution.full_step:
                    with meter.region('backward'):
                        result['loss'].backward()
                    with meter.region('optimizer'):
                        optimizer_step(model, optimizer, config.max_grad_norm)
                loss = result['byte_loss'].detach().clone()
                losses.append(loss)
                del result
                execution.finish_step()
                loader.mark_consumed()
                observer.finish_step(time.perf_counter()-began)
                if step_number in snapshot_steps or step_number % 1000 == 0:
                    # CPU metadata only. GPU RNG/state snapshots remain at the
                    # profiler's existing synchronized before/after boundaries.
                    snapshots.append(dict(step=step_number, replay=graph.stats(), telemetry=observer.summary(),
                        policy=policy_runtime.stats() if callable(getattr(policy_runtime, 'stats', None)) else None))
                if step_number == 1 or step_number % 100 == 0:
                    print(json.dumps(dict(step=step_number, phase=meter.phase)), flush=True)
                return loss

            def ready():
                return bool(graph.residency.execution) and all(
                    value[0] == 'replay' for value in graph.residency.execution.values())

            measurement, last = meter.measure(step, warmup=args.warmup, steps=args.steps,
                trace_steps=args.trace_steps, trace_path=output/'trace.json' if args.trace_steps else None,
                utilization=True, ready=ready, state=state)
            if args.final_steps:
                final_measurement, last = meter.measure(step, warmup=0, steps=args.final_steps, utilization=True, state=state)
                report['final_measurement'] = final_measurement
            report['scheduler_horizon'] = horizon
            report['windows'] = {'main': window_metrics(measurement)}
            if args.final_steps:
                report['windows']['final'] = window_metrics(final_measurement)
            report.update(measurement=measurement, mean_ms=measurement['wall_ms_per_step'],
                median_ms=measurement['stream']['median_ms'], p95_ms=measurement['stream']['p95_ms'],
                gpu_utilization=measurement['gpu_utilization'],
                peak_allocated_GiB=measurement['peak_allocated_bytes']/2**30,
                peak_reserved_GiB=measurement['peak_reserved_bytes']/2**30,
                startup=observer.trace_summary(0, args.warmup),
                measured=observer.trace_summary(args.warmup, measured_end),
                late=observer.trace_summary(measured_end-args.late_steps, measured_end),
                blocks_1k=[observer.trace_summary(start, min(start+1000, measured_end))
                           for start in range(0, measured_end, 1000)],
                snapshots=snapshots, final_rng_signature=rng_signature(),
                measured_end_rng_signature=next(value['rng_signature'] for value in snapshots
                    if value['step'] == measured_end and 'rng_signature' in value),
                nll=torch.stack(losses).float().cpu().tolist(),
                telemetry=observer.summary())
            if not bool(torch.isfinite(last)):
                raise RuntimeError('nonfinite final byte NLL')
            if not all(torch.equal(initial[key], value.detach().cpu()) for key, value in model.named_parameters()):
                raise RuntimeError('LR0 comparison changed checkpoint weights')
            report.update(status='passed', weights_unchanged=True)
    except Exception as error:
        report.update(status='oom' if oom_in_chain(error) else 'error',
                      error=repr(error), traceback=traceback.format_exc(), failed_step=step_number)
        print(traceback.format_exc(), flush=True)
    finally:
        if observer is not None:
            with (output/'steps.jsonl').open('w') as stream:
                stream.writelines(json.dumps(row)+'\n' for row in observer.records)
            report['completed_host_step_records'] = len(observer.records)
        if report.get('windows'):
            (output/'native-reasons.json').write_text(json.dumps({name: row['native_reasons'] for name, row in report['windows'].items()}, indent=2)+'\n')
        report['outer_wall_seconds'] = time.perf_counter()-PROCESS_STARTED
        report['timing_scope'] = ('TrainingProfiler measured wall includes all warm-cache native, capture, fallback, '
            'retirement and input costs during its interval plus final GPU drain. Optional component trace '
            'follows clean measurement. Scalar NLL clones and host route-signature bookkeeping are common '
            'diagnostic overhead; only existing route metadata is transferred. Startup and component timers overlap.')
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({key: report[key] for key in ('status', 'model', 'mean_ms', 'p95_ms',
        'gpu_utilization', 'peak_reserved_GiB', 'failed_step', 'error') if key in report}), flush=True)
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
