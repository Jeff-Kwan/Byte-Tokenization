"""Model-independent measurement of the actual training callable.

Usage::

    meter = TrainingProfiler('cuda')
    def step():
        optimizer.zero_grad(set_to_none=True)
        with meter.region('forward'):
            loss = model(batch)
        with meter.region('backward'):
            loss.backward()
        with meter.region('optimizer'):
            optimizer.step()
        return loss.detach()
    report, last = meter.measure(step, warmup=20, steps=100, trace_steps=3)

The callable owns inputs, autocast, optimizer and replay boundaries. It must finish
one complete step and return only detached reporting values. Named regions wrap
execution boundaries, not module hooks: they also work around compiled/replayed
callables. A whole-step graph is opaque unless its own annotations expose more.

Clean wall/stream timing precedes a separate, optional diagnostic trace. Component
times and allocator memory are inclusive and NOT additive for nested regions.
Component peaks describe device-wide allocator liveness during range submission,
including already-resident weights, activations and graph pools; allocated/freed
bytes describe activity in that range, not exclusive ownership. No component resets
allocator peaks or synchronizes. Other CUDA streams/processes require separate
interpretation; stream elapsed times measure the caller's current stream.
"""
from contextlib import contextmanager, nullcontext
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from cuda_runtime import memory_metrics
from diagnostics.metrics import CallProxy, NvmlSampler, statistics_ms, window_average
from diagnostics.setup import SetupMeasurements, compiler_snapshot, compiler_delta
from cuda_runtime.accounting import private_pool_reserved


_PREFIX = 'training_component/'


def component_report(trace, records, steps, device_index):
    """Reduce public Chrome-trace allocation events, without private profiler APIs."""
    spans = {event['name']: event for event in trace['traceEvents']
             if event.get('ph') == 'X' and event.get('cat') == 'user_annotation'
             and event.get('name', '').startswith(_PREFIX)}
    allocations = sorted((event for event in trace['traceEvents']
                          if event.get('name') == '[memory]'
                          and event.get('args', {}).get('Device Type') == 1
                          and event['args'].get('Device Id') == device_index),
                         key=lambda event: event['ts'])
    from bisect import bisect_left, bisect_right
    timestamps = [event['ts'] for event in allocations]
    grouped = {}
    for record in records:
        span = spans.get(record['key'])
        if span is None:
            raise RuntimeError(f"profiler omitted component range {record['key']}")
        left = bisect_left(timestamps, span['ts'])
        right = bisect_right(timestamps, span['ts'] + span['dur'])
        activity = [event['args'] for event in allocations[left:right]]
        row = grouped.setdefault(record['name'], dict(
            calls=0, cpu_ms=0., stream_ms=0., allocated_bytes=0, freed_bytes=0,
            net_allocated_bytes=0, peak_live_allocated_bytes=0, peak_reserved_bytes=0))
        row['calls'] += 1
        row['cpu_ms'] += span['dur'] / 1000
        row['stream_ms'] += record['start'].elapsed_time(record['end'])
        row['allocated_bytes'] += sum(max(0, item['Bytes']) for item in activity)
        row['freed_bytes'] += sum(max(0, -item['Bytes']) for item in activity)
        row['net_allocated_bytes'] += record['after'][0] - record['before'][0]
        row['peak_live_allocated_bytes'] = max(
            row['peak_live_allocated_bytes'], record['before'][0], record['after'][0],
            max((item['Total Allocated'] for item in activity), default=0))
        row['peak_reserved_bytes'] = max(
            row['peak_reserved_bytes'], record['before'][1], record['after'][1],
            max((item['Total Reserved'] for item in activity), default=0))
    for row in grouped.values():
        for key in ('cpu_ms', 'stream_ms', 'allocated_bytes', 'freed_bytes', 'net_allocated_bytes'):
            row[key + '_per_step'] = row.pop(key) / steps
        row['stream_ms_per_call'] = row['stream_ms_per_step'] * steps / row['calls']
    return grouped


class TrainingProfiler:
    def __init__(self, device='cuda', *, started_at=None, setup_memory=False):
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('training runtime/VRAM profiling requires a CUDA device')
        self._records = None
        self.phase = 'idle'
        self.setup = SetupMeasurements(self.device,started_at=started_at,memory_details=setup_memory)

    def __enter__(self):
        self.setup.start();self.phase='setup';return self

    def __exit__(self,*args):
        self.setup.close();self.phase='idle'

    def region(self, name):
        """Setup accounting, no-op clean timing, or diagnostic timing/memory."""
        if self.setup.active:return self.setup.stage(name)
        return nullcontext() if self._records is None else self._region(name)

    @contextmanager
    def _region(self, name):
        record = dict(name=name, key=f'{_PREFIX}{len(self._records)}/{name}')
        self._records.append(record)
        record['start'] = torch.cuda.Event(enable_timing=True)
        record['end'] = torch.cuda.Event(enable_timing=True)
        record['before'] = self._memory()
        with torch.profiler.record_function(record['key']):
            record['start'].record()
            try:
                yield
            finally:
                record['end'].record()
                record['after'] = self._memory()

    def wrap(self, value, name):
        """Wrap an execution callable while preserving mutable adapter state."""
        def call(*args, **kwargs):
            with self.region(name):
                return value(*args, **kwargs)
        return CallProxy(value, call)

    def _memory(self):
        return (torch.cuda.memory_allocated(self.device),
                torch.cuda.memory_reserved(self.device))

    def measure(self, step, *, warmup=None, steps=100, trace_steps=0,
                trace_path=None, utilization=False, ready=None, state=None):
        """One setup, clean timing/VRAM, then optional tracing on the same step.

        Enter the profiler before model/data construction to include all setup.
        Without a context it starts just before warmup. A subsequent call defaults
        to zero warmup and reuses the already prepared callable. ``ready`` is an
        optional CPU-only predicate evaluated after each setup step. ``state``
        returns detached CPU metadata (for example replay counters).
        """
        warmup=(20 if self.setup.report is None else 0) if warmup is None else warmup
        if warmup < 0 or steps < 1 or trace_steps < 0:
            raise ValueError('warmup/trace_steps must be nonnegative and steps positive')
        if trace_path is not None and not trace_steps:
            raise ValueError('trace_path requires trace_steps > 0')
        last=None;sampler=None;sampler_error=None
        with torch.cuda.device(self.device):
            try:
                self.setup.start();self.phase='setup'
                began=time.perf_counter()
                for index in range(warmup):
                    last=None;last=step()
                    if ready is not None and ready():self.setup.ready(index+1)
                torch.cuda.synchronize(self.device)
                warmup_seconds=time.perf_counter()-began
                if self.setup.report is None:self.setup.finish(began,warmup)
                self.phase='idle'
                state_before=copy.deepcopy(state()) if state else None
                compilation_before=compiler_snapshot()
                events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
                if utilization:
                    try:
                        sampler=NvmlSampler(uuid=torch.cuda.get_device_properties(self.device).uuid);sampler.start()
                    except Exception as error:
                        sampler_error=repr(error)
                        if sampler is not None:sampler.close()
                        sampler=None
                memory_metrics.reset_peak_memory_stats(self.device)
                self.phase='measure';began=time.perf_counter()
                for start,end in events:
                    last=None;start.record();last=step();end.record()
                torch.cuda.synchronize(self.device);ended=time.perf_counter()
                allocated=memory_metrics.max_memory_allocated(self.device)
                reserved=memory_metrics.max_memory_reserved(self.device)
                self.phase='idle'
                samples=sampler.samples if sampler else None
                utilization_error=sampler.error if sampler else sampler_error
                if sampler is not None:sampler.close();sampler=None
                report=dict(steps=steps,warmup_steps=warmup,trace_steps=trace_steps,
                    setup=self.setup.report,warmup_seconds=warmup_seconds,
                    wall_ms_per_step=(ended-began)*1000/steps,
                    stream=statistics_ms([start.elapsed_time(end) for start,end in events]),
                    peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,
                    resident_allocated_bytes=torch.cuda.memory_allocated(self.device),
                    resident_reserved_bytes=torch.cuda.memory_reserved(self.device),
                    private_graph_reserved_bytes=sum(private_pool_reserved(self.device).values()),
                    compiler_during_measurement=compiler_delta(compilation_before,compiler_snapshot()),
                    state_before=state_before,state_after=copy.deepcopy(state()) if state else None,
                    gpu_utilization=window_average(samples,began,ended) if samples else None,
                    gpu_utilization_error=utilization_error,components={})
                if trace_steps:
                    traced,last=self.trace(step,steps=trace_steps,path=trace_path)
                    report['components']=traced['components']
                    report['compiler_during_trace']=traced['compiler']
                    report['state_after_trace']=copy.deepcopy(state()) if state else None
                    report['component_measurement']='Separate diagnostic pass on the same prepared callable; inclusive stream times and device-wide allocator peaks. Nested ranges overlap; do not sum them. Replay storage is resident, not newly allocated each call.'
                return report,last
            finally:
                if sampler is not None:sampler.close()
                self.setup.close();self.phase='idle'

    def trace(self,step,*,steps=3,path=None):
        """Trace more components on the same live model, without setup/warmup."""
        if steps < 1:raise ValueError('trace steps must be positive')
        if self.setup.active:raise RuntimeError('complete setup with measure() before tracing')
        compilation_before=compiler_snapshot()
        self._records=[];self.phase='trace';last=None
        try:
            with torch.cuda.device(self.device),torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],
                    profile_memory=True) as prof:
                for _ in range(steps):
                    last=None
                    with self.region('step'):last=step()
                torch.cuda.synchronize(self.device)
            with TemporaryDirectory(prefix='training-profile-') as temporary:
                target=Path(path) if path is not None else Path(temporary)/'trace.json'
                prof.export_chrome_trace(str(target));trace=json.loads(target.read_text())
            return dict(steps=steps,components=component_report(trace,self._records,steps,self.device.index if self.device.index is not None else torch.cuda.current_device()),
                        compiler=compiler_delta(compilation_before,compiler_snapshot())),last
        finally:self._records=None;self.phase='idle'
