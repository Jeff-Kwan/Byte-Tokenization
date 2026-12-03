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
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

from cuda_runtime import memory_metrics
from profiling.metrics import CallProxy, NvmlSampler, statistics_ms, window_average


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
    def __init__(self, device='cuda'):
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('training runtime/VRAM profiling requires a CUDA device')
        self._records = None

    def region(self, name):
        """No-op in clean timing; inclusive timing/memory in the diagnostic pass."""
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

    def measure(self, step, *, warmup=20, steps=100, trace_steps=0,
                trace_path=None, utilization=False):
        """Run real steps, returning (JSON-compatible measurements, last metrics).

        Diagnostic steps ALSO advance model/optimizer/RNG state; they are outside
        the clean timing window. No prewarming, compilation or fitting is hidden.
        """
        if warmup < 0 or steps < 1 or trace_steps < 0:
            raise ValueError('warmup/trace_steps must be nonnegative and steps positive')
        if trace_path is not None and not trace_steps:
            raise ValueError('trace_path requires trace_steps > 0')
        with torch.cuda.device(self.device):
            last = None
            began = time.perf_counter()
            for _ in range(warmup):
                last = None
                last = step()
            torch.cuda.synchronize(self.device)
            warmup_seconds = time.perf_counter() - began
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(steps)]
            sampler = None
            sampler_error = None
            if utilization:
                try:
                    # CUDA device ordinals can be remapped by CUDA_VISIBLE_DEVICES.
                    sampler = NvmlSampler(uuid=torch.cuda.get_device_properties(self.device).uuid)
                    sampler.start()
                except Exception as error:
                    sampler_error = repr(error)
                    if sampler is not None:
                        sampler.close()
                    sampler = None
            try:
                memory_metrics.reset_peak_memory_stats(self.device)
                began = time.perf_counter()
                for start, end in events:
                    last = None
                    start.record()
                    last = step()
                    end.record()
                torch.cuda.synchronize(self.device)
                ended = time.perf_counter()
                allocated = memory_metrics.max_memory_allocated(self.device)
                reserved = memory_metrics.max_memory_reserved(self.device)
            finally:
                if sampler is not None:
                    sampler.close()
            report = dict(steps=steps, warmup_steps=warmup, trace_steps=trace_steps,
                          warmup_seconds=warmup_seconds, wall_ms_per_step=(ended-began)*1000/steps,
                          stream=statistics_ms([start.elapsed_time(end) for start, end in events]),
                          peak_allocated_bytes=allocated, peak_reserved_bytes=reserved,
                          gpu_utilization=window_average(sampler.samples, began, ended) if sampler else None,
                          gpu_utilization_error=sampler.error if sampler else sampler_error,
                          components={})
            if trace_steps:
                self._records = []
                try:
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        profile_memory=True) as prof:
                        for _ in range(trace_steps):
                            last = None
                            with self.region('step'):
                                last = step()
                        torch.cuda.synchronize(self.device)
                    with TemporaryDirectory(prefix='training-profile-') as temporary:
                        path = Path(trace_path) if trace_path is not None else Path(temporary)/'trace.json'
                        prof.export_chrome_trace(str(path))
                        trace = json.loads(path.read_text())
                    report['components'] = component_report(
                        trace, self._records, trace_steps, torch.cuda.current_device())
                    report['component_measurement'] = (
                        'Separate diagnostic pass; inclusive current-stream times and device-wide '
                        'allocator peaks during submission. Nested ranges overlap; do not sum them. '
                        'Replay-owned static storage is resident, not a new allocation each call.')
                finally:
                    self._records = None
            return report, last
