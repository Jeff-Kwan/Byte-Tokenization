"""One setup collector for compilation, native capture and allocator memory.

No model imports. Compiler timers are inclusive/nested, not additive. Native
capture recording excludes warmup and graph instantiation. Optional cache-release
snapshots are diagnostics, scoped to setup; normal timing installs no allocator
wrappers and never snapshots allocator blocks.
"""
from contextlib import contextmanager
import sys
import time
import torch
from cuda_runtime import memory_metrics
from cuda_runtime.accounting import private_pool_reserved


def compiler_snapshot():
    module=sys.modules.get('torch._dynamo.utils')
    if module is None:return dict(timers={},counters={})
    return dict(timers={k:tuple(v) for k,v in module.compilation_time_metrics.items()},
                counters={k:dict(module.counters.get(k,{})) for k in ('stats','inductor','aot_autograd')})


def compiler_delta(before,after):
    timers={}
    for key,values in after['timers'].items():
        samples=values[len(before['timers'].get(key,())):]
        if samples:timers[key]=dict(calls=len(samples),seconds=sum(samples))
    counters={name:{key:value-before['counters'].get(name,{}).get(key,0)
                    for key,value in values.items() if value!=before['counters'].get(name,{}).get(key,0)}
              for name,values in after['counters'].items()}
    return dict(frame_compile_seconds=timers.get('_compile.compile_inner',{}).get('seconds',0.),
                timers=timers,counters=counters,
                interpretation='Inclusive compiler timers; do not sum nested timers or add them to capture/setup time. Frame compile time is the installed _compile.compile_inner timer, not all backend work.')


class SetupMeasurements:
    def __init__(self,device,*,started_at=None,memory_details=False):
        self.device=device;self.started_at=started_at;self.memory_details=memory_details
        self.active=False;self.report=None;self.stages={};self.stack=[]
        self.events=[];self.handles=[];self.capturing={};self.capture_count=0;self.capture_seconds=0.
        self.original_empty=None;self.ready_seconds=None;self.ready_step=None

    def memory(self):
        return dict(allocated_bytes=torch.cuda.memory_allocated(self.device),
                    reserved_bytes=torch.cuda.memory_reserved(self.device))

    def event(self,name):
        if not self.memory_details:return
        row=dict(event=name,region='/'.join(self.stack),**self.memory())
        if not self.capturing:
            groups={}
            for segment in torch.cuda.memory_snapshot(include_traces=False):
                if segment['device']!=self.device_index:continue
                group='ordinary' if tuple(segment['segment_pool_id'])==(0,0) else 'private'
                value=groups.setdefault(group,dict(reserved_bytes=0,allocated_bytes=0,inactive_bytes=0))
                value['reserved_bytes']+=segment['total_size'];value['allocated_bytes']+=segment['allocated_size']
                value['inactive_bytes']+=sum(b['size'] for b in segment['blocks'] if b['state']=='inactive')
            row['pools']=groups
        self.events.append(row)

    def start(self):
        if self.active or self.report is not None:return
        self.started_at=time.perf_counter() if self.started_at is None else self.started_at
        self.active=True;self.compile_before=compiler_snapshot()
        self.device_index=self.device.index if self.device.index is not None else torch.cuda.current_device()
        memory_metrics.reset_peak_memory_stats(self.device)
        def begin(graph):
            # Capture is live here: only CPU bookkeeping, no CUDA work.
            self.capturing[id(graph)]=time.perf_counter()
        def end(graph):
            began=self.capturing.pop(id(graph),None)
            if began is not None:self.capture_seconds+=time.perf_counter()-began;self.capture_count+=1
            self.event('native_capture.end')
        self.handles.append(torch.cuda.graphs.register_graph_capture_start_hook(begin))
        try:self.handles.append(torch.cuda.graphs.register_graph_capture_end_hook(end))
        except Exception:
            self.close();raise
        if self.memory_details:
            original=torch.cuda.empty_cache;self.original_empty=original
            def empty():
                if self.active:self.event('empty_cache.before')
                original()
                if self.active:self.event('empty_cache.after')
            torch.cuda.empty_cache=empty

    @contextmanager
    def stage(self,name):
        self.stack.append(name);before=self.memory();began=time.perf_counter()
        try:yield
        finally:
            row=self.stages.setdefault(name,dict(calls=0,host_seconds=0.,peak_allocated_bytes=0,peak_reserved_bytes=0))
            row['calls']+=1;row['host_seconds']+=time.perf_counter()-began
            row['before']=before;row['after']=self.memory()
            row['peak_allocated_bytes']=max(row['peak_allocated_bytes'],memory_metrics.max_memory_allocated(self.device))
            row['peak_reserved_bytes']=max(row['peak_reserved_bytes'],memory_metrics.max_memory_reserved(self.device))
            self.stack.pop()

    def ready(self,step):
        if self.ready_seconds is None:
            torch.cuda.synchronize(self.device)
            self.ready_seconds=time.perf_counter()-self.started_at;self.ready_step=step

    def finish(self,warmup_started,warmup_steps):
        ended=time.perf_counter()
        self.report=dict(total_seconds=ended-self.started_at,
            pre_warmup_seconds=warmup_started-self.started_at,warmup_seconds=ended-warmup_started,
            replay_ready_seconds=self.ready_seconds,replay_ready_step=self.ready_step,
            warmup_steps=warmup_steps,compiler=compiler_delta(self.compile_before,compiler_snapshot()),
            native_capture_count=self.capture_count,native_capture_record_seconds=self.capture_seconds,
            peak_allocated_bytes=memory_metrics.max_memory_allocated(self.device),
            peak_reserved_bytes=memory_metrics.max_memory_reserved(self.device),**self.memory(),
            private_graph_reserved_bytes=sum(private_pool_reserved(self.device).values()),
            stages=self.stages,events=self.events,
            interpretation='Setup ends after requested warmup; replay readiness is caller-defined. Stages are inclusive host times and cumulative device peaks, not exclusive/additive component costs. Native count includes temporary captures, not just resident replay entries.')
        self.close();return self.report

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        if self.original_empty is not None:
            torch.cuda.empty_cache=self.original_empty;self.original_empty=None
        self.active=False
