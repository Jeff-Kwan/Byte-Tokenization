"""End-to-end PG19 step benchmark with continuous, windowed GPU utilization.

CUDA events are queued without per-step waits. Their intervals include stream
idle gaps and are not kernel-busy time. Wall throughput is the primary timing.
Run each arm in a fresh process; keep the allocator and replay pools warm.
"""
import argparse
from contextlib import nullcontext
import ctypes
import ctypes.util
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import threading
import time

import numpy as np
import torch

from experiments import backbone_graph
from experiments.experiment import (Metrics, book_windows, cosine_lr, make_optimizer,
                                    models, open_bytes, save_weights,
                                    set_learning_rate, training_batches, windows)


def window_average(samples, start, end, key='gpu'):
    """Time-weighted nearest-sample estimate over exactly [start, end]."""
    ordered = sorted((r for r in samples if start <= r['time'] <= end), key=lambda r:r['time'])
    if not ordered or end <= start:
        return None
    edges = [start] + [(a['time']+b['time'])/2 for a,b in zip(ordered,ordered[1:])] + [end]
    return sum(r[key]*(right-left) for r,left,right in zip(ordered,edges,edges[1:]))/(end-start)


class NvmlSampler:
    """Read NVML counters on a host thread; never submits CUDA work."""
    class Utilization(ctypes.Structure):
        _fields_ = [('gpu',ctypes.c_uint),('memory',ctypes.c_uint)]

    def __init__(self, index=0, interval=.05):
        path = ctypes.util.find_library('nvidia-ml') or 'libnvidia-ml.so.1'
        self.lib = ctypes.CDLL(path)
        self.handle = ctypes.c_void_p()
        self.lib.nvmlInit_v2.restype = ctypes.c_int
        self.lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint,ctypes.POINTER(ctypes.c_void_p)]
        self.lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p,ctypes.POINTER(self.Utilization)]
        self._check(self.lib.nvmlInit_v2(), 'nvmlInit')
        self._check(self.lib.nvmlDeviceGetHandleByIndex_v2(index,ctypes.byref(self.handle)), 'nvmlDeviceGetHandleByIndex')
        self.interval = interval
        self.samples = []
        self.error = None
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run,daemon=True)

    @staticmethod
    def _check(code, operation):
        if code:
            raise RuntimeError(f'{operation} returned NVML error {code}')

    def sample(self):
        value = self.Utilization()
        self._check(self.lib.nvmlDeviceGetUtilizationRates(self.handle,ctypes.byref(value)), 'nvmlDeviceGetUtilizationRates')
        return dict(time=time.perf_counter(),gpu=int(value.gpu),memory=int(value.memory))

    def _run(self):
        try:
            while not self.stop_event.is_set():
                self.samples.append(self.sample())
                self.ready.set()
                self.stop_event.wait(self.interval)
        except Exception as error:
            self.error = repr(error)
            self.ready.set()

    def start(self):
        self.thread.start()
        if not self.ready.wait(5):
            raise RuntimeError('NVML sampling did not start')
        if self.error:
            raise RuntimeError(self.error)

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=5)
        self.lib.nvmlShutdown()


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',choices=['baseline','hierarchy'],required=True)
    p.add_argument('--arm',choices=['control','optimized'],required=True)
    p.add_argument('--reference-run')
    p.add_argument('--checkpoint',help='Explicit weights file; omit for seeded initialization')
    p.add_argument('--input-mode',choices=['resident','windows','pinned'],default='windows')
    p.add_argument('--resident-batches',type=int,default=16)
    p.add_argument('--policy',choices=['sampled','fixed'],default='sampled')
    p.add_argument('--unique-routes',type=int,choices=[1,2,4,8],default=8)
    p.add_argument('--emit-prob',type=float,default=.25)
    p.add_argument('--warmup',type=int,default=320)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--rounds',type=int,default=1)
    p.add_argument('--lr',type=float,default=0.)
    p.add_argument('--cosine',action='store_true')
    p.add_argument('--cpu-threads',type=int,default=1)
    p.add_argument('--logging-style',choices=['legacy','light'])
    p.add_argument('--log-every',type=int)
    p.add_argument('--log-details-every',type=int,default=0)
    p.add_argument('--checkpoint-every',type=int,default=250)
    p.add_argument('--coarse-cache',type=int,default=2)
    p.add_argument('--coarse-bucket-size',type=int,default=4096)
    p.add_argument('--coarse-admission-delay',type=int,default=256)
    p.add_argument('--reward-cache',type=int,default=16)
    p.add_argument('--reward-cache-gib',type=float,default=16.)
    p.add_argument('--reward-admission-hits',type=int)
    p.add_argument('--selected-replay',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--routing-metadata',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--profile-steps',type=int,default=0)
    p.add_argument('--preflight-only',action='store_true',help='Sampled -> near-full -> full emission optimizer/memory checks')
    p.add_argument('--nvml-index',type=int,default=0)
    p.add_argument('--nvml-interval',type=float,default=.05)
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--output',required=True,help='New JSON result path')
    a=p.parse_args(argv)
    if a.steps<500 and not a.preflight_only:p.error('Use at least500 measured steps for the utilization target')
    if min(a.warmup,a.rounds,a.cpu_threads,a.resident_batches)<1:p.error('Warmup, rounds, workers, and resident batches must be positive')
    if not 0<=a.emit_prob<=1:p.error('Emission probability must be in[0,1]')
    if a.preflight_only and a.lr==0:p.error('Preflight requires a nonzero optimizer LR')
    if a.logging_style is None:a.logging_style='legacy' if a.arm=='control' else 'light'
    if a.log_every is None:a.log_every=10 if a.logging_style=='legacy' else 100
    if a.log_every<1 or a.log_details_every<0 or a.checkpoint_every<0:p.error('Invalid logging/checkpoint interval')
    if a.reference_run is None:
        a.reference_run=('runs/pg19-2ep/baseline-4' if a.layout=='baseline' else
                         'runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic')
    return a


def statistics_ms(values):
    return dict(mean_ms=statistics.mean(values),median_ms=statistics.median(values),
                p95_ms=float(np.quantile(values,.95)),min_ms=min(values),max_ms=max(values))


def legacy_metrics_class():
    path=Path('runs/profile-optimized-pg19/source-control/experiments/experiment.py')
    spec=importlib.util.spec_from_file_location('_pg19_control_experiment',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.Metrics


def main():
    args=parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    reference=Path(args.reference_run)
    config=argparse.Namespace(**json.loads((reference/'config.json').read_text()))
    config.layers_per_scale=[[4]] if args.layout=='baseline' else [[2,2]]
    config.batch_size=8;config.length=32768;config.group_size=8
    config.width=64;config.head_dim=32;config.attention_window=128;config.mlp_ratio=4
    config.pooling='projected-residual-attention';config.scale_integration='film'
    config.post_fine_layers=0;config.compile=True
    config.single_route_ntp=config.deduplicate_routes=args.layout=='hierarchy'
    config.seed=args.seed
    # Preserve seeded initialization before setting the execution worker count.
    torch.manual_seed(args.seed)
    name='4' if args.layout=='baseline' else '2-2'
    model=models(config,torch.device('cuda'))[name].train()
    if args.checkpoint:model.load_state_dict(torch.load(args.checkpoint,map_location='cuda',weights_only=True)[name])
    torch.set_num_threads(args.cpu_threads)
    model.optimize_routes=args.arm=='optimized' and args.routing_metadata
    graph_kwargs=dict(reward_replay=args.layout=='hierarchy',routing_replay=args.layout=='hierarchy',
                      coarse_bucket_size=args.coarse_bucket_size,reward_cache=args.reward_cache,
                      bucket_reward_rows=True,reward_cache_gib=args.reward_cache_gib,
                      coarse_admission_delay=args.coarse_admission_delay,
                      reward_admission_hits=args.reward_admission_hits)
    if args.arm=='optimized' and args.layout=='hierarchy':graph_kwargs['selected_replay']=args.selected_replay
    if args.arm=='optimized' and args.layout=='baseline':
        from experiments.region_graph import WholeModelGraphs
        runtime=WholeModelGraphs(model)
    else:runtime=backbone_graph.AttentionBackboneGraphs(model,args.coarse_cache,**graph_kwargs)
    optimizer=make_optimizer(model,args.lr,1.)
    stream=open_bytes(config.data,'train')
    starts=list(book_windows(config.data,'train',len(stream),config.length,drop_tails=True))
    iterator=iter(training_batches(config,stream,np.random.default_rng(args.seed),starts))
    pinned=None
    if args.input_mode=='pinned':
        from experiments.input_pipeline import PinnedWindowLoader
        pinned=PinnedWindowLoader(stream,8,32768,torch.device('cuda'))
    resident=[]
    if args.input_mode=='resident':
        resident=[windows(stream,next(iterator),32768,torch.device('cuda')) for _ in range(args.resident_batches)]
    local=torch.Generator(device='cuda').manual_seed(args.seed+1)
    fixed=[]
    if args.layout=='hierarchy' and args.policy=='fixed':
        for _ in range(args.resident_batches):
            masks=torch.rand((8,args.unique_routes,32768),device='cuda',generator=local)<args.emit_prob
            fixed.append(masks[:,torch.arange(8,device='cuda')%args.unique_routes])
    # Sampling RNG is independent of initialization, input staging, and fixed-mask generation.
    torch.manual_seed(args.seed+2)
    metrics_class=legacy_metrics_class() if args.logging_style=='legacy' else Metrics
    log_path=output.with_suffix('.training.jsonl');log=log_path.open('x')
    checkpoint_dir=output.parent/(output.stem+'-checkpoints')
    if args.checkpoint_every:checkpoint_dir.mkdir(exist_ok=True)
    global_step=0

    def step(override=None,profile=False):
        nonlocal global_step
        global_step+=1
        tag=(lambda label:torch.profiler.record_function(label)) if profile else (lambda label:nullcontext())
        with tag('input_assembly_and_transfer'):
            if resident:tokens=resident[(global_step-1)%len(resident)]
            else:
                batch=next(iterator)
                tokens=pinned.load(batch) if pinned else windows(stream,batch,32768,torch.device('cuda'))
        logging=(global_step==1 or global_step%args.log_every==0)
        details=args.log_details_every>0 and global_step%args.log_details_every==0
        logging=logging or details
        if args.cosine:set_learning_rate(optimizer,cosine_lr(global_step,config.steps,args.lr))
        optimizer.zero_grad(set_to_none=True)
        with tag('forward'),torch.autocast('cuda',dtype=torch.bfloat16):
            if args.layout=='baseline' and args.arm=='optimized':result=runtime(tokens)
            else:
                actions=override if override is not None else (fixed[(global_step-1)%len(fixed)] if fixed else None)
                result=model(tokens,8,actions=(actions,) if actions is not None else None,stage_backbone=runtime)
        with tag('backward'):result['loss'].backward()
        if logging:
            with tag('logging'):
                m=metrics_class(config) if args.logging_style=='legacy' else metrics_class(config,details=details)
                m.add(result,tokens)
                # Scalar transfer is intentional only at logging events.
                record=dict(step=global_step,model=m.summary())
                log.write(json.dumps(record,allow_nan=False)+'\n');log.flush()
        # Match the trainer's output lifetime: retain scalar diagnostics only,
        # rather than carrying the previous step's dense logits into the next.
        compact=dict(loss=result['loss'].detach(),byte_loss=result['byte_loss'].detach())
        del result
        with tag('optimizer'):optimizer.step()
        if pinned:pinned.mark_consumed()
        if args.checkpoint_every and global_step%args.checkpoint_every==0:
            with tag('checkpoint'):save_weights(checkpoint_dir,{name:model})
        return compact

    def stats():return runtime.stats() if hasattr(runtime,'stats') else {}
    hardware=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                  device_GiB=torch.cuda.get_device_properties(0).total_memory/2**30,cpu_threads=torch.get_num_threads())
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [Path(__file__),Path('experiments/backbone_graph.py'),Path('experiments/experiment.py'),
              Path('experiments/region_graph.py'),Path('experiments/input_pipeline.py'),
              Path('experiments/policy_graph.py'),
              Path('model/attention_hierarchy.py'),Path('model/routed.py'),Path('model/route_dedup.py'),Path('model/pooling.py')]}
    report=dict(arguments=vars(args),config=vars(config),hardware=hardware,source_sha256=sources,
                requested_group=8,native_group=1 if args.layout=='baseline' else 8,
                target_gpu_utilization_pct=95.,window_steps=args.steps,rounds=[],status='running',
                timing_note='CUDA-event intervals include stream idle gaps; they are not kernel busy time. NVML has a driver rolling utilization window.')
    report['reference_config_sha256']=hashlib.sha256((reference/'config.json').read_bytes()).hexdigest()
    report['checkpoint_sha256']=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest() if args.checkpoint else None
    try:
        if args.preflight_only:
            phases=[]
            probabilities=[(.25,args.warmup),(.999,16),(1.,16)] if args.layout=='hierarchy' else [(None,args.warmup),(None,16)]
            for probability,count in probabilities:
                masks=None if probability is None else torch.rand((8,8,32768),device='cuda',generator=local)<probability
                torch.cuda.reset_peak_memory_stats()
                for _ in range(count):last=step(masks)
                torch.cuda.synchronize()
                phases.append(dict(emission_probability=probability,steps=count,loss=float(last['loss'].detach()),
                                   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                                   peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,replay=stats()))
            report.update(status='preflight_passed',preflight=phases)
        else:
            begun=time.perf_counter()
            for _ in range(args.warmup):last=step()
            torch.cuda.synchronize()
            report['warmup_seconds']=time.perf_counter()-begun
            report['warm_cache']=stats()
            sampler=NvmlSampler(args.nvml_index,args.nvml_interval)
            sampler.start()
            try:
                for round_index in range(args.rounds):
                    torch.cuda.reset_peak_memory_stats()
                    before=stats();events=[];cpu=[]
                    # No allocator clearing, and no per-step synchronization.
                    torch.cuda.synchronize()
                    window_seed=args.seed+2+round_index
                    torch.cuda.manual_seed(window_seed)
                    begin=time.perf_counter()
                    for _ in range(args.steps):
                        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                        start.record();submitted=time.perf_counter();last=step();cpu.append((time.perf_counter()-submitted)*1000);end.record()
                        events.append((start,end))
                    torch.cuda.synchronize();finish=time.perf_counter()
                    gpu=window_average(sampler.samples,begin,finish)
                    memory=window_average(sampler.samples,begin,finish,'memory')
                    stream_times=[start.elapsed_time(end) for start,end in events]
                    report['rounds'].append(dict(round=round_index,steps=args.steps,window_sampling_seed=window_seed,wall_seconds=finish-begin,
                        wall_mean_ms=(finish-begin)*1000/args.steps,
                        stream_intervals=statistics_ms(stream_times),stream_step_ms=stream_times,
                        cpu_submit=statistics_ms(cpu),cpu_submit_ms=cpu,
                        gpu_utilization_pct=gpu,memory_utilization_pct=memory,
                        utilization_samples=[r for r in sampler.samples if begin<=r['time']<=finish],
                        target_met=gpu is not None and gpu>=95.,
                        peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                        peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                        cache_before=before,cache_after=stats()))
                report['nvml_error']=sampler.error
            finally:sampler.close()
            report['last_loss']=float(last['loss'].detach())
            report['last_byte_nll']=float(last['byte_loss'].detach())
            report['target_met_all_rounds']=all(r['target_met'] for r in report['rounds'])
            report['status']='completed'
            if args.profile_steps:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as profiler:
                    for _ in range(args.profile_steps):step(profile=True)
                    torch.cuda.synchronize()
                profiler.export_chrome_trace(str(output.with_suffix('.trace.json')))
                report['profile_steps']=args.profile_steps
    except Exception as error:
        report.update(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'failed',error=repr(error),
                      replay=stats(),global_optimizer_step=global_step,
                      peak_allocated_GiB=max(report.get('peak_allocated_GiB',0),torch.cuda.max_memory_allocated()/2**30),
                      peak_reserved_GiB=max(report.get('peak_reserved_GiB',0),torch.cuda.max_memory_reserved()/2**30))
        raise
    finally:
        log.close()
        cleanup_errors=[]
        if pinned:
            try:
                if pinned._pending is not None:pinned.mark_consumed()
                pinned.close()
            except Exception as error:cleanup_errors.append(repr(error))
        try:runtime.clear()
        except Exception as error:cleanup_errors.append(repr(error))
        if cleanup_errors:
            report['cleanup_errors']=cleanup_errors
            if report['status'] not in ['failed','oom']:report['status']='cleanup_failed'
        output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ['config','source_sha256','rounds']}),flush=True)
    for r in report['rounds']:print(json.dumps({k:v for k,v in r.items() if k not in ['stream_step_ms','cpu_submit_ms','utilization_samples']}),flush=True)


if __name__=='__main__':main()
