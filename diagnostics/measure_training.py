"""Measure training with one model/runtime: timing, replay churn, traces and VRAM.

Direct invocation: python -m diagnostics.measure_training --help.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
import hashlib
import json
import shutil
from pathlib import Path
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str)+'\n')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def timing_summary(measurement):
    """Reduce existing host counters; no timing, device reads or policy changes."""
    before = measurement.get('state_before') or {}
    after = measurement.get('state_after') or {}
    steps = measurement['steps']
    p0, p1 = before.get('policy') or {}, after.get('policy') or {}
    region_stats = {}
    for name, row in after.get('replay', {}).items():
        if not isinstance(row, dict) or 'captures' not in row:
            continue
        old = before.get('replay', {}).get(name) or {}
        region_stats[name] = {key: row.get(key, 0) - old.get(key, 0)
            for key in ('calls', 'replays', 'hits', 'compatible_hits', 'captures', 'evictions', 'capture_ms')}
        region_stats[name]['resident_shapes'] = row.get('shapes')
    def row_deltas(field):
        rows = {}
        for sign, policy in ((-1, p0), (1, p1)):
            for row in policy.get(field, ()):
                metadata = {k: v for k, v in row.items() if k != 'calls'}
                key = json.dumps(metadata, sort_keys=True)
                item = rows.setdefault(key, dict(metadata, calls=0))
                item['calls'] += sign * row['calls']
        return [row for row in rows.values() if row['calls']]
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
        scheduler_cpu_ms_per_step=(p1.get('control_thread_cpu_seconds',0)-p0.get('control_thread_cpu_seconds',0))*1000/steps,
        scheduler_wall_ms_per_step=(p1.get('control_wall_seconds',0)-p0.get('control_wall_seconds',0))*1000/steps,
        native_reasons=row_deltas('native_reasons'),
        role_native_reasons=row_deltas('role_native_reasons'),
        role_served=row_deltas('role_served'),
        **{field:{role:count-p0.get(field,{}).get(role,0) for role,count in p1.get(field,{}).items()}
           for field in ('role_calls','role_native')})


def kernel_class(name):
    n=name.lower()
    categories = (
        ('attention', ('attention','flash','flex','fmha')),
        ('normalization-containing', ('rms','layer_norm','rsqrt','welford','var_mean')),
        ('matrix multiplication', ('gemm','matmul','mma','cutlass','cublas')),
        ('copy/index/layout', ('memcpy','memset','copy','gather','index','scatter','slice','cat_')),
        ('optimizer', ('adam','multi_tensor')),
        ('loss/softmax-containing', ('softmax','cross_entropy','logsum','nll')),
        ('addition-containing', ('add',)),
    )
    return next((label for label, words in categories if any(word in n for word in words)), 'other/fused')


def summarize_trace(path, steps):
    """CPU-only CUPTI graph/native attribution; no generated modules are loaded."""
    if steps < 1:
        raise ValueError('positive trace step count required')
    events=json.loads(Path(path).read_text())['traceEvents']
    ranges=[e for e in events if e.get('ph')=='X' and e.get('cat')=='user_annotation'
            and e.get('name','').startswith('training_component/')]
    api={e['args']['correlation']:e for e in events if e.get('ph')=='X'
         and e.get('cat')=='cuda_runtime' and 'correlation' in e.get('args',{})}
    groups=Counter(); names=defaultdict(lambda:dict(calls=0,ms=0.))
    split=Counter(); regions=Counter(); missing=0
    for e in events:
        if e.get('ph')!='X' or e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):
            continue
        ms=e['dur']/1000/steps; args=e.get('args',{})
        groups[kernel_class(e['name'])]+=ms
        names[e['name']]['calls']+=1; names[e['name']]['ms']+=ms
        if 'graph id' not in args:missing+=1
        mode='unknown' if 'graph id' not in args else 'graph replay' if args['graph id'] else 'outside graphs'
        split[mode]+=ms
        launch=api.get(args.get('correlation'))
        scopes=[] if launch is None else [x for x in ranges if x['tid']==launch['tid']
            and x['ts']<=launch['ts']<=x['ts']+x['dur']]
        label=min(scopes,key=lambda x:x['dur'])['name'].split('/',2)[-1] if scopes else 'unattributed'
        regions[label]+=ms
    return dict(kernel_ms_per_step=dict(groups),gpu_kernel_sum_ms_per_step=sum(groups.values()),
        graph_split_ms_per_step=dict(split),exclusive_region_kernel_ms_per_step=dict(regions),
        graph_id_missing_events=missing,
        top_kernels=sorted((dict(name=n,**v) for n,v in names.items()),key=lambda x:-x['ms'])[:30],
        caveat='Kernel categories describe whole fused kernels. Graph IDs separate replay from ordinary launches, not native-predictor latency. GPU duration sums may overlap across streams; nested event spans and device memory peaks are not exclusive costs.')


def execute(args):
    import numpy as np
    import torch
    from experiments.data import open_bytes, training_windows
    from experiments.tools.config import load_config
    from experiments.tools.input_pipeline import PinnedWindowLoader
    from experiments.tools.model_factory import models
    from experiments.tools.optimizer import make_training_optimizer, optimizer_step
    from experiments.tools.training_telemetry import TrainingTelemetry
    from model.runtime.execution import TrainingExecution
    from diagnostics.training import TrainingProfiler
    from cuda_runtime.accounting import private_pool_reserved
    from cuda_runtime import memory_metrics

    started=time.perf_counter()
    output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    shutil.copy2(__file__,output/'profile-source.py')
    config=load_config(args.config)
    if len(config.layers_per_scale)!=1:
        raise ValueError('exactly one model specification is required')
    if config.microbatch_size is not None and config.microbatch_size!=config.batch_size:
        raise ValueError('this command measures full-batch execution; smaller microbatches are not supported')
    total=args.warmup+args.async_steps+args.sync_steps+args.trace_steps+args.fenced_steps+args.final_steps
    config.replay_costs = str(Path(args.costs or config.replay_costs).resolve()) if (args.costs or config.replay_costs) else None
    config.replay_horizon = args.scheduler_horizon or config.replay_horizon or config.steps
    if config.cuda_graph_backbone and not config.native_variable_regions and (not isinstance(config.replay_horizon,int) or config.replay_horizon<=total):
        raise ValueError('scheduler horizon must extend beyond whole diagnostic')
    report=dict(status='starting',arguments=vars(args),config=vars(config),sources={str(p.relative_to(ROOT)):file_hash(p) for folder in ('model','cuda_runtime','diagnostics')
        for p in (ROOT/folder).rglob('*.py') if not any(x.startswith('.') for x in p.relative_to(ROOT).parts)},
        checkpoint_sha256=file_hash(args.checkpoint) if args.checkpoint else None,config_sha256=file_hash(args.config),
        profile_source_sha256=file_hash(__file__),
        controls='One configured model and live runtime across all phases; optional checkpoint or seeded initialization. LR0 full forward/backward/AdamW. Saved B/T/G, ceiling/objectives/precision unchanged; all trajectories execute. No training logging/checkpoints/validation. Matched initial RNG/data for async/sync/final; scheduler and optimizer state keep advancing.',
        measurement_order=['warmup','asynchronous','per_step_synchronous','component_trace','phase_fenced_diagnostic','final_asynchronous'])
    counter=0; cursor=0; phase='setup'; fenced=False
    fence_rows=[]; dispatch=[]; losses=[]
    memory=[];last=None

    class Observer(TrainingTelemetry):
        def observe(self, level, counts, eligible, first, rejected, ceiling):
            super().observe(level,counts,eligible,first,rejected,ceiling)
            if phase!='warmup':
                # Already-host routing metadata, no new GPU read/transfer.
                route_rows.append(dict(step=counter,phase=phase,level=level,counts=counts,
                                       eligible=eligible,rejected=rejected))
    route_rows=[]
    with ExitStack() as stack:
        meter=stack.enter_context(TrainingProfiler('cuda',started_at=started,setup_memory=args.setup_memory))
        if config.cpu_threads is not None:
            torch.set_num_threads(config.cpu_threads)
        torch.manual_seed(config.seed)
        with meter.region('model_setup'):
            name,model=next(iter(models(config,'cuda').items()))
            if args.checkpoint:
                saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
                model.load_state_dict(saved[name])
                del saved
            model.train()
        initial={n:p.detach().cpu().clone() for n,p in model.named_parameters()}
        with meter.region('data_setup'):
            data=open_bytes(config.data,'train')
            lengths,excluded=training_windows(config,data)
            valid=[s for s,n in lengths.items() if n==config.length] if lengths is not None else list(range(0,len(data)-config.length+1,config.length))
            order=np.random.default_rng(config.seed).permutation(valid)
            batches=len(order)//config.batch_size
            if not batches:raise ValueError('not enough full windows')
            report['data']=dict(eligible_windows=len(valid),excluded_nul=len(excluded),
                order_sha256=hashlib.sha256(order.tobytes()).hexdigest())
        loader=stack.enter_context(PinnedWindowLoader(data,config.batch_size,config.length,'cuda'))
        with meter.region('runtime_setup'):
            optimizer=make_training_optimizer(model,config,lr=0.)
            execution=TrainingExecution(model,optimizer,config,
                shared_downstream=False if args.separate_predictors else None)
        stack.callback(execution.close)
        graph=execution.backbone
        observer=Observer(output/'ceiling_events.jsonl',model_name=name)
        model.training_observer=observer
        stack.callback(observer.flush)
        report.update(model=name,parameters=sum(p.numel() for p in model.parameters()),
            torch=torch.__version__,device=torch.cuda.get_device_name(),
            frozen_costs=json.loads(Path(config.replay_costs).read_text())
                if graph is not None and not config.native_variable_regions else None)

        torch.manual_seed(config.seed)
        if args.rng_state:
            rng_path=Path(args.rng_state)
            if rng_path.exists():
                saved=torch.load(rng_path,map_location='cpu',weights_only=True)
                torch.set_rng_state(saved['cpu'])
                torch.cuda.set_rng_state_all(saved['cuda'])
            else:
                rng_path.parent.mkdir(parents=True,exist_ok=True)
                torch.save(dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()),rng_path)

        @contextmanager
        def region(name):
            if fenced:torch.cuda.synchronize();began=time.perf_counter()
            with meter.region(name):yield
            if fenced:
                torch.cuda.synchronize()
                fence_rows.append(dict(step=counter,region=name,wall_ms=(time.perf_counter()-began)*1000,
                    allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved()))

        def wrap_method(obj, method, label):
            original=getattr(obj,method)
            def run(*a,**k):
                with region(label):return original(*a,**k)
            setattr(obj,method,run)
        if graph is not None:
            wrap_method(graph,'encode','encoder_gate')
            wrap_method(graph,'prepare_pool','pool_preparation')
            for method in ('result','layout'):
                value=getattr(graph,method,None)
                if value is not None:setattr(graph,method,meter.wrap(value,method))
        if graph is not None and graph.downstream is not None:
            wrap_method(graph.downstream,'prepare_training','provider_preparation')
            original_execute=graph.downstream._execute
            def predictor(key,values,provider,role):
                mode='native' if provider is None else 'replay'
                if phase!='warmup':dispatch.append(dict(step=counter,phase=phase,role=role,mode=mode,
                    requested=key[1],served=key[1] if provider is None else provider[1]))
                with region(role+'.'+mode):return original_execute(key,values,provider,role)
            graph.downstream._execute=predictor
        elif graph is not None:
            # Separate predictors retain their own production adapters/cache
            # counters. CallProxy forwards mutable state and ownership unchanged.
            graph.selected=meter.wrap(graph.selected,'ntp')
            if graph.reward is not None:graph.reward=meter.wrap(graph.reward,'reward')

        def backward_ranges(loss):
            handles=[]
            if meter.phase!='trace' and not fenced:return handles
            pending=[loss.grad_fn];seen=set();tagged=set()
            while pending:
                node=pending.pop()
                if node is None or node in seen:continue
                seen.add(node)
                owner=getattr(node,'owner',None)
                if owner is not None:
                    for target,_ in node.next_functions:
                        if target is not None and target.name().endswith('GraphedBackward') and target not in tagged:
                            tagged.add(target); contexts=[]
                            label='graph_backward.'+type(owner.module).__name__
                            def pre(_grads,contexts=contexts,label=label):
                                ctx=region(label);ctx.__enter__();contexts.append(ctx)
                            def post(_input,_output,contexts=contexts):contexts.pop().__exit__(None,None,None)
                            handles.extend((target.register_prehook(pre),target.register_hook(post)))
                pending.extend(n for n,_ in node.next_functions if n is not None)
            return handles

        def step():
            nonlocal counter,cursor
            offset=(cursor%batches)*config.batch_size;cursor+=1;counter+=1
            starts=order[offset:offset+config.batch_size].tolist()
            observer.begin(counter,[dict(batch_row=i,source_byte_offset=int(s)) for i,s in enumerate(starts)])
            with region('input'):tokens=loader.load(starts)
            if execution.static_step is None:
                with region('zero_grad'):optimizer.zero_grad(set_to_none=True)
            with region('forward'),torch.autocast('cuda',dtype=torch.bfloat16):result=execution(tokens)
            # Complete-step baseline replay already includes backward and optimizer.
            if not execution.full_step:
                handles=backward_ranges(result['loss'])
                try:
                    with region('backward'):result['loss'].backward()
                finally:
                    for handle in handles:handle.remove()
                with region('optimizer'):optimizer_step(model,optimizer,config.max_grad_norm)
            loss=result['byte_loss'].detach().clone();losses.append(loss)
            del result
            with region('boundary'):execution.finish_step();loader.mark_consumed()
            if counter==1 or counter%100==0:print(json.dumps(dict(step=counter,phase=phase)),flush=True)
            return loss

        def state():
            allocation = getattr(graph, 'allocation', None)
            return dict(replay=graph.stats() if graph is not None else {},
                        policy=allocation.stats() if allocation is not None else {})
        def storage_bytes(tensors):
            seen={}
            for t in tensors:
                if isinstance(t,torch.Tensor) and t.is_cuda:
                    s=t.untyped_storage();seen[(t.device,s.data_ptr())]=s.nbytes()
            return sum(seen.values())
        def memory_snapshot(label,detail=False):
            torch.cuda.synchronize()
            residency = getattr(graph, 'residency', None)
            if residency is not None:residency.prepare_inventory()
            item=dict(label=label,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=memory_metrics.max_memory_allocated(),peak_reserved_bytes=memory_metrics.max_memory_reserved(),
                parameter_bytes=storage_bytes(model.parameters()),gradient_bytes=storage_bytes(p.grad for p in model.parameters()),
                optimizer_state_bytes=storage_bytes(v for s in optimizer.state.values() for v in s.values()),
                model_buffer_bytes=storage_bytes(model.buffers()),
                private_pools=[dict(pool=p,bytes=b) for p,b in private_pool_reserved().items()],
                inventory=residency.inventory if residency is not None else None,replay=state()['replay'])
            if detail:dump(output/(label+'-allocator-snapshot.json'),torch.cuda.memory_snapshot(include_traces=False))
            memory.append(item)
        def snapshot_rng():return (torch.get_rng_state(),torch.cuda.get_rng_state_all())
        def restore_rng(value):torch.set_rng_state(value[0]);torch.cuda.set_rng_state_all(value[1])
        def measure(label,n,sync=False,matched=None):
            nonlocal phase,cursor,last
            phase=label
            if matched is not None:restore_rng(matched[0]);cursor=matched[1]
            start=counter
            def call():
                loss=step()
                if sync:torch.cuda.synchronize()
                return loss
            value,last=meter.measure(call,warmup=0,steps=n,utilization=True,state=state)
            report.setdefault('windows',{})[label]=dict(summary=timing_summary(value),measurement=value,
                first_step=start+1,last_step=counter,per_step_fence=sync)
            dump(output/'report.json',report)
            print('WINDOW',label,json.dumps(report['windows'][label]['summary']),flush=True)

        # Setup is warmed once. Subsequent measures/traces reuse this model,
        # optimizer, producers, compiler variants, scheduler and resident graphs.
        phase='warmup'
        last=None
        warm=time.perf_counter()
        for index in range(args.warmup):
            last=step()
            residency = getattr(graph, 'residency', None)
            if residency is not None:
                ready = bool(residency.execution) and all(v[0]=='replay' for v in residency.execution.values())
            elif graph is not None:
                stats = graph.stats()
                ready = all(stats[name].get('replays', 0) > 0 for name in ('upstream', 'layout', 'result'))
            else:
                ready = not execution.full_step or execution.static_step is not None
            if ready:meter.setup.ready(index+1)
        torch.cuda.synchronize()
        meter.setup.finish(warm,args.warmup);meter.phase='idle'
        report['warmup_seconds']=time.perf_counter()-warm
        report['setup']=meter.setup.report
        match=(snapshot_rng(),cursor)
        measure('asynchronous',args.async_steps,matched=match)
        if args.sync_steps:measure('synchronous',args.sync_steps,sync=True,matched=match)
        memory_snapshot('warmed')
        if args.trace_steps:
            phase='trace'
            traced,last=meter.trace(step,steps=args.trace_steps,path=output/'trace.json')
            report['components']=traced
            report['trace_kernels']=summarize_trace(output/'trace.json',args.trace_steps)
        # End-to-end phase fences are a separate intrusive latency diagnostic.
        if args.fenced_steps:
            phase='phase_fenced';fenced=True
            for _ in range(args.fenced_steps):last=step()
            torch.cuda.synchronize();fenced=False
        report['phase_fences']=fence_rows
        if args.trace_steps or args.fenced_steps:
            memory_snapshot('after_trace',detail=bool(args.trace_steps))
        if args.final_steps:measure('final_asynchronous',args.final_steps,matched=match)
        memory_snapshot('final')
        report.update(status='passed',weights_unchanged=all(torch.equal(initial[n],p.detach().cpu()) for n,p in model.named_parameters()),
            finite_losses=bool(torch.isfinite(torch.stack(losses)).all()),
            memory=memory,dispatch=dispatch,routing=route_rows,telemetry=observer.summary(),
            final_replay=state()['replay'],wall_seconds=time.perf_counter()-started)
        if not report['weights_unchanged'] or not report['finite_losses']:raise RuntimeError('LR0 or finiteness control failed')
        dump(output/'report.json',report)
        dump(output/'native-reasons.json',{name:{field:value['summary'][field]
            for field in ('native_reasons','role_native_reasons')} for name,value in report['windows'].items()})
        print('DONE',output,flush=True)
    write_summary(report, output/'REPORT.md')
    return report


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',help='optional named-model weights; otherwise use the config seed')
    p.add_argument('--output',required=True,help='new output directory')
    p.add_argument('--costs',help='override saved offline cost artifact')
    p.add_argument('--scheduler-horizon',type=int,help='continuing training horizon beyond all diagnostic phases')
    p.add_argument('--warmup',type=int,default=200)
    p.add_argument('--steps','--async-steps',dest='async_steps',type=int,default=800)
    p.add_argument('--sync-steps',type=int,default=0)
    p.add_argument('--trace-steps',type=int,default=0)
    p.add_argument('--fenced-steps',type=int,default=0)
    p.add_argument('--final-steps',type=int,default=200)
    p.add_argument('--setup-memory',action='store_true',help='detailed setup cache-release snapshots')
    p.add_argument('--separate-predictors',action='store_true',help='separate-pool reference; requires compatible costs')
    p.add_argument('--rng-state',help='create or restore initial CPU/CUDA RNG state after runtime setup')
    return p


def write_summary(report, path):
    lines=['# Training profile', '',
        'One model/runtime; full LR0 AdamW. Configured batch/context/G and objectives are preserved.', '',
        '| Window | Mean / median / P95 ms | GPU utilization | Peak allocated / reserved GiB |',
        '|---|---:|---:|---:|']
    for name,value in report['windows'].items():
        row=value['summary']; util=row['gpu_utilization']
        use='unavailable' if util is None else f'{util:.2f}%'
        lines.append(f"| {name} | {row['mean_ms']:.3f} / {row['median_ms']:.3f} / {row['p95_ms']:.3f} | {use} | {row['peak_allocated_GiB']:.3f} / {row['peak_reserved_GiB']:.3f} |")
    lines += ['', '## Component trace', '',
        '| Region | Event ms/step | CPU range ms/step |', '|---|---:|---:|']
    for name,row in report.get('components',{}).get('components',{}).items():
        lines.append(f"| {name} | {row['stream_ms_per_step']:.3f} | {row['cpu_ms_per_step']:.3f} |")
    lines += ['', 'Detailed counters, native reasons, memory ownership, compiler/capture costs and scoped fences are in `report.json`.',
        'Async/sync windows restart the same data/RNG stream; scheduler/cache/optimizer state continues.',
        'Nested component times overlap. Memory peaks are device-wide; reserved and allocated bytes must not be summed.',
        'Kernel categories are heuristic. Outside-graph work is not a native-predictor latency benchmark.',
        'LR0 preserves weights; optimizer moments advance. No checkpoint learning/validation is performed.',
        f"Weights unchanged: {report['weights_unchanged']}; losses finite: {report['finite_losses']}.", '']
    Path(path).write_text('\n'.join(lines))


def main(argv=None):
    p=parser();args=p.parse_args(argv)
    if min(args.warmup,args.trace_steps,args.fenced_steps,args.sync_steps,args.final_steps)<0 or args.async_steps<1:
        p.error('measurement steps must be positive; other step counts must be nonnegative')
    # Reject configuration errors before initializing CUDA or creating outputs.
    from experiments.tools.config import load_config
    config=load_config(args.config)
    total=sum(getattr(args,name) for name in ('warmup','async_steps','sync_steps','trace_steps','fenced_steps','final_steps'))
    if len(config.layers_per_scale)!=1:
        p.error('exactly one model specification is required')
    if config.microbatch_size is not None and config.microbatch_size!=config.batch_size:
        p.error('this command measures full-batch execution; smaller microbatches are not supported')
    horizon=args.scheduler_horizon or config.replay_horizon or config.steps
    if config.cuda_graph_backbone and not config.native_variable_regions and (not isinstance(horizon,int) or horizon<=total):
        p.error('supply a continuing scheduler horizon beyond every diagnostic window')
    if config.cuda_graph_backbone and not config.native_variable_regions and not (args.costs or config.replay_costs):
        p.error('hierarchy replay requires a compatible offline cost artifact')
    output=Path(args.output).resolve()
    if output.exists():p.error('output directory already exists')
    try:
        execute(args)
    except Exception as error:
        if output.exists():
            failure=dict(status='error',error=repr(error),traceback=traceback.format_exc())
            dump(output/'failure.json',failure)
            saved=json.loads((output/'report.json').read_text()) if (output/'report.json').exists() else dict(arguments=vars(args))
            saved.update(failure)
            dump(output/'report.json',saved)
        raise


if __name__=='__main__':main()
