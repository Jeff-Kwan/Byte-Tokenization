"""Opt-in training journals, with explicitly requested region synchronization.

Default diagnostics preserve asynchronous execution. --synchronize-regions adds
encoder/layout/preparation/selected/reward/result/backward/optimizer/boundary fences;
these deliberately change timing. Window-count copies precede the model's
existing route-metadata event, so reading their host buffers needs no new fence.
"""
import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import torch
from experiments.profiling import CallProxy


def write_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,default=str)+'\n');temporary.replace(path)


def metadata(value,depth=0):
    if isinstance(value,torch.Tensor):
        from torch._subclasses.fake_tensor import FakeTensor
        data=dict(shape=tuple(value.shape),dtype=str(value.dtype),device=str(value.device),
                  stride=tuple(value.stride()),requires_grad=value.requires_grad)
        if not isinstance(value,FakeTensor) and value.device.type!='meta':
            data.update(pointer=value.data_ptr(),offset=value.storage_offset())
        return data
    if depth<3 and isinstance(value,(tuple,list)):
        return [metadata(item,depth+1) for item in value[:12]]
    if depth<3 and isinstance(value,dict):
        return {str(k):metadata(v,depth+1) for k,v in list(value.items())[:12]}
    return value if isinstance(value,(str,int,float,bool,type(None))) else type(value).__name__


class Diagnostics:
    def __init__(self,out,*,event_limit=128,device='cuda',synchronize_regions=False,
                 trace_window_lengths=False,recovery_history=False):
        self.out=Path(out);self.device=torch.device(device);self.events=deque(maxlen=event_limit)
        self.step=0;self.completed_step=0;self.status='starting';self.optimizers={};self.rng=None
        self.journal=(self.out/'batch_offsets.jsonl').open('x',buffering=1)
        self.synchronize_regions=synchronize_regions
        self.trace_window_lengths=trace_window_lengths
        self.length_journal=((self.out/'coarse_tokens.jsonl').open('x',buffering=1)
                             if trace_window_lengths else None)
        self.pending_lengths=None;self.length_buffers={}
        self.recovery_history=recovery_history
        self.phase_journal=(self.out/'phases.jsonl').open('x',buffering=65536)

    def event(self,region,phase,**details):
        self.events.append(dict(time_ns=time.monotonic_ns(),step=self.step,
                                region=region,phase=phase,**details))
        # Persistent history is deliberately small; the bounded error ring keeps
        # full I/O metadata. 'end' means host return, not GPU completion.
        self.phase_journal.write(json.dumps(dict(step=self.step,region=region,phase=phase,
            time_ns=time.monotonic_ns(),error=details.get('error')))+'\n')

    def set_status(self,status,**details):
        self.status=status
        write_json(self.out/'status.json',dict(status=status,step=self.step,
                                              completed_step=self.completed_step,**details))

    def flush(self,**details):
        # Error handling calls this CPU-only path; no CUDA queries or tensor saves.
        write_json(self.out/'diagnostic_events.json',dict(status=self.status,step=self.step,
            completed_step=self.completed_step,events=list(self.events),**details))

    def fence(self,label):
        if not self.synchronize_regions:return
        self.event(label,'synchronize_begin')
        try:
            if self.device.type=='cuda':torch.cuda.synchronize(self.device)
        except BaseException as error:
            self.event(label,'synchronize_error',error=repr(error));raise
        self.event(label,'synchronize_end')

    def queue_lengths(self,model,inputs,result):
        # Layout returns before _split_result enqueues its metadata copy/event.
        # Thus this asynchronous copy is covered by the EXISTING event wait.
        policy=result[0];masks=policy[1]
        with torch.no_grad():
            counts=masks.sum(-1)
            probability=(model.policy_probability(inputs[0]).mean(-1)
                         if hasattr(model,'policy_probability') else None)
            buffers=[]
            for name,value in (('counts',counts),('probability',probability)):
                if value is None:buffers.append(None);continue
                key=(name,tuple(value.shape),value.dtype,value.is_cuda)
                host=self.length_buffers.get(key)
                if host is None:
                    host=torch.empty(value.shape,dtype=value.dtype,device='cpu',pin_memory=value.is_cuda)
                    self.length_buffers[key]=host
                host.copy_(value,non_blocking=value.is_cuda);buffers.append(host)
        self.pending_lengths=(self.step,masks.size(-1),*buffers)

    def read_lengths(self):
        if self.pending_lengths is None:return
        step,length,counts,probability=self.pending_lengths
        # Called at selected entry after the model's metadata event has waited.
        # No .cpu(), event wait or additional fence is introduced here.
        self.pending_lengths=None
        row=dict(kind='counts',step=step,byte_length=length,counts=counts.tolist(),
                 window_mean=counts.double().mean(-1).tolist(),window_max=counts.max(-1).values.tolist(),
                 mean=float(counts.double().mean()),maximum=int(counts.max()))
        if probability is not None:row['predicted_mean_probability']=probability.tolist()
        self.length_journal.write(json.dumps(row)+'\n')

    def region_state(self,label,function,args,kwargs,before,*,error=None):
        cache=getattr(function,'cache',None)
        if cache is None:return
        count=kwargs.get('emission_count')
        length=args[0].size(1)
        requested=(function.model.coarse_slots(count,length,function.coarse_bucket_size)
                   if count is not None else None)
        replayed=cache.replays>before[0];captured=cache.captures>before[1]
        served=None
        if replayed:
            keys=[key for key in cache.entries if cache.demand.access.get(key)==cache.demand.clock]
            if len(keys)==1:
                allocation=cache.allocations.get(keys[0])
                if allocation is not None:served=list(allocation.capacity)
        elif requested is not None:
            rows=args[2].numel()
            if label=='reward' and getattr(function,'bucket_rows',False):
                rows=min(1<<(rows-1).bit_length(),kwargs.get('max_rows') or (1<<(rows-1).bit_length()))
            capacity=requested
            if label=='reward' and not getattr(function,'bucket_rows',False):
                capacity=function.model.coarse_slots(count,length,128)
            served=[rows,length,capacity]
        self.length_journal.write(json.dumps(dict(kind='region',step=self.step,region=label,
            emission_count=count,requested_capacity=requested,served_capacity=served,
            replayed=replayed,captured=captured,
            path='replay' if replayed else ('capture' if captured else 'native'),
            error=error))+'\n')

    def wrap(self,label,function,model=None):
        def call(*args,**kwargs):
            self.event(label,'begin',inputs=metadata((args,kwargs)))
            cache=getattr(function,'cache',None)
            before=(cache.replays,cache.captures) if cache is not None else None
            attempted=False
            try:
                if label=='selected':
                    self.fence('upstream_before_selected')
                    if self.trace_window_lengths:self.read_lengths()
                elif label=='backward_microbatch' and self.trace_window_lengths:
                    # An all-rejected batch never enters selected decoding. The
                    # completed model forward has already waited for layout's
                    # metadata event, so its counts are safe to read here too.
                    self.read_lengths()
                attempted=True;result=function(*args,**kwargs)
                if label=='layout' and self.trace_window_lengths:
                    self.queue_lengths(model,args,result)
                if label in ('encode','layout','prepare_pool','selected','reward','result',
                             'backward_microbatch','optimizer_step','step_boundary'):
                    self.fence(label)
                if label in ('selected','reward') and self.trace_window_lengths and before is not None:
                    self.region_state(label,function,args,kwargs,before)
            except BaseException as error:
                if attempted and label in ('selected','reward') and self.trace_window_lengths and before is not None:
                    # The cache/allocation counters are host metadata. Retain the
                    # attempted shape even if the first post-region fence fails.
                    try:self.region_state(label,function,args,kwargs,before,error=repr(error))
                    except Exception as journal_error:
                        self.event(label,'journal_error',error=repr(journal_error))
                self.event(label,'error',error=repr(error));raise
            self.event(label,'end',outputs=metadata(result))
            return result
        return CallProxy(function,call)

    @contextmanager
    def instrument(self,experiment):
        names=['training_batches','make_optimizer','AttentionBackboneGraphs','save_weights','evaluate_models']
        names += [name for name in ('backward_microbatch','optimizer_step') if hasattr(experiment,name)]
        original={name:getattr(experiment,name) for name in names}
        def batches(config,stream,rng,*args,**kwargs):
            self.rng=rng
            for step,batch in enumerate(original['training_batches'](config,stream,rng,*args,**kwargs),1):
                self.step=step
                self.journal.write(json.dumps(dict(step=step,starts=[int(x) for x in batch]))+'\n')
                yield batch
        def optimizer(model,*args,**kwargs):
            result=original['make_optimizer'](model,*args,**kwargs)
            self.optimizers[id(model)]=result
            return result
        def runtime(model,*args,**kwargs):
            result=original['AttentionBackboneGraphs'](model,*args,**kwargs)
            for label in ('encode','prepare_pool',
                          'selected','reward','result','layout'):
                function=getattr(result,label,None)
                if callable(function):setattr(result,label,self.wrap(label,function,model))
            if self.trace_window_lengths and getattr(result,'layout',None) is None:
                raise ValueError('window-length tracing requires the two-scale layout adapter')
            boundary=self.wrap('step_boundary',result.step_boundary)
            def finish():
                boundary();self.completed_step=self.step
                self.phase_journal.flush()
                if self.step==1 or self.step%200==0:self.flush()
            result.step_boundary=finish
            return result
        def save(out,instances,filename='weights.pt'):
            self.event('checkpoint','begin',filename=filename)
            result=original['save_weights'](out,instances,filename)
            if filename=='weights.pt':
                # Exactly the existing first/1000/final model-checkpoint cadence.
                state=dict(step=self.completed_step,
                    optimizers={name:self.optimizers[id(model)].state_dict() for name,model in instances.items()},
                    torch_rng_state=torch.get_rng_state(),python_rng_state=random.getstate(),
                    numpy_rng_state=self.rng.bit_generator.state if self.rng is not None else None)
                if self.device.type=='cuda':state['cuda_rng_state_all']=torch.cuda.get_rng_state_all()
                temporary=self.out/'diagnostic_state.pt.tmp'
                torch.save(state,temporary);temporary.replace(self.out/'diagnostic_state.pt')
                if self.recovery_history:
                    folder=self.out/'recovery';folder.mkdir(exist_ok=True)
                    path=folder/f'step-{self.completed_step:08d}.pt'
                    temporary=path.with_suffix('.pt.tmp')
                    torch.save(dict(**state,models={name:model.state_dict() for name,model in instances.items()}),temporary)
                    temporary.replace(path)
                    write_json(folder/'latest.json',dict(step=self.completed_step,path=path.name))
                    for old in sorted(folder.glob('step-*.pt'))[:-2]:old.unlink()
                self.flush(checkpoint_step=self.completed_step)
            self.event('checkpoint','end',filename=filename)
            return result
        def evaluate(*args,**kwargs):
            self.set_status('validating');self.flush()
            result=original['evaluate_models'](*args,**kwargs)
            self.set_status('training')
            return result
        experiment.training_batches=batches;experiment.make_optimizer=optimizer
        experiment.AttentionBackboneGraphs=runtime;experiment.save_weights=save
        experiment.evaluate_models=evaluate
        for name in ('backward_microbatch','optimizer_step'):
            if name in original:setattr(experiment,name,self.wrap(name,original[name]))
        try:yield
        finally:
            for name,function in original.items():setattr(experiment,name,function)

    def close(self):
        self.journal.close()
        self.phase_journal.close()
        if self.length_journal is not None:self.length_journal.close()


def run(config_path,*,preflight=False,synchronize_regions=False,trace_window_lengths=False,
        recovery_history=False,trace_replay=False,sync_replay_backward=False,
        trace_capture_lifetime=False):
    from experiments import experiment
    from execution.backend_lifetime import install_backend_lifetime_guards
    from execution.capture import capture_lifetime_journal
    from execution.runtime_identity import write_runtime_identity
    from experiments.trace_kernel_lifetime import trace_kernel_lifetime
    config_path=Path(config_path).resolve()
    from experiments.config import load_config
    config=load_config(config_path);out=Path(config.output)
    if any((out/name).exists() for name in ('config.json','weights.pt','training.jsonl','evaluation.json')):
        raise FileExistsError(f'run artifacts already exist in {out}')
    out.mkdir(parents=True,exist_ok=True)
    runtime_record=write_runtime_identity(out)
    diagnostics=Diagnostics(out,synchronize_regions=synchronize_regions,
                            trace_window_lengths=trace_window_lengths,recovery_history=recovery_history)
    try:
        diagnostics.set_status('starting',runtime=runtime_record)
        if preflight:
            diagnostics.set_status('preflight')
            with (out/'preflight-console.log').open('x') as log:
                check=subprocess.run([sys.executable,'-u','-m','experiments.hierarchy_readiness','preflight',
                    '--config',str(config_path),'--output',str(out/'preflight'),'--stress-rate',
                    str(getattr(config,'emission_ceiling',None) or .6)],
                    stdout=log,stderr=subprocess.STDOUT)
            report=out/'preflight/report.json'
            status=json.loads(report.read_text()).get('status') if report.exists() else 'missing_report'
            if check.returncode or status not in ('passed','warning_oom'):
                raise RuntimeError(f'preflight failed: {status}, exit={check.returncode}')
            if status=='warning_oom':print('Advisory 60% preflight OOM; training keeps exact requested B/G.',flush=True)
        guards=install_backend_lifetime_guards()
        diagnostics.set_status('training',backend_guards=guards,
            synchronize_regions=synchronize_regions,trace_window_lengths=trace_window_lengths,
            recovery_history=recovery_history,trace_replay=trace_replay,sync_replay_backward=sync_replay_backward,
            trace_capture_lifetime=trace_capture_lifetime)
        from experiments.replay_diagnostics import trace_replay_decisions,synchronize_replay_backwards
        with trace_kernel_lifetime(out/'kernel-lifetime.jsonl'),diagnostics.instrument(experiment),\
             trace_replay_decisions(out/'replay-decisions.jsonl',lambda:diagnostics.step,enabled=trace_replay),\
             (capture_lifetime_journal(out/'capture-lifetime.jsonl') if trace_capture_lifetime else nullcontext()),\
             (synchronize_replay_backwards(out/'backward-nodes.jsonl') if sync_replay_backward else nullcontext()):
            report=experiment.train(config,out,torch.device('cuda'))
        experiment.save_json(out/'evaluation.json',report)
        diagnostics.set_status('completed');diagnostics.flush()
        return report
    except BaseException as error:
        diagnostics.set_status('failed',error=repr(error))
        diagnostics.flush(error=repr(error),traceback=traceback.format_exc())
        raise
    finally:diagnostics.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--preflight',action='store_true',help='exact-config advisory 60% memory check before training')
    parser.add_argument('--synchronize-regions',action='store_true',
        help='diagnostic fences after every runtime region, backward, optimizer and retirement; changes timing')
    parser.add_argument('--trace-window-lengths',action='store_true',
        help='journal every sampled B×G coarse-token count and requested/served capacities')
    parser.add_argument('--recovery-history',action='store_true',help='atomic weights/optimizer/RNG bundle; keep latest two')
    parser.add_argument('--trace-replay',action='store_true',help='CPU-only replay decisions and ownership/retirement journal')
    parser.add_argument('--sync-replay-backward',action='store_true',help='diagnostic fences before/after each captured backward node')
    parser.add_argument('--trace-capture-lifetime',action='store_true',
        help='opt-in JSONL journal of native capture stream ids and CUDA graph capture/replay/reset/destroy events')
    args=parser.parse_args();run(args.config,preflight=args.preflight,
        synchronize_regions=args.synchronize_regions,trace_window_lengths=args.trace_window_lengths,
        recovery_history=args.recovery_history,trace_replay=args.trace_replay,sync_replay_backward=args.sync_replay_backward,
        trace_capture_lifetime=args.trace_capture_lifetime)


if __name__=='__main__':main()
