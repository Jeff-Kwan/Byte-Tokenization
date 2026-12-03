"""Bounded full-size Flex pipeline diagnostic, never a full training launcher.

Uses checkpoint weights with FRESH optimizer state and predefined routes. This
is not an exact continuation. All phase fences are opt-in diagnostic behavior.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import time
import torch
from experiments.experiment import models,make_optimizer,optimizer_step
from experiments.hierarchy_readiness import runtime
from experiments.profiling import CallProxy
from experiments.replay_diagnostics import trace_replay_decisions
from experiments.trace_kernel_lifetime import trace_kernel_lifetime


def routes(step,batch,length):
    """CPU masks: growth/shrink/revisit, compaction, bucket boundaries, ceiling."""
    block=(step-1)//128
    rate=(.20,.02,.30,.2499,.2501,.20)[block%6]
    unique=(32,16,17,31,15,1,0)[((step-1)//32)%7]
    a=torch.zeros(batch,3,length,dtype=torch.bool)
    n=int(length*rate)
    # Noncontiguous emissions plus a clustered alternative, each exactly n.
    positions=torch.linspace(0,length-1,n).long()
    a[:,:,positions]=True
    shift=(step*31)%length
    a=a.roll(shift,-1)
    for index in range(min(unique,batch*2)):
        row,route=index//2,index%2+1
        # Preserve count; alternate sparse placement without exceeding ceiling.
        a[row,route]=a[row,0].roll(route,-1)
    kind='normal'
    if step%128==16:
        a[:]=False;kind='all_off'
    if step%128==96:
        a[0,2,:]=False;a[0,2,:length//2+1]=True;kind='one_rejected'
    if step==768:
        a[:]=False;a[:,:,:length//2+1]=True;kind='all_rejected'
    return a,dict(kind=kind,rate=rate,requested_unique_rewards=unique,counts=a.sum(-1).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True);p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=768)
    p.add_argument('--async-execution',action='store_true')
    p.add_argument('--control',choices=['production','selected-native','reward-native','fusion-arithmetic-native','fourway-native'],default='production')
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    c=argparse.Namespace(**json.loads(args.config.read_text()))
    if (c.width,c.batch_size,c.length,c.group_size)!=(128,16,16384,3):
        raise ValueError('This full-size control requires128D/B16/T16384/G3')
    if not 1<=args.steps<=768:raise ValueError('bounded stress requires1..768 steps')
    torch.set_num_threads(1);torch.manual_seed(c.seed)
    stream=(args.output/'phases.jsonl').open('x',buffering=1)
    step=0;phase='setup';began=time.perf_counter();report=dict(status='starting',control=args.control,
        note='Checkpoint weights, fresh optimizer, predefined CPU masks. Fences change timing.')
    def emit(event,**fields):
        stream.write(json.dumps(dict(step=step,event=event,seconds=time.perf_counter()-began,**fields),default=str)+'\n')
    @contextmanager
    def region(name):
        nonlocal phase
        phase=name;emit('submitted_begin',phase=name)
        try:
            yield
            phase=name;emit('host_return',phase=name)
            if not args.async_execution:
                emit('sync_begin',phase=name)
                torch.cuda.synchronize();emit('gpu_complete',phase=name)
        except BaseException as error:
            emit('error',phase=name,error=repr(error));raise
    try:
        from execution.backend_lifetime import install_backend_lifetime_guards
        install_backend_lifetime_guards()
        name,model=next(iter(models(c,'cuda').items()))
        model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True)[name]);model.train()
        if args.control=='fusion-arithmetic-native':model.merge.use_compile=False
        if args.control=='fourway-native':model.merge.backend='native';model.merge.use_compile=False
        graph=runtime(model,c)
        if args.control=='selected-native':graph.selected.max_shapes=0;graph.selected.cache.limit=0
        if args.control=='reward-native':graph.reward.max_shapes=0;graph.reward.cache.limit=0
        for label in ('selected','reward','result'):
            fn=getattr(graph,label,None)
            if fn is None:continue
            def wrap(fn=fn,label=label):
                def call(*a,**kw):
                    if label=='selected' and not args.async_execution:
                        with region('upstream'):pass
                    with region(label):return fn(*a,**kw)
                return CallProxy(fn,call)
            setattr(graph,label,wrap())
        opt=make_optimizer(model,c.lr,c.gate_lr_multiplier,c.tokenizer_lr_multiplier,
                           c.gate_output_weight_decay,weight_decay=c.weight_decay)
        gen=torch.Generator().manual_seed(887)
        with trace_replay_decisions(args.output/'replay.jsonl',lambda:step),trace_kernel_lifetime(args.output/'kernel-lifetime.jsonl'):
            for step in range(1,args.steps+1):
                masks,info=routes(step,c.batch_size,c.length)
                tokens=torch.randint(256,(c.batch_size,c.length),generator=gen)
                emit('inputs',**info)
                opt.zero_grad(set_to_none=True)
                with region('forward'),torch.autocast('cuda',dtype=torch.bfloat16):
                    result=model(tokens.cuda(),c.group_size,actions=(masks.cuda(),),stage_backbone=graph)
                with region('backward'):result['loss'].backward()
                with region('optimizer'):optimizer_step(model,opt,c.max_grad_norm)
                if step%32==0:
                    emit('metrics',loss=float(result['loss'].detach()),stats=graph.stats())
                    print(f'Completed {step}/{args.steps}',flush=True)
                del result
                with region('retirement'):graph.step_boundary()
            torch.cuda.synchronize()
            report.update(status='passed',steps=step,stats=graph.stats(),peak_reserved=torch.cuda.max_memory_reserved())
            graph.clear()
    except BaseException as error:
        import traceback
        report.update(status='failed',step=step,phase=phase,error=repr(error),traceback=traceback.format_exc())
        # Do not query CUDA or save device tensors after a sticky CUDA failure.
        raise
    finally:
        (args.output/'report.json').write_text(json.dumps(report,indent=2,default=str)+'\n');stream.close()


if __name__=='__main__':main()
