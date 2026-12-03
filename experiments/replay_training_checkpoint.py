"""Replay a saved diagnostic training checkpoint and localize asynchronous faults."""
import argparse
import json
from pathlib import Path
import random
import time
import traceback
from contextlib import ExitStack
import numpy as np
import torch
from experiments.experiment import models, make_optimizer, open_bytes, cosine_lr, set_learning_rate, optimizer_step
from experiments.hierarchy_readiness import runtime
from experiments.input_pipeline import PinnedWindowLoader
from experiments.profiling import CallProxy


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().requires_grad_(value.requires_grad)
    if isinstance(value, tuple):return tuple(cpu_tree(v) for v in value)
    if isinstance(value, list):return [cpu_tree(v) for v in value]
    if isinstance(value, dict):return {k:cpu_tree(v) for k,v in value.items()}
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--recovery',type=Path,help='atomic diagnostic recovery bundle; otherwise latest bundle or legacy pair')
    parser.add_argument('--sync-from',type=int,default=9768)
    parser.add_argument('--target',type=int,default=9776)
    parser.add_argument('--snapshot-from',type=int,help='save region inputs on every step from this point through --stop')
    parser.add_argument('--sync-replay-backward',action='store_true',help='fence each captured backward node to distinguish result/selected/preparation/encoder')
    parser.add_argument('--stop',type=int,default=9777)
    a=parser.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    c=argparse.Namespace(**json.loads((a.run/'config.json').read_text()))
    torch.set_num_threads(c.cpu_threads);torch.manual_seed(c.seed)
    latest=a.run/'recovery/latest.json'
    recovery=a.recovery or (latest.parent/json.loads(latest.read_text())['path'] if latest.exists() else None)
    if recovery:
        state=torch.load(recovery,map_location='cpu',weights_only=False);weights=state['models']
    else:
        state=torch.load(a.run/'diagnostic_state.pt',map_location='cpu',weights_only=False)
        weights=torch.load(a.run/'weights.pt',map_location='cpu',weights_only=True)
    name,model=next(iter(models(c,torch.device('cuda')).items()))
    model.load_state_dict(weights[name]);model.train()
    opt=make_optimizer(model,c.lr,c.gate_lr_multiplier,c.tokenizer_lr_multiplier,
        c.gate_output_weight_decay,weight_decay=c.weight_decay)
    opt.load_state_dict(state['optimizers'][name]);graph=runtime(model,c)
    data=open_bytes(c.data,'train');loader=PinnedWindowLoader(data,c.batch_size,c.length,'cuda')
    batches=[json.loads(line) for line in (a.run/'batch_offsets.jsonl').read_text().splitlines()]
    batches=[r for r in batches if state['step']<r['step']<=a.stop]
    assert batches and batches[0]['step']==state['step']+1
    assert all(int(s['step'])==state['step'] for s in opt.state.values())
    assert all(s['step'].device.type=='cpu' for s in opt.state.values())
    report=dict(status='starting',checkpoint_step=state['step'],config=vars(c),
        note='Weights, optimizer and RNG restored; recorded batch offsets. CUDA graph residency is rebuilt, so BF16 trajectory can drift.',
        phase='setup',step=state['step'],sync_from=a.sync_from,target=a.target)
    log=(a.output/'events.jsonl').open('x',buffering=1)
    counts_log=(a.output/'token_counts.jsonl').open('x',buffering=1)
    step=state['step'];host_counts=torch.empty(c.batch_size,c.group_size,dtype=torch.int64,pin_memory=True)
    counts_step=None;began=time.perf_counter()

    def event(phase,**details):
        report.update(step=step,phase=phase)
        log.write(json.dumps(dict(step=step,phase=phase,seconds=time.perf_counter()-began,**details))+'\n')

    def fence(phase):
        event(phase+'/sync_begin');torch.cuda.synchronize();event(phase+'/sync_ok')

    def layout_call(*args,**kwargs):
        nonlocal counts_step
        result=layout(*args,**kwargs)
        # Queued before the model's existing metadata event; no new host wait.
        host_counts.copy_(result[0][1].sum(-1),non_blocking=True);counts_step=step
        return result

    def wrapped_region(region,label):
        def call(*args,**kwargs):
            if label=='selected':
                # The model's existing metadata event has completed by here.
                assert counts_step==step
                values=host_counts.tolist()
                counts_log.write(json.dumps(dict(step=step,counts=values,
                    max_count=max(max(v) for v in values),
                    mean_count=sum(map(sum,values))/(c.batch_size*c.group_size)))+'\n')
                if step>=a.sync_from:fence('upstream_and_preparation')
            if step==a.target or (a.snapshot_from is not None and step>=a.snapshot_from):
                event(label+'/snapshot_begin')
                slots=model.coarse_slots(kwargs['emission_count'],c.length,c.coarse_bucket_size)
                torch.save(dict(region=label,config=vars(c),model_state=cpu_tree(model.state_dict()),
                    args=cpu_tree(args),kwargs=cpu_tree(kwargs),slots=slots,
                    math=dict(autocast='bfloat16',matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                              cudnn_tf32=torch.backends.cudnn.allow_tf32)),a.output/f'{label}-{step}.pt')
                event(label+'/snapshot_end',slots=slots)
            before=region.cache.replays
            event(label+'/forward_begin',emission_count=kwargs.get('emission_count'))
            result=region(*args,**kwargs)
            event(label+'/forward_return',replayed=region.cache.replays>before,
                  captures=region.cache.captures,entries=len(region.cache.entries))
            if step>=a.sync_from:fence(label+'_forward')
            return result
        return CallProxy(region,call)

    layout=graph.layout;graph.layout=CallProxy(layout,layout_call)
    graph.selected=wrapped_region(graph.selected,'selected')
    graph.reward=wrapped_region(graph.reward,'reward')
    # Construction and checkpoint loading must not consume the resumed RNG.
    torch.set_rng_state(state['torch_rng_state']);random.setstate(state['python_rng_state'])
    numpy_rng=np.random.default_rng();numpy_rng.bit_generator.state=state['numpy_rng_state']
    torch.cuda.set_rng_state_all(state['cuda_rng_state_all'])
    event('restored',cuda_seed=torch.cuda.initial_seed(),cuda_offset=torch.cuda.default_generators[0].get_offset(),
          optimizer_steps=sorted({int(s['step']) for s in opt.state.values()}))
    stack=ExitStack()
    if a.sync_replay_backward:
        from experiments.replay_diagnostics import synchronize_replay_backwards
        def snapshot_preparation(label,owner,grads):
            if label=='PreparationRegion' and step==a.target:
                event('preparation/snapshot_begin')
                torch.save(dict(config=vars(c),step=step,region=label,
                    module_state=cpu_tree(owner.module.state_dict()),
                    inputs=cpu_tree(owner.static_inputs),grads=cpu_tree(grads)),a.output/f'preparation-{step}.pt')
                event('preparation/snapshot_end')
        stack.enter_context(synchronize_replay_backwards(a.output/'backward-nodes.jsonl',snapshot=snapshot_preparation))
    try:
        for batch in batches:
            step=batch['step']
            if step==a.sync_from:fence('critical_window_start')
            tokens=loader.load(batch['starts']);opt.zero_grad(set_to_none=True)
            set_learning_rate(opt,cosine_lr(step,c.cosine_schedule_steps or c.steps,c.lr,c.min_lr))
            if step==a.target or (a.snapshot_from is not None and step>=a.snapshot_from):
                fence('critical_batch_start')
                torch.save(dict(config=vars(c),step=step,model_state=cpu_tree(model.state_dict()),
                    optimizer=cpu_tree(opt.state_dict()),tokens=tokens.cpu(),torch_rng_state=torch.get_rng_state(),
                    cuda_rng_state_all=torch.cuda.get_rng_state_all()),a.output/(
                        'critical-before-step.pt' if a.snapshot_from is None else f'critical-before-step-{step}.pt'))
            event('forward_begin',cuda_offset=torch.cuda.default_generators[0].get_offset())
            with torch.autocast('cuda',dtype=torch.bfloat16):r=model(tokens,c.group_size,stage_backbone=graph)
            event('backward_begin');r['loss'].backward()
            if step>=a.sync_from:fence('backward')
            event('optimizer_begin');optimizer_step(model,opt,c.max_grad_norm)
            if step>=a.sync_from:fence('optimizer')
            if step%200==0 or step==state['step']+1 or step>=a.sync_from:
                event('metrics',ntp_nll=float(r['ntp_loss'].detach()),
                      cuda_offset=torch.cuda.default_generators[0].get_offset())
                print(json.dumps(dict(step=step,phase=report['phase'],elapsed_seconds=time.perf_counter()-began)),flush=True)
            del r;graph.step_boundary();loader.mark_consumed();report['completed_step']=step
        fence('finished');report['status']='passed';graph.clear();loader.close()
    except BaseException as error:
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc())
        print('FAIL',step,report['phase'],repr(error),flush=True)
        raise
    finally:
        stack.close()
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        log.close();counts_log.close()


if __name__=='__main__':main()
