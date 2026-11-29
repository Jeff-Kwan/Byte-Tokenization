"""Matched-state, separate-process PG19 bf16 gradient and AdamW verification.

Reference and optimized processes never retain each other's CUDA graph pools.
Every comparison update starts from the exact reference-before CPU snapshot.
The reference uses the corrected anchored routing centering in model.routed.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.experiment import models,make_optimizer,open_bytes,book_windows,windows,set_learning_rate
from experiments.backbone_graph import AttentionBackboneGraphs
from experiments.region_graph import WholeModelGraphs

# Existing matched-state bf16 limits: tests/test_single_route_ntp.py.
LIMITS=dict(cost_atol=.02,cost_rtol=.01,gradient_atol=2e-4,gradient_rtol=.02,
            gradient_relative_l2=.02,parameter_max_absolute=.0021,moment_relative_l2=.04)
CASE_NAMES=('partial','identical','unique','all_off','all_emit')


def cpu_snapshot(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu_snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return copy.deepcopy(value)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending.pt');torch.save(value,temporary);temporary.replace(path)


def report(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.pending.json');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def route_cases(base):
    """Fixed B/G/T data; unequal multiplicities and an unfinished byte suffix."""
    if base.ndim!=3 or base.size(1)!=8 or base.dtype!=torch.bool:raise ValueError('Expected Boolean B×8×T boundary samples')
    base=base.clone();base[...,-min(32,base.size(-1)):]=False
    partial=base.clone()
    patterns=[[0,0,0,1,1,2,2,2],[0,0,0,0,0,0,1,1],
              [0,0,0,0,1,1,1,1],[0,1,2,2,2,3,3,3]]
    for row in range(base.size(0)):partial[row]=base[row,patterns[row%len(patterns)]]
    return dict(partial=partial,identical=base[:,:1].expand_as(base).clone(),unique=base,
                all_off=torch.zeros_like(base),all_emit=torch.ones_like(base))


def vector_error(candidate,reference):
    if candidate.shape!=reference.shape:return dict(shape=list(candidate.shape),reference_shape=list(reference.shape),relative_l2=None)
    a,b=candidate.double().flatten(),reference.double().flatten()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return dict(finite=False,relative_l2=None,max_absolute=None)
    na,nb=float(a.norm()),float(b.norm());delta=float((a-b).norm())
    return dict(finite=True,norm=na,reference_norm=nb,difference_norm=delta,
                relative_l2=delta/nb if nb else (0. if delta==0 else None),
                max_absolute=float((a-b).abs().max()) if a.numel() else 0.,
                cosine=float(torch.dot(a,b)/(na*nb)) if na and nb else None)


def compare(reference,candidate):
    failures=[];measurements={}
    def fail(message):failures.append(message)
    if candidate['scalars'].keys()!=reference['scalars'].keys():fail('Scalar key mismatch')
    for name,expected in reference['scalars'].items():
        if name not in candidate['scalars']:continue
        value=candidate['scalars'][name]
        if not math.isfinite(value) or not math.isfinite(expected):fail('Nonfinite scalar '+name);continue
        delta=abs(value-expected);measurements[name+'_absolute']=delta
        tolerance=(2e-5+.02*abs(expected)) if name=='route_loss' else (.02+.01*abs(expected))
        if delta>tolerance:fail(f'{name} exceeds tolerance: {delta}')
    try:torch.testing.assert_close(candidate['costs'],reference['costs'],atol=LIMITS['cost_atol'],rtol=LIMITS['cost_rtol'])
    except AssertionError as error:fail('Byte costs: '+str(error)[:300])
    measurements['costs']=vector_error(candidate['costs'],reference['costs'])
    ga=[];gb=[]
    if candidate['gradients'].keys()!=reference['gradients'].keys():fail('Parameter gradient key mismatch')
    for name,expected in reference['gradients'].items():
        if name not in candidate['gradients']:continue
        actual=candidate['gradients'][name]
        if (actual is None)!=(expected is None):fail('Gradient None mismatch: '+name);continue
        if actual is None:continue
        if not bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()):fail('Nonfinite gradient: '+name)
        if actual.shape==expected.shape:ga.append(actual.flatten());gb.append(expected.flatten())
        try:torch.testing.assert_close(actual,expected,atol=LIMITS['gradient_atol'],rtol=LIMITS['gradient_rtol'])
        except AssertionError as error:fail('Gradient '+name+': '+str(error)[:200])
    if ga:
        measurements['gradient']=vector_error(torch.cat(ga),torch.cat(gb))
        relative=measurements['gradient']['relative_l2']
        if relative is None or relative>=LIMITS['gradient_relative_l2']:fail('Global gradient relative L2 exceeds existing bf16 limit')
    actual_weights=candidate['after']['weights'];expected_weights=reference['after']['weights']
    if actual_weights.keys()!=expected_weights.keys():fail('Parameter key mismatch')
    pa=[];pb=[]
    for name,expected in expected_weights.items():
        if name not in actual_weights:continue
        actual=actual_weights[name]
        if actual.shape!=expected.shape:fail('Parameter shape mismatch '+name);continue
        pa.append(actual.flatten());pb.append(expected.flatten())
    if pa:
        measurements['parameters']=vector_error(torch.cat(pa),torch.cat(pb))
        difference=measurements['parameters']['max_absolute']
        if difference is None or difference>=LIMITS['parameter_max_absolute']:fail('AdamW parameter max difference exceeds existing bf16 limit')
    actual_optimizer=candidate['after']['optimizer'];expected_optimizer=reference['after']['optimizer']
    if actual_optimizer['param_groups']!=expected_optimizer['param_groups']:fail('AdamW parameter group mismatch')
    actual_state=actual_optimizer['state'];expected_state=expected_optimizer['state']
    if actual_state.keys()!=expected_state.keys():fail('AdamW initialized-state key mismatch')
    for key,state in expected_state.items():
        if key in actual_state and actual_state[key].keys()!=state.keys():fail('AdamW state field mismatch '+str(key))
    for field in ['exp_avg','exp_avg_sq']:
        va=[];vb=[]
        for key,state in expected_state.items():
            if key not in actual_state:continue
            if (field in state)!=(field in actual_state[key]):fail(f'AdamW {field} presence mismatch {key}');continue
            if field in state:
                actual=actual_state[key][field];expected=state[field]
                if actual.shape!=expected.shape:fail(f'AdamW {field} shape mismatch {key}');continue
                va.append(actual.flatten());vb.append(expected.flatten())
        if va:
            error=vector_error(torch.cat(va),torch.cat(vb));measurements[field]=error
            if error['relative_l2'] is None or error['relative_l2']>=LIMITS['moment_relative_l2']:fail(f'AdamW {field} relative L2 exceeds existing bf16 limit')
    for key,state in expected_state.items():
        if key in actual_state and 'step' in state and not torch.equal(actual_state[key].get('step',torch.tensor(-1)),state['step']):fail('AdamW step mismatch '+str(key))
    measurements['passed']=not failures;measurements['failures']=failures
    return measurements


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--layout',choices=['baseline','hierarchy'],required=True)
    p.add_argument('--phase',choices=['all','seed','reference','repeat','optimized','compare'],default='all')
    p.add_argument('--checkpoint')
    p.add_argument('--output',required=True,help='New or resumable ignored verification directory')
    p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--warmup-per-case',type=int,default=8)
    p.add_argument('--coarse-cache',type=int,default=2)
    p.add_argument('--reward-admission-hits',type=int)
    p.add_argument('--deterministic',action='store_true',help='Strict deterministic kernel policy; fail on unsupported operations, without changing dtype/model/optimizer')
    a=p.parse_args(argv)
    if a.coarse_cache<0 or (a.reward_admission_hits is not None and a.reward_admission_hits<1):p.error('Nonnegative coarse cache and positive reward admission hits required')
    if a.repeats<1 or a.warmup_per_case<4:p.error('Positive repeats and at least 4 capture warmups per case required')
    if a.checkpoint is None:
        a.checkpoint=('runs/pg19-2ep/baseline-4/weights.pt' if a.layout=='baseline' else
                      'runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic/weights-step-20000.pt')
    return a


def configure_backend(args):
    if args.deterministic:
        if torch.cuda.is_initialized():raise RuntimeError('Deterministic workspace policy must be configured before CUDA initialization')
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True,warn_only=False)


def setup(args):
    source=Path('runs/pg19-2ep/baseline-4' if args.layout=='baseline' else 'runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic')
    config=argparse.Namespace(**json.loads((source/'config.json').read_text()))
    config.layers_per_scale=[[4]] if args.layout=='baseline' else [[2,2]]
    config.batch_size=8;config.length=32768;config.group_size=8;config.width=64;config.head_dim=32
    config.attention_window=128;config.mlp_ratio=4;config.post_fine_layers=0
    config.pooling='projected-residual-attention';config.scale_integration='film'
    config.single_route_ntp=config.deduplicate_routes=args.layout=='hierarchy';config.compile=True
    torch.manual_seed(args.seed)
    name='4' if args.layout=='baseline' else '2-2'
    model=models(config,torch.device('cuda'))[name].train()
    model.load_state_dict(torch.load(args.checkpoint,map_location='cuda',weights_only=True)[name])
    torch.set_num_threads(1)
    model.optimize_routes=args.phase=='optimized'
    optimizer=make_optimizer(model,.001,1.)
    if args.phase=='optimized' and args.layout=='baseline':runtime=WholeModelGraphs(model)
    else:runtime=AttentionBackboneGraphs(model,args.coarse_cache if args.phase=='optimized' else 2,reward_replay=args.layout=='hierarchy',routing_replay=args.layout=='hierarchy',
                    coarse_bucket_size=4096,reward_cache=16,reward_cache_gib=16.,bucket_reward_rows=True,
                    selected_replay=args.phase=='optimized' and args.layout=='hierarchy',
                    reward_admission_hits=args.reward_admission_hits if args.phase=='optimized' else None)
    return config,name,model,optimizer,runtime


def make_fixtures(args,config):
    path=Path(args.output)/'fixtures.pt'
    if path.exists():return torch.load(path,map_location='cpu',weights_only=True)
    data=open_bytes(config.data,'train');starts=list(book_windows(config.data,'train',len(data),32768,drop_tails=True))
    rng=np.random.default_rng(args.seed+101)
    selected=[rng.choice(starts,8,replace=False).tolist() for _ in CASE_NAMES]
    generator=torch.Generator().manual_seed(args.seed+102)
    cases=route_cases(torch.rand((8,8,32768),generator=generator)<.25)
    fixtures=dict(tokens={name:windows(data,batch,32768,torch.device('cpu')) for name,batch in zip(CASE_NAMES,selected)},
                  masks=cases,starts=selected,seed=args.seed,case_names=list(CASE_NAMES))
    save(path,fixtures);return fixtures


def state(model,optimizer):return dict(weights=cpu_snapshot(model.state_dict()),optimizer=cpu_snapshot(optimizer.state_dict()))


def restore(model,optimizer,snapshot,lr):
    model.load_state_dict(snapshot['weights']);optimizer.load_state_dict(copy.deepcopy(snapshot['optimizer']))
    set_learning_rate(optimizer,lr);optimizer.zero_grad(set_to_none=True)


def forward(args,model,runtime,tokens,masks):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        if args.phase=='optimized' and args.layout=='baseline':return runtime(tokens)
        return model(tokens,8,actions=(masks,) if args.layout=='hierarchy' else None,stage_backbone=runtime)


def update(args,model,optimizer,runtime,tokens,masks):
    optimizer.zero_grad(set_to_none=True)
    result=forward(args,model,runtime,tokens,masks)
    result['loss'].backward()
    gradients={name:cpu_snapshot(parameter.grad) for name,parameter in model.named_parameters()}
    scalars={key:float(result[key].detach()) for key in ['loss','byte_loss','route_loss','ntp_loss'] if key in result}
    costs=cpu_snapshot(result.get('byte_costs'))
    del result
    if costs is None:
        # Compact baseline replay exposes only the loss; its default evaluation
        # contract is independently checked at the same pre-update weights.
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            diagnostic=model(tokens,8)
        costs=cpu_snapshot(diagnostic['byte_costs']);del diagnostic
    optimizer.step()
    return dict(scalars=scalars,costs=costs,gradients=gradients,after=state(model,optimizer),
                baseline_cost_note='Baseline compact replay costs are a separate no-grad diagnostic; scalar loss and gradients come from the captured path.')


def worker(args):
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    try:config,name,model,optimizer,runtime=setup(args)
    except Exception as error:
        report(root/f'{args.phase}-failure.json',dict(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'failed',
               error=repr(error),stage='model, checkpoint, optimizer or replay setup',arguments=vars(args),
               configuration=dict(layout=args.layout,batch_size=8,length=32768,group_size=8,width=64,head_dim=32,
                                  attention_window=128,mlp_ratio=4,pooling='projected-residual-attention',scale_integration='film',precision='bf16')))
        raise
    fixture=make_fixtures(args,config)
    tensors={case:(fixture['tokens'][case].cuda(),fixture['masks'][case].cuda()) for case in CASE_NAMES}
    source_paths=[Path(__file__),Path('experiments/experiment.py'),Path('experiments/region_graph.py'),Path('experiments/backbone_graph.py'),Path('experiments/policy_graph.py'),*sorted(Path('model').glob('*.py'))]
    provenance=dict(arguments=vars(args),configuration=vars(config),precision='bf16 autocast',batch=8,length=32768,requested_group=8,
                    native_group=1 if args.layout=='baseline' else 8,optimizer='Existing make_optimizer AdamW; LR.001 gate multiplier1',
                    checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                    corrected_reference='Shared anchored leave-one-out centering; all arms preserve full original G8 multiplicities',
                    backend_policy=dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                                        deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                                        cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG')))
    report(root/f'{args.phase}-provenance.json',provenance)
    try:
        if args.phase=='seed':
            if (root/'seed.pt').exists():return
            # Three genuine reference updates establish nonzero momentum before
            # all-off/zero-gate cases test skip-vs-zero optimizer semantics.
            for case in ['partial','unique','partial']:
                tokens,masks=tensors[case]
                optimizer.zero_grad(set_to_none=True);result=forward(args,model,runtime,tokens,masks)
                result['loss'].backward();optimizer.step();del result
            save(root/'seed.pt',state(model,optimizer))
            report(root/'manifest.json',dict(layout=args.layout,configuration=vars(config),checkpoint=args.checkpoint,
                   cases=list(CASE_NAMES),repeats=args.repeats,steps=len(CASE_NAMES)*args.repeats,
                   seeds=dict(model=args.seed,data=args.seed+101,masks=args.seed+102),training_starts=fixture['starts'],
                   limits=LIMITS,limits_source='tests/test_single_route_ntp.py::test_split_bf16_replay_matches_eager',
                   note='No historical AdamW states: all arms share controlled nonzero seed state. Baseline uses five changing token batches and native one-route NTP.'))
            return
        seed=torch.load(root/'seed.pt',map_location='cpu',weights_only=True)
        restore(model,optimizer,seed,0.)
        for case in CASE_NAMES:
            tokens,masks=tensors[case]
            for _ in range(args.warmup_per_case):
                optimizer.zero_grad(set_to_none=True);result=forward(args,model,runtime,tokens,masks)
                result['loss'].backward();optimizer.step();del result
        torch.cuda.synchronize()
        restore(model,optimizer,seed,.001)
        for index,case in enumerate([case for case in CASE_NAMES for _ in range(args.repeats)]):
            destination=root/args.phase/f'step-{index:02d}.pt'
            if args.phase=='reference':save(root/'reference'/f'before-{index:02d}.pt',state(model,optimizer))
            else:restore(model,optimizer,torch.load(root/'reference'/f'before-{index:02d}.pt',map_location='cpu',weights_only=True),.001)
            tokens,masks=tensors[case];row=update(args,model,optimizer,runtime,tokens,masks);row.update(case=case,index=index)
            save(destination,row)
            print(args.phase,index,case,'loss',row['scalars']['loss'],flush=True)
        report(root/f'{args.phase}-complete.json',dict(status='completed',steps=index+1,replay=runtime.stats(),
                  peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
    except Exception as error:
        report(root/f'{args.phase}-failure.json',dict(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'failed',
               error=repr(error),configuration=vars(config),replay=runtime.stats(),
               peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30))
        raise
    finally:runtime.clear()


def compare_files(args):
    root=Path(args.output);manifest=json.loads((root/'manifest.json').read_text());comparisons={}
    provenance={phase:json.loads((root/f'{phase}-provenance.json').read_text()) for phase in ['reference','repeat','optimized']}
    for phase in ['repeat','optimized']:
        for field in ['sources','checkpoint_sha256','configuration','backend_policy']:
            if provenance[phase].get(field)!=provenance['reference'].get(field):raise ValueError(f'{field} changed between reference and {phase}; rerun all arms with the same source/configuration')
    for arm in ['repeat','optimized']:
        rows=[]
        for index in range(manifest['steps']):
            reference=torch.load(root/'reference'/f'step-{index:02d}.pt',map_location='cpu',weights_only=True)
            candidate=torch.load(root/arm/f'step-{index:02d}.pt',map_location='cpu',weights_only=True)
            row=compare(reference,candidate);row.update(index=index,case=reference['case']);rows.append(row)
        comparisons[arm]=dict(passed=all(r['passed'] for r in rows),steps=rows)
    report(root/'comparison.json',dict(layout=args.layout,limits=LIMITS,comparisons=comparisons,
            caveat='Separate-process reference repetition establishes numerical variability. No tolerance was relaxed based on results. Matched-state one-step comparisons do not imply bitwise long-run optimizer trajectories.'))
    print(json.dumps(dict(layout=args.layout,passed={arm:r['passed'] for arm,r in comparisons.items()})),flush=True)
    if not all(r['passed'] for r in comparisons.values()):raise SystemExit(1)


def main():
    args=parse_args();configure_backend(args)
    if args.phase=='all':
        root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
        for phase in ['seed','reference','repeat','optimized','compare']:
            command=[sys.executable,'-u','-m','experiments.verify_optimized_pg19','--layout',args.layout,'--phase',phase,
                     '--checkpoint',args.checkpoint,'--output',args.output,'--seed',str(args.seed),
                     '--repeats',str(args.repeats),'--warmup-per-case',str(args.warmup_per_case),'--coarse-cache',str(args.coarse_cache)]
            if args.reward_admission_hits is not None:command+=['--reward-admission-hits',str(args.reward_admission_hits)]
            if args.deterministic:command+=['--deterministic']
            with (root/f'{phase}.console.log').open('w') as log:
                result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise SystemExit(f'{phase} failed with exit code {result.returncode}; see {root/phase}.console.log')
    elif args.phase=='compare':compare_files(args)
    else:
        try:worker(args)
        except Exception as error:
            path=Path(args.output)/f'{args.phase}-failure.json'
            if not path.exists():
                failure=dict(status='oom' if isinstance(error,torch.OutOfMemoryError) else 'failed',error=repr(error),arguments=vars(args),
                             configuration=dict(layout=args.layout,batch_size=8,length=32768,group_size=8,width=64,head_dim=32,
                                                attention_window=128,mlp_ratio=4,pooling='projected-residual-attention',scale_integration='film',precision='bf16'))
                if torch.cuda.is_initialized():failure.update(peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
                report(path,failure)
            raise


if __name__=='__main__':main()
