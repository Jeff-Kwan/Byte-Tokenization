"""One compiled G2 hierarchy and its native adapter, reused across all checks.

The single workflow includes compilation under the runner's 600-second deadline.
Small native CUDA contracts share this process and do not compile more models.
"""
import copy
import json
from collections import defaultdict
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

pytestmark=pytest.mark.gpu
ANGLES=('outputs','gradients','optimizer','routing','replay','latent',
        'inference','checkpoint','native_cuda')


def native_reference(model):
    """Independent SDPA/segmented-pool oracle; never invokes Inductor."""
    from model.architecture.local_attention import LocalAttention
    from model.architecture.global_attention import GlobalAttention
    for module in model.modules():
        if hasattr(module,'fused_regions'):module.fused_regions=False
        if hasattr(module,'use_compile'):module.use_compile=False
        if isinstance(module,LocalAttention) and not isinstance(module,GlobalAttention):
            module.prepare=lambda *args:None
            def attention(q,k,v,*,block_mask=None,score_mod=None,
                          slopes=module.slopes,window=module.window):
                index=torch.arange(q.size(-2),device=q.device)
                delta=index[None,:]-index[:,None]
                bias=(slopes[:,None,None]*delta).masked_fill((delta>0)|(delta<=-window),-float('inf'))
                return F.scaled_dot_product_attention(q,k,v,attn_mask=bias)
            module.attention=attention
    model.__dict__.pop('_packed_byte_objective',None)
    model.__dict__.pop('_byte_objective_compiler',None)
    model.pooling[0].compile_preparation=False
    model.pooling[0]._attention=model.pooling[0]._segmented_attention
    if hasattr(model.merge,'backend'):model.merge.backend='native'
    model.optimize_routes=False
    return model


@pytest.fixture(scope='module')
def workflow(tmp_path_factory):
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable; GPU coverage was not executed')
    from experiments.tools.config import load_config,normalize_config
    from experiments.tools.model_factory import models
    from experiments.tools.optimizer import make_optimizer
    from experiments.tools.training_telemetry import TrainingTelemetry
    from model.runtime.execution import TrainingExecution
    torch.manual_seed(321)
    config=load_config(Path('configs/pg19-128d-fusion-co-modulation.json'))
    config.width=config.coarse_width=32
    config.head_dim=16
    config.length=384
    config.batch_size=config.group_size=2
    config.attention_window=32
    config.lambda_gate_confidence=.1
    config.latent_ntp='dense'
    config.latent_ntp_target='residual'
    config.lambda_latent_ntp=.1
    config=normalize_config(config)
    fast=next(iter(models(config,'cuda').values()))
    torch.nn.init.normal_(fast.gates[0].weight,std=.03)
    reference=native_reference(copy.deepcopy(fast))
    comparison_costs={}
    route_objective=reference._routing_objective
    # Hold detached RL returns identical: BF16 CE differences must not be
    # amplified into a different leave-one-out policy target in this comparison.
    reference._routing_objective=lambda costs,policies:route_objective(comparison_costs['costs'],policies)
    directory=tmp_path_factory.mktemp('native-gpu')
    tracker=TrainingTelemetry(directory/'ceiling.jsonl',model_name='native')
    fast.training_observer=tracker
    opts=[make_optimizer(m,1e-4,weight_decay=.1) for m in (reference,fast)]
    execution=TrainingExecution(fast,opts[1],config)
    adapter=execution.backbone
    errors=defaultdict(list);metrics={};worst_gradient=defaultdict(float)
    def require(condition,message):assert condition,message
    def check(angle,label,fn):
        try:fn()
        except AssertionError as error:errors[angle].append(f'{label}: {error}')
    def close(angle,label,a,b,**kw):
        check(angle,label,lambda:torch.testing.assert_close(a,b,**kw))
    tokens=torch.randint(256,(2,384),device='cuda')
    positions=torch.arange(384,device='cuda')
    base=torch.stack([((positions+shift)%4==0) for shift in range(2)])[None].expand(2,-1,-1).clone()
    larger=torch.stack([((positions+shift)%2==0) for shift in range(2)])[None].expand(2,-1,-1).clone()
    one=torch.zeros_like(base);one[:,:,-2]=True
    mixed=base.clone();mixed[1]=True
    cases=[('warm',base)]*6+[('larger',larger),('revisit',base),('one',one),
        ('off',torch.zeros_like(base)),('mixed',mixed),('rejected',torch.ones_like(base)),('revisit',base)]
    cases += [('capped',torch.ones_like(base))]*3+[('capped-zero',torch.ones_like(base))]
    capacities={'selected':set(),'reward':set()};order=[]
    # Observe existing host capacity metadata only, without extra GPU transfers.
    original_predict=adapter._predict
    def predict(role,*args,**kwargs):
        count=args[6]
        if fast.emission_ceiling_mode=='truncate':
            require(count<=int(config.length*fast.emission_ceiling),'uncapped predictor capacity request')
        capacities[role].add(fast.coarse_slots(count,config.length))
        order.append(role)
        return original_predict(role,*args,**kwargs)
    adapter._predict=predict
    try:
        for step,(name,masks) in enumerate(cases,1):
            if name=='capped' and fast.emission_ceiling_mode=='skip':
                # Completed prior backward: capture the new policy transform
                # without spending 64 model steps just to expire its cooldown.
                adapter.layout.clear()
            fast.emission_ceiling_mode=reference.emission_ceiling_mode=('truncate' if name.startswith('capped') else 'skip')
            tracker.ceiling_mode=fast.emission_ceiling_mode
            fast.emission_ceiling=reference.emission_ceiling=(.001 if name=='capped-zero' else .5)
            fast.load_state_dict(reference.state_dict())
            opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
            tracker.begin(step,[dict(batch_row=i,source_byte_offset=i*384) for i in range(2)])
            order.clear();outputs={}
            for label,model,opt in (('fast',fast,opts[1]),('reference',reference,opts[0])):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                    result=(execution(tokens,actions=(masks,)) if label=='fast' else model(tokens,2,actions=(masks,)))
                if label=='fast':comparison_costs['costs']=result['byte_costs'].detach()
                check('outputs',f'{step}/{name}/finite loss',lambda result=result:require(bool(torch.isfinite(result['loss'])),'nonfinite loss'))
                result['loss'].backward();outputs[label]=result
            actual,expected=outputs['fast'],outputs['reference']
            for key in ('loss','byte_loss','route_loss','byte_costs','latent_ntp_loss'):
                close('outputs',f'{step}/{name}/{key}',actual[key],expected[key],atol=.02,rtol=.02)
            close('latent',f'{step}/{name}/pairs',actual['latent_ntp_pairs'],expected['latent_ntp_pairs'],atol=0.,rtol=0.)
            check('routing',f'{step}/{name}/actions',lambda:require(torch.equal(actual['actions'][0],masks),'actions changed'))
            active=1 if name=='mixed' else 0 if name=='rejected' else 2
            check('routing',f'{step}/{name}/ceiling',lambda:require(actual['prediction_windows']==active,'incorrect active windows'))
            check('routing',f'{step}/{name}/order',lambda:require(order==(['selected','reward'] if active else []),f'incorrect native order {order}'))
            if name in ('off','capped-zero'):
                for module in (fast.pooling,fast.stages[1]):
                    check('gradients',f'{name}/unused coarse',lambda module=module:require(all(p.grad is None for p in module.parameters()),'unused coarse parameters acquired gradients'))
            if name in ('off','one','rejected','capped-zero'):
                check('latent',name+'/unused predictor',lambda:require(all(p.grad is None for p in fast.latent_predictor.parameters()),'predictor grad=None changed'))
            else:
                check('latent',name+'/predictor used',lambda:require(any(p.grad is not None for p in fast.latent_predictor.parameters()),'predictor did not train'))
            for (pname,p),q in zip(reference.named_parameters(),fast.parameters()):
                check('gradients',f'{step}/{name}/{pname}/None',lambda p=p,q=q:require((p.grad is None)==(q.grad is None),'gradient participation mismatch'))
                if p.grad is not None and q.grad is not None:
                    delta=float((p.grad.float()-q.grad.float()).norm());norm=float(p.grad.float().norm())
                    worst_gradient[pname.split('.')[0]]=max(worst_gradient[pname.split('.')[0]],delta/max(norm,1e-8))
                    check('gradients',f'{step}/{name}/{pname}',lambda delta=delta,norm=norm:require(delta<=1e-4+.08*norm,f'gradient norm error {delta} against {norm}'))
            for opt in opts:opt.step()
            for (pname,p),q in zip(reference.named_parameters(),fast.parameters()):
                check('optimizer',f'{step}/{name}/{pname}/finite',lambda q=q:require(bool(torch.isfinite(q).all()),'nonfinite parameters'))
                left,right=opts[0].state.get(p,{}),opts[1].state.get(q,{})
                check('optimizer',f'{step}/{name}/{pname}/participation',lambda left=left,right=right:require(left.keys()==right.keys(),'optimizer state participation mismatch'))
                if 'step' in left:close('optimizer',pname+'/step',left['step'],right['step'],rtol=0.,atol=0.)
                for key in ('exp_avg','exp_avg_sq'):
                    if key in right:
                        check('optimizer',pname+'/'+key+'/finite',lambda right=right,key=key:require(bool(torch.isfinite(right[key]).all()),'nonfinite optimizer state'))
            del result,actual,expected,outputs
            execution.finish_step()
            if step in (6,len(cases)):print(f'GPU native workflow: {step}/{len(cases)} ({name})',flush=True)
        stats=execution.stats();metrics['replay']=stats
        for key in ('upstream','preparation','layout','result'):
            check('replay',key,lambda key=key:require(stats[key]['hits']>0,f'{key} never replayed'))
        for role in capacities:
            check('replay',role+'/128-token capacities',lambda role=role:require({0,128,256}<=capacities[role],str(capacities[role])))
        check('replay','native default',lambda:require(stats['backend']=='native-variable' and not hasattr(adapter,'allocation') and not hasattr(adapter,'residency'),'retired scheduler instantiated'))
        check('routing','ceiling telemetry',lambda:require(tracker.summary()['windows_skipped']==3,'expected one mixed and two fully rejected windows'))
        check('routing','capped telemetry',lambda:require(tracker.summary()['windows_capped']==8 and tracker.summary()['emissions_removed']>0,'capped windows were skipped or not observed'))
        check('replay','truncation replay',lambda:require(any(key[-1]=='truncate' for key in adapter.layout.graphs),'truncation policy never captured'))
        metrics['gradients']=dict(worst_relative_by_module=dict(worst_gradient))
        metrics['native_capacities']={k:sorted(v) for k,v in capacities.items()}
        check('replay','whole downstream compiled',lambda:require(bool(adapter.region.compiler.variants),'downstream compiler unused'))
        for block in fast.stages[0]:
            check('replay','actual block compiled',lambda block=block:require(bool(block._compiled_forward.variants),'production compiler unused'))
        # Evaluation deliberately uses the same native reference, avoiding a
        # second inference compiler context and another model/architecture.
        reference._routing_objective=route_objective;reference.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            changed=tokens.clone();changed[:,192:]=(changed[:,192:]+31)%256
            a=reference(tokens,2,actions=(base,));b=reference(changed,2,actions=(base,))
        close('inference','causal prefix',a['logits'][...,:192,:],b['logits'][...,:192,:],rtol=0.,atol=0.)
        check('inference','threshold default',lambda:require(reference._inference_threshold('auto')==.5,'threshold changed'))
        snapshot=directory/'checkpoint.pt'
        torch.save(dict(model=fast.state_dict(),optimizer=opts[1].state_dict(),rng=torch.cuda.get_rng_state()),snapshot)
        saved=torch.load(snapshot,weights_only=True);fast.load_state_dict(saved['model']);opts[1].load_state_dict(saved['optimizer'])
        for name,value in fast.state_dict().items():close('checkpoint',name,value,saved['model'][name],rtol=0.,atol=0.)
        torch.cuda.set_rng_state(saved['rng']);sample=torch.rand(16,device='cuda')
        torch.cuda.set_rng_state(saved['rng']);close('checkpoint','RNG',sample,torch.rand_like(sample),rtol=0.,atol=0.)
        native_cuda_controls(check,close,require,metrics)
        torch.cuda.synchronize()
    finally:
        tracker.flush();execution.close()
    (directory/'report.json').write_text(json.dumps(dict(metrics=metrics,errors=errors),indent=2,default=str)+'\n')
    print('GPU per-module report:',directory/'report.json',flush=True)
    return errors


def native_cuda_controls(check,close,require,metrics):
    """Small CUDA-only contracts. No Inductor compilation, matrices or stress."""
    from cuda_runtime.capture import capture_autograd
    from cuda_runtime.staging import OutputRegistry
    from model.runtime.baseline import StaticBaselineStep
    from model.runtime.routing import restore_route_costs
    producer_module=torch.nn.Linear(8,8).cuda()
    producer=capture_autograd(producer_module,(torch.randn(2,8,device='cuda',requires_grad=True),))
    x=torch.randn(2,8,device='cuda',requires_grad=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):y=producer(x)
    registry=OutputRegistry();registry.publish(y,producer,0)
    consumer_module=torch.nn.Linear(8,4).cuda()
    consumer=capture_autograd(consumer_module,(y,),registry.borrow((y,)))
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):z=consumer(y)
    try: producer(x)
    except RuntimeError: pass
    else: check('native_cuda','live producer overwrite',lambda:require(False,'overwrite guard failed'))
    z.sum().backward()
    native_x=x.detach().clone().requires_grad_()
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        consumer_module(producer_module(native_x)).sum().backward()
    close('native_cuda','borrowed chain input gradient',x.grad,native_x.grad,rtol=.02,atol=.002)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):producer(x).sum().backward()
    # Exact route assembly preserves copied cost payloads without deduplication.
    selected=torch.tensor([1.,-0.,float('inf'),float('nan')],device='cuda').view(1,1,4)
    reward=selected.flip(-1).repeat(2,1,1)
    restored=restore_route_costs(selected,reward)
    check('native_cuda','exact reward gather',lambda:require(torch.equal(restored.view(torch.int32),torch.cat((selected,reward.reshape(1,2,4)),1).view(torch.int32)), 'restored payload changed'))
    class TinyBaseline(torch.nn.Module):
        gates=()
        def __init__(self):super().__init__();self.readout=torch.nn.Linear(8,4)
        def forward(self,tokens,group=1):
            loss=self.readout(tokens).float().square().mean()
            return dict(loss=loss,byte_loss=loss.detach())
    native=TinyBaseline().cuda();fast=copy.deepcopy(native)
    opts=[torch.optim.AdamW(m.parameters(),lr=1e-4,fused=True,capturable=True) for m in (native,fast)]
    x=torch.randn(2,3,8,device='cuda')
    replay=StaticBaselineStep(fast,fast,opts[1],x)
    for _ in range(2):
        opts[0].zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):expected=native(x)['loss']
        expected.backward();opts[0].step();actual=replay(x)['loss']
        close('native_cuda','static step loss',actual,expected,rtol=0.,atol=0.)
        for p,q in zip(native.parameters(),fast.parameters()):
            close('native_cuda','static step update',p,q,rtol=0.,atol=0.)
            for key in ('step','exp_avg','exp_avg_sq'):close('native_cuda','static AdamW',opts[0].state[p][key],opts[1].state[q][key],rtol=0.,atol=0.)
    metrics['native_cuda']=dict(static_steps=replay.calls)


@pytest.mark.parametrize('angle',ANGLES)
def test_native_hierarchy(workflow,angle):
    assert not workflow[angle], '\n'.join(workflow[angle])
