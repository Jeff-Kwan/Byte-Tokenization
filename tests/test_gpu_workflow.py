"""One compiled G3 hierarchy, reused for all integration observations.

The reference uses dense native attention and never invokes torch.compile.
Standalone native CUDA controls run in this same process without new models being
compiled. The external runner includes collection, compilation and teardown in
its ten-minute deadline.
"""
import copy
import json
from collections import defaultdict

import pytest
import torch
from torch.nn import functional as F

pytestmark = pytest.mark.gpu
ANGLES = ('outputs', 'gradients', 'optimizer', 'routing', 'replay',
          'shared_provider', 'native_variable', 'inference', 'checkpoint', 'native_cuda')


def native_reference(model):
    """Independent dense SWA and segmented pooling; no compiler dispatch."""
    from model.architecture.local_attention import LocalAttention
    from model.architecture.global_attention import GlobalAttention
    for module in model.modules():
        if hasattr(module, 'fused_regions'): module.fused_regions = False
        if hasattr(module, 'use_compile'): module.use_compile = False
        if isinstance(module, LocalAttention) and not isinstance(module, GlobalAttention):
            module.prepare = lambda *args: None
            def attention(q, k, v, *, block_mask=None, score_mod=None,
                          slopes=module.slopes, window=module.window):
                index = torch.arange(q.size(-2), device=q.device)
                delta = index[None, :] - index[:, None]
                bias = slopes[:, None, None] * delta
                bias = bias.masked_fill((delta > 0) | (delta <= -window), -float('inf'))
                return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            module.attention = attention
    model.__dict__.pop('_packed_byte_objective', None)
    model.__dict__.pop('_byte_objective_compiler', None)
    pool = model.pooling[0]
    pool.compile_preparation = False
    pool._attention = pool._segmented_attention
    model.merge.backend = 'native'
    return model


@pytest.fixture(scope='module')
def workflow(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable; GPU coverage was not executed')
    from experiments.tools.config import load_config
    from experiments.tools.model_factory import models
    from experiments.tools.optimizer import make_optimizer
    from model.runtime.backbone_graph import AttentionBackboneGraphs
    from experiments.tools.training_telemetry import TrainingTelemetry
    from pathlib import Path
    torch.manual_seed(321)
    config = load_config(Path('configs/pg19-128d-fusion-flex.json'))
    # One small architecture with every production region: SWA encoder/decoder,
    # two global RoPE blocks, Flex pool/fusion, byte head, G3 NTP/RL and penalties.
    config.width = config.coarse_width = 32
    config.head_dim = 16
    config.length = 128
    config.batch_size = 2
    config.attention_window = 32
    config.coarse_bucket_size = 32
    config.lambda_gate_confidence = .1
    fast = next(iter(models(config, 'cuda').values()))
    torch.nn.init.normal_(fast.gates[0].weight, std=.03)
    reference = native_reference(copy.deepcopy(fast))
    reference.optimize_routes = False
    # Compare differentiation at identical detached RL returns. Tiny BF16 CE
    # differences otherwise get amplified by leave-one-out reward centering;
    # output/cost agreement remains checked independently below.
    comparison_costs = {}
    route_objective = reference._routing_objective
    reference._routing_objective = lambda costs, policies: route_objective(comparison_costs['costs'], policies)
    directory = tmp_path_factory.mktemp('shared-gpu')
    from model.runtime.replay_costs import artifact_identity
    protocol = 'reward-first-shared-training-v1'
    def make_graph(shared):
        # Both protocols use this same compiled model and native reference.
        # Frozen correctness proxies are deliberately free to capture; this is
        # not calibration or a claim about their real execution costs.
        costs = directory/('shared-costs.json' if shared else 'separate-costs.json')
        anchor = dict(capacity=(2,128,64), native_ms=1., replay_ms=.5,
                      capture_ms=0., retire_ms=0.)
        if shared:
            anchor['roles'] = dict(ntp=dict(native_ms=1., replay_ms=.5),
                                   reward=dict(native_ms=.5, replay_ms=.25))
        values = dict(status='measured', **artifact_identity(fast),
            scope='correctness-only frozen proxies; no timing or calibration',
            regions={'selected': anchor} if shared else
                {name:dict(anchor) for name in ('selected','reward')})
        if shared:
            values['execution_protocol'] = protocol
        costs.write_text(json.dumps(values))
        adapter = AttentionBackboneGraphs(fast, 2 if shared else 1,
            selected_replay=True, reward_replay=True, coarse_bucket_size=32,
            reward_cache=1, reward_admission_hits=2, reward_cache_gib=1.,
            replay_costs=costs, replay_horizon=100, shared_downstream=shared)
        # Only the small fixed-region tracker is shortened. The economic
        # four-in-32 admission itself stays intact and is covered on CPU.
        caches = [adapter.upstream.cache, adapter.upstream.preparation_cache,
                  adapter.layout.cache, adapter.result.cache]
        if adapter.reward is not None:
            caches.append(adapter.reward.cache)
        for cache in caches:
            cache.demand.admission_hits = 2
            cache.demand.cooldown = 0
        return adapter
    tracker = TrainingTelemetry(directory/'ceiling.jsonl', model_name='shared')
    fast.training_observer = tracker
    optimizers = [make_optimizer(m, 1e-4, weight_decay=.1) for m in (reference, fast)]
    errors = defaultdict(list)
    metrics = defaultdict(dict)
    def check(angle, label, fn):
        try: fn()
        except AssertionError as error: errors[angle].append(f'{label}: {error}')
    def require(condition, message):
        assert condition, message
    def close(angle, label, a, b, **kwargs):
        check(angle, label, lambda: torch.testing.assert_close(a, b, **kwargs))
    tokens = torch.randint(256, (2, 128), device='cuda')
    positions = torch.arange(128, device='cuda')
    base = torch.stack([((positions + shift) % 8 == 0) for shift in range(3)])[None].expand(2,-1,-1).clone()
    partial = base.clone(); partial[:,2] = partial[:,1]
    larger = torch.stack([((positions + shift) % 3 == 0) for shift in range(3)])[None].expand(2,-1,-1).clone()
    mixed = base.clone(); mixed[1] = True
    # Keep both initial predictor requests available after the paired plan is
    # admitted; changing reward rows immediately would strand its exact opportunity.
    cases = [('warm', base)]*7 + [('partial', partial)]*2 + [('larger', larger)]*6 + [('revisit', base)]*2 + [('mixed', mixed), ('off', torch.zeros_like(base)), ('rejected', torch.ones_like(base))]
    # A reward-only larger bucket must be prepared as a full training graph
    # before the NTP route needs that bucket. No second architecture is compiled.
    reward_lead = base.clone()
    reward_lead[:, 1:] = larger[:, 1:]
    shared_cases = [('warm', base)]*5 + [('reward_lead', reward_lead)]*5 + \
        [('larger', larger)]*2 + [('revisit', base)]*2 + \
        [('mixed', mixed), ('off', torch.zeros_like(base)), ('rejected', torch.ones_like(base))]
    worst_gradient = defaultdict(float)
    worst_moment = defaultdict(float)
    reward_copies = []
    graph = None
    try:
        for phase, phase_cases in (('separate', cases), ('shared', shared_cases),
                                  ('native', [('warm',base)]*4 + [('larger',larger), ('off',torch.zeros_like(base)), ('mixed',mixed), ('rejected',torch.ones_like(base)), ('revisit',base)])):
            shared = phase == 'shared'
            if phase == 'native':
                from model.runtime.native_variable import NativeVariableRegions
                graph = NativeVariableRegions(fast)
            else:
                graph = make_graph(shared)
            phase_tokens = tokens.repeat(1,3) if phase == 'native' else tokens
            if phase == 'native':phase_cases = [(label, masks.repeat(1,1,3)) for label,masks in phase_cases]
            before_skips = tracker.summary()['windows_skipped']
            if shared:
                check('shared_provider', 'production dispatch', lambda: require(
                    graph.shared_downstream and graph.selected is graph.downstream and graph.reward is None,
                    'fixed-batch training did not select the single shared provider family'))
                original_reward = graph.downstream.reward
                def copied_reward(*args, **kwargs):
                    # At most G-1 tiny B-row detached cost copies survive this
                    # step. Never retain a provider owner or differentiable output.
                    value = original_reward(*args, **kwargs)
                    reward_copies.append((value, value.clone()))
                    return value
                graph.downstream.reward = copied_reward
            for step, (name, masks) in enumerate(phase_cases, 1):
                case_label = f'{phase}/{step}/{name}'
                reward_copies.clear()
                # Producer binding establishment can replace the policy object.
                # Shorten only the test review interval, on its current instance.
                if phase != 'native':
                    graph.allocation.policy.interval = 1
                # Matched starting state. Each optimizer then uses its OWN computed
                # gradients, including None participation and moments from prior steps.
                fast.load_state_dict(reference.state_dict())
                optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
                tracker.begin(step, [dict(batch_row=i, source_byte_offset=i*128) for i in range(2)])
                outputs = {}
                for label,model,optimizer,adapter in (('fast',fast,optimizers[1],graph),
                                                       ('reference',reference,optimizers[0],None)):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                        result = model(phase_tokens, 3, actions=(masks,), stage_backbone=adapter)
                    if label=='fast':comparison_costs['costs']=result['byte_costs'].detach()
                    result['loss'].backward()
                    outputs[label]=result
                expected, actual = outputs['reference'],outputs['fast']
                for key in ('loss', 'byte_loss', 'route_loss', 'byte_costs'):
                    close('outputs', f'{case_label}/{key}', actual[key], expected[key], atol=.02, rtol=.01)
                check('routing', case_label+'/actions', lambda: require(torch.equal(actual['actions'][0], masks), 'sampled actions changed'))
                active = [True, False] if name=='mixed' else [False,False] if name=='rejected' else [True,True]
                check('routing', case_label+'/ceiling', lambda: require(actual['prediction_windows']==sum(active), 'incorrect active windows'))
                if name=='partial':
                    check('routing', 'repeated masks execute independently', lambda: require(int(actual['executed_routes'])==6, 'every sampled route must execute'))
                for (pname,p),q in zip(reference.named_parameters(), fast.parameters()):
                    group = pname.split('.')[0]
                    check('gradients', case_label+'/'+pname+'/participation', lambda p=p,q=q: require((p.grad is None)==(q.grad is None), 'grad=None mismatch'))
                    if p.grad is not None and q.grad is not None:
                        delta=(p.grad.float()-q.grad.float()).norm()
                        norm=p.grad.float().norm()
                        ratio=float(delta/norm.clamp_min(1e-8))
                        worst_gradient[group]=max(worst_gradient[group], ratio)
                        # Per-PARAMETER comparison, not a backbone-dominated total.
                        check('gradients', case_label+'/'+pname, lambda d=float(delta),n=float(norm): require(d <= 5e-5 + .06*n, f'relative error {d/max(n,1e-8):.4g}'))
                for optimizer in optimizers: optimizer.step()
                for (pname,p),q in zip(reference.named_parameters(), fast.parameters()):
                    close('optimizer', case_label+'/'+pname, p, q, atol=2.1e-4, rtol=0.)
                    if p.grad is not None and q.grad is not None:
                        # Moments below catch small groups; compare update error
                        # against the step itself as well as coordinate maxima.
                        left=optimizers[0].state[p]['exp_avg']
                        right=optimizers[1].state[q]['exp_avg']
                        check('optimizer', case_label+'/'+pname+'/direction',lambda left=left,right=right: require(float((left-right).norm()) <= 1e-6+.06*float(left.norm()), 'update direction mismatch'))
                    states=[opt.state.get(parameter,{}) for opt,parameter in zip(optimizers,(p,q))]
                    check('optimizer', case_label+'/'+pname+'/state', lambda: require(states[0].keys()==states[1].keys(), 'state participation mismatch'))
                    for key in states[0].keys() & states[1].keys():
                        a,b=states[0][key],states[1][key]
                        if key=='step': close('optimizer', pname+'/step', a,b,rtol=0.,atol=0.)
                        else:
                            ratio=float((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-8))
                            worst_moment[pname.split('.')[0]]=max(worst_moment[pname.split('.')[0]],ratio)
                            # Adam moments must agree per parameter as well.
                            check('optimizer', case_label+'/'+pname+'/'+key, lambda a=a,b=b: require(float((a-b).norm()) <= 1e-6 + .12*float(a.norm()), 'moment mismatch'))
                del expected, actual, outputs, result
                graph.step_boundary()
                if shared:
                    for copied, snapshot in reward_copies:
                        close('shared_provider', case_label+'/reward survives NTP/backward/update',
                              copied, snapshot, atol=0., rtol=0.)
                        check('shared_provider', case_label+'/reward detached', lambda copied=copied:
                              require(not copied.requires_grad and copied.grad_fn is None, 'reward retained autograd'))
                    if reward_copies:
                        del copied, snapshot
                    if len(reward_copies) == 2:
                        check('shared_provider', case_label+'/independent reward storage', lambda:
                              require(reward_copies[0][0].untyped_storage().data_ptr() !=
                                      reward_copies[1][0].untyped_storage().data_ptr(), 'reward copies alias'))
                    reward_copies.clear()
                if step in (5,10,15):
                    print(f'GPU {phase} workflow: {step}/{len(phase_cases)} steps ({name})', flush=True)
            stats = graph.stats()
            metrics['replay'][phase] = stats
            for key in (('upstream','layout','result') if phase == 'native' else ('selected','upstream','layout','result')):
                check('replay', phase+'/'+key, lambda key=key: require(stats[key]['hits']>0, f'{key} never replayed'))
            check('replay', phase+'/preparation', lambda: require(
                stats['upstream']['preparation_hits']>0, 'pool preparation never replayed'))
            if phase == 'native':
                check('native_variable','static replay and no economics',lambda: require(
                    stats['backend']=='native-variable' and not hasattr(graph,'allocation')
                    and not hasattr(graph,'residency'), 'native mode instantiated scheduling'))
                for role in ('selected','reward'):
                    check('native_variable',role+'/128-token native execution',lambda role=role: require(
                        stats[role]['calls']>0 and stats[role]['captures']==0 and
                        set(stats[role]['capacities']) <= {0,128,256} and {128,256} <= set(stats[role]['capacities']),
                        'variable region captured or used a nonaligned capacity'))
                metrics['native_variable']=stats
            else:
                check('replay', phase+'/dynamic capacity', lambda: require(
                    graph.selected.cache.captures>=2, 'second coarse capacity was never captured'))
                check('replay', phase+'/economic decisions', lambda: require(
                    stats['allocation']['policy'].get('decisions',0)>0, 'production scheduler never reviewed demand'))
                check('routing', phase+'/ceiling telemetry', lambda: require(
                    tracker.summary()['windows_skipped']-before_skips==3, 'expected one mixed and two rejected windows'))
                if shared:
                    downstream = graph.downstream
                    events = list(downstream.events)
                    captures = list(downstream.capture_events)
                    calls = stats['allocation']['role_calls']
                    native = stats['allocation']['role_native']
                    for role in ('reward', 'ntp'):
                        check('shared_provider', role+'/replay', lambda role=role: require(
                            calls.get(role,0)>native.get(role,0), f'{role} never used the provider'))
                    check('shared_provider', 'roles counted once', lambda: require(
                        calls.get('reward',0)==2*calls.get('ntp',0), 'G3 did not execute two rewards then NTP'))
                    steps = {event['step'] for event in events}
                    for step in steps:
                        order = [event['kind'] for event in events if event['step']==step
                                 and event['kind'] in ('reward','ntp')]
                        check('shared_provider', f'step{step}/order', lambda order=order: require(
                            order==['reward','reward','ntp'], f'incorrect shared execution order {order}'))
                    check('shared_provider', 'both buckets captured', lambda: require(
                        {32,64} <= {event['slots'] for event in captures}, 'missing full-training bucket transition'))
                    check('shared_provider', 'reward-motivated full capture', lambda: require(
                        any(event['slots']==64 and event['ntp_requested_slots']==32 and
                            event['creation_context']=='full_training_preparation' for event in captures),
                        'larger reward demand did not create its provider at training preparation'))
                    for key, entry in downstream.graphs.items():
                        check('shared_provider', f'capacity{key[1]}/full forward+backward', lambda entry=entry: require(
                            len(entry.owner.graphs)==2 and entry.owner.module is entry.module,
                            'a shared provider contains only a forward graph'))
                    pools = [{tuple(pool) for graph in entry.owner.graphs for pool in graph.pools()}
                             for entry in downstream.graphs.values()]
                    check('shared_provider', 'one shared physical pool', lambda: require(
                        len(pools)>=2 and bool(set.intersection(*pools)), 'bucket providers do not share their pool'))
                    check('shared_provider', 'small bucket revisited', lambda: require(
                        any(event['kind']=='ntp' and event['replay'] and event['requested']==32
                            and event['step']>=12 for event in events), 'smaller NTP request was not replayed after the transition'))
                else:
                    check('replay', 'separate/reward', lambda: require(stats['reward']['hits']>0, 'reward never replayed'))
                    for key in ('selected','reward'):
                        check('replay', key+'/retirement', lambda key=key: require(
                            stats[key]['evictions']>0, 'safe replacement never exercised'))
            graph.clear()
            graph = None
        metrics['gradients'] = dict(worst_relative_by_module=worst_gradient)
        metrics['optimizer'] = dict(worst_moment_relative_by_module=worst_moment)
        for block in [*fast.stages[0],*fast.stages[1],*fast.post]:
            check('replay','compiled actual block',lambda block=block: require(bool(block._compiled_forward.variants), 'production compiler unused'))
        # Inference uses only the native oracle: avoids compiling a second grad
        # mode. Validate alignment, causality and partial-window padding together.
        reference._routing_objective = route_objective
        reference.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            changed=tokens.clone();changed[:,64:]=(changed[:,64:]+31)%256
            a=reference(tokens,3,actions=(base,))
            b=reference(changed,3,actions=(base,))
        close('inference','causal prefix',a['logits'][...,:64,:],b['logits'][...,:64,:],rtol=0.,atol=0.)
        check('inference','threshold default',lambda: require(reference._inference_threshold('auto')==.5, 'inference threshold changed'))
        # Save/reload into the SAME model; no second compile or new architecture.
        snapshot=directory/'checkpoint.pt'
        torch.save(dict(model=fast.state_dict(),optimizer=optimizers[1].state_dict(),rng=torch.cuda.get_rng_state()),snapshot)
        saved=torch.load(snapshot,weights_only=True)
        fast.load_state_dict(saved['model']);optimizers[1].load_state_dict(saved['optimizer'])
        for name,value in fast.state_dict().items(): close('checkpoint',name,value,saved['model'][name],rtol=0.,atol=0.)
        torch.cuda.set_rng_state(saved['rng']);sample=torch.rand(16,device='cuda')
        torch.cuda.set_rng_state(saved['rng']);close('checkpoint','RNG',sample,torch.rand_like(sample),rtol=0.,atol=0.)
        native_cuda_controls(check, close, require, metrics)
        torch.cuda.synchronize()
    finally:
        tracker.flush()
        if graph is not None:
            graph.clear()
    (directory/'report.json').write_text(json.dumps(dict(metrics=metrics,errors=errors),indent=2,default=str)+'\n')
    print('GPU per-module report:',directory/'report.json',flush=True)
    print(json.dumps(dict(gradient_relative=worst_gradient,moment_relative=worst_moment)),flush=True)
    return errors


def native_cuda_controls(check,close,require,metrics):
    """Small CUDA-only contracts. No Inductor compilation, matrices or stress."""
    from cuda_runtime.capture import capture_autograd
    from cuda_runtime.staging import OutputRegistry
    from model.runtime.static_baseline_step import StaticBaselineStep
    from model.runtime.routing import restore_route_costs
    producer=capture_autograd(torch.nn.Linear(8,8).cuda(),(torch.randn(2,8,device='cuda',requires_grad=True),))
    x=torch.randn(2,8,device='cuda',requires_grad=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):y=producer(x)
    registry=OutputRegistry();registry.publish(y,producer,0)
    consumer=capture_autograd(torch.nn.Linear(8,4).cuda(),(y,),registry.borrow((y,)))
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):z=consumer(y)
    try: producer(x)
    except RuntimeError: pass
    else: check('native_cuda','live producer overwrite',lambda:require(False,'overwrite guard failed'))
    z.sum().backward()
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
    metrics['native_cuda']['static_steps']=replay.calls


@pytest.mark.parametrize('angle',ANGLES)
def test_shared_hierarchy(workflow,angle):
    assert not workflow[angle], '\n'.join(workflow[angle])
