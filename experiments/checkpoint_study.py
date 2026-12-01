"""Frozen-checkpoint gradient, compatibility, and causal intervention panels."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.experiment import models, windows, open_bytes, book_windows, autocast
from experiments.probe_byte_gradient_variance import parameter_group
from model.routed import routing_loss, _prediction_advantage, standardized_efficiency_weights


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.pending.json')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def comparison(candidate, reference):
    a, b = candidate.double(), reference.double()
    na, nb = float(a.norm()), float(b.norm())
    delta = float((a-b).norm())
    return dict(norm=na, reference_norm=nb, difference_norm=delta,
                relative_l2=delta/nb if nb else None,
                cosine=float(torch.dot(a,b)/(na*nb)) if na and nb else None)


def gradient(loss, model, retain=True):
    params = list(model.parameters())
    values = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if v is None else v).detach().float().cpu().flatten()
                      for p,v in zip(params,values)])


def mixed_state(upstream, downstream):
    prefixes = ('embedding.', 'stages.0.', 'gates.', 'pooling.', 'pool_norms.')
    return {k:(upstream[k] if k.startswith(prefixes) else downstream[k]) for k in downstream}


def intervention_masks(base, position):
    if base.ndim != 1:
        raise ValueError('A paired intervention requires one one-dimensional baseline route')
    masks = base[None].expand(2,-1).clone()
    masks[0,position] = True
    masks[1,position] = False
    return masks


def select_intervention_base(masks, mode, seed, book):
    # One original route per seed; paired counterfactuals share every other decision.
    return (masks['threshold'][book] if mode=='threshold' else masks['sampled'][seed,book,0]).copy()


@torch.no_grad()
def pressure_by_stratum(costs, logits, actions, masks, decay=.999, temperature=8.):
    advantage=_prediction_advantage(costs,decay)
    eligible=torch.ones_like(actions)
    weights=standardized_efficiency_weights(advantage,logits,actions,eligible,
                    routing_decay=decay,temperature=temperature,normalization='sign-mass')
    p=logits[...,:-1].sigmoid()
    ascent=-advantage*(actions[...,:-1].float()-p)/(actions.size(0)*actions.size(1))
    masks=dict(masks,all=torch.ones_like(ascent,dtype=torch.bool),emit=actions[...,:-1],skip=~actions[...,:-1],
               positive_reward=advantage<0,negative_reward=advantage>0,
               confident_emit=p>.99,confident_skip=p<.01,uncertain=(p>=.01)&(p<=.99))
    return {name:dict(decisions=int(mask.expand_as(ascent).sum()),predictive_ascent=float((ascent*mask).sum()),
                     modulated_ascent=float((ascent*weights*mask).sum()),modulation_change=float((ascent*(weights-1)*mask).sum()))
            for name,mask in masks.items()}


class Study:
    def __init__(self, root, stage):
        self.root = Path(root)
        if stage in ['gradients','execution-controls']:
            from torch._functorch import config as aot_config
            aot_config.donated_buffer = False  # Repeated VJPs need retained activations.
        assert (self.root/'evaluation.json').exists(), 'Final validation must finish first'
        self.out = self.root/'checkpoint-analysis'
        self.timeline = self.out/'timeline'
        self.manifest = json.loads((self.timeline/'manifest.json').read_text())
        self.config = argparse.Namespace(**json.loads((self.root/'config.json').read_text()))
        self.config.compile = True
        self.config.single_route_ntp = False
        self.config.deduplicate_routes = False
        torch.manual_seed(self.config.seed)
        self.model = models(self.config, torch.device('cuda'))['2-2'].eval()
        self.evaluation_stage = lambda index, x: self.model.stages[index](x)
        self.evaluation_stage.routing = lambda costs, policies: costs.new_zeros(())
        self.initial = {k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
        torch.set_num_threads(1)
        self.points = {r['step']:r for r in self.manifest['checkpoints']}
        self.anchors = [1000,15000,20000,25000,self.config.steps]
        self.data = open_bytes(self.config.data,self.config.eval_split)
        self.starts = self.manifest['starts']
        source = Path(__file__)
        source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
        snapshot=self.out/'source-snapshots'/f'{source_hash}.py'
        snapshot.parent.mkdir(exist_ok=True);snapshot.write_bytes(source.read_bytes())
        write(self.out/f'{stage}-provenance.json',dict(stage=stage,donated_buffers=False if stage in ['gradients','execution-controls'] else None,source=str(source),sha256=source_hash,
              config_sha256=self.manifest['config_sha256'],timeline_manifest=self.manifest,
              precision='bf16 autocast', note='Frozen parameters. No fitting or optimizer updates. Per-cell files allow resume.'))

    def state(self, step):
        return self.initial if step==0 else torch.load(self.points[step]['path'],map_location='cpu',weights_only=True)['2-2']

    def load(self, step):
        self.model.load_state_dict(self.state(step))
        self.model.zero_grad(set_to_none=True)
        return self.model

    def tokens(self, i):
        return windows(self.data,[self.starts[i]],self.config.length,torch.device('cuda'))

    def masks(self, step):
        with np.load(self.timeline/f'step-{step}-raw.npz') as d:
            return dict(sampled=d['masks'].copy(),threshold=d['threshold'].copy())

    @torch.no_grad()
    def score(self, tokens, masks, ablate=False, precision='bf16'):
        actions = torch.as_tensor(masks,device='cuda',dtype=torch.bool)[None]
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
            r = self.model(tokens,actions.size(1),actions=(actions,),ablate_coarse=ablate,deduplicate=True,stage_backbone=self.evaluation_stage)
        return r['byte_costs'].detach()

    def gradients(self):
        folder = self.out/'gradients'
        train = open_bytes(self.config.data,'train')
        rng = np.random.default_rng(self.config.seed+100)
        candidates = list(book_windows(self.config.data,'train',len(train),self.config.length,drop_tails=True))
        batches = [rng.choice(candidates,self.config.batch_size,replace=False).tolist() for _ in range(3)]
        write(folder/'manifest.json',dict(split='train',batches=batches,batch=8,length=self.config.length,group=8,
              sampling_seed=self.config.seed+100,source='shared full-G8 forward for estimator comparisons; separate actual split/replay control on batch0'))
        slices = {}; offset=0
        for name,p in self.model.named_parameters():
            group=parameter_group(name); slices.setdefault(group,[]).extend(range(offset,offset+p.numel()));offset+=p.numel()
        slices['all']=list(range(offset))
        for step in self.points:
            target=folder/f'step-{step}.json'
            if target.exists():continue
            model=self.load(step).train(); model.single_route_ntp=False;model.deduplicate_routes=False
            report=dict(step=step,batches=[])
            for bi,starts in enumerate(batches):
                tokens=windows(train,starts,self.config.length,torch.device('cuda'))
                gen=torch.Generator(device='cuda').manual_seed(self.config.seed+100+bi)
                with torch.no_grad(),autocast(torch.device('cuda')):
                    fine=model.stages[0](model.embedding(tokens))[:,None]
                    probability=model.gates[0](fine).squeeze(-1).float().sigmoid()
                    actions=torch.rand((8,8,self.config.length),device='cuda',generator=gen)<probability
                captured=[]
                hook=model.gates[0].register_forward_hook(lambda module,inputs,result:captured.append(result))
                with autocast(torch.device('cuda')):result=model(tokens,8,actions=(actions,))
                hook.remove()
                logits=captured.pop().squeeze(-1).float().expand_as(actions)
                costs=result['byte_costs']; eligible=result['eligible'][0]
                predictive=routing_loss(costs,logits,actions,eligible,routing_decay=model.routing_decay)
                g_mod=gradient(result['route_loss'],model)
                g_pred=gradient(predictive,model)
                g_byte=gradient(result['byte_loss'],model)
                g_original=gradient(result['loss'],model)
                slots=torch.stack([gradient(costs[:,slot].mean(),model) for slot in range(8)])
                repeat=gradient(costs[:,0].mean(),model)
                full_costs=costs.detach().cpu()
                with torch.no_grad():
                    a=_prediction_advantage(costs,model.routing_decay)
                    w=standardized_efficiency_weights(a,logits,actions,eligible,routing_decay=model.routing_decay,
                                                       temperature=model.efficiency_temperature,normalization=model.efficiency_normalization)
                    signal=a*(actions[...,:-1].float()-logits[...,:-1].sigmoid())/(8*8)
                    # Negative loss gradient is ascent pressure: -cost advantage*(action-p).
                    pressure={}
                    for label,mask in [('emit',actions[...,:-1]),('skip',~actions[...,:-1]),
                                       ('positive_reward',a<0),('negative_reward',a>0),
                                       ('confident',(probability[...,:-1]<.01)|(probability[...,:-1]>.99))]:
                        pressure[label]=dict(predictive_ascent=float((-signal*mask).sum()),modulated_ascent=float((-signal*w*mask).sum()))
                row=dict(batch=bi,starts=starts,byte_nll=float(costs.mean()),route_loss=float(result['route_loss']),
                         predictive_route_loss=float(predictive),routing_pressure=pressure,groups={})
                correction=g_mod-g_pred
                for group,index in slices.items():
                    ix=torch.tensor(index);sb=slots[:,ix];gb=g_byte[ix];gm=g_mod[ix];gp=g_pred[ix];go=g_original[ix]
                    row['groups'][group]=dict(ntp_slot_vs_full=[comparison(v,gb) for v in sb],
                         fast_vs_original=[comparison(v+gm,go) for v in sb],
                         mean_slots_vs_full=comparison(sb.mean(0),gb),repeat_slot_control=comparison(repeat[ix],sb[0]),
                         full_sum_control=comparison(gb+gm,go),predictive_vs_modulated=comparison(gp,gm),
                         modulation_change=comparison(correction[ix],gp),
                         reconstruction_error=float((gp+correction[ix]-gm).norm()))
                np.savez_compressed(folder/f'step-{step}-batch-{bi}-gradients.npz',ntp_slots=slots.numpy(),
                                    ntp_full=g_byte.numpy(),rl_modulated=g_mod.numpy(),rl_predictive=g_pred.numpy(),full_objective=g_original.numpy())
                del result,costs,predictive,logits,fine,captured,a,w,signal
                if bi==0:
                    # Full reference graph has been released before replay controls allocate pools.
                    from experiments.backbone_graph import AttentionBackboneGraphs
                    model.single_route_ntp=True;model.deduplicate_routes=True;model.optimize_routes=True
                    graphs=AttentionBackboneGraphs(model,2,reward_replay=True,routing_replay=True,selected_replay=True,
                                                  coarse_bucket_size=4096,reward_cache=2,bucket_reward_rows=True)
                    for _ in range(5):
                        with autocast(torch.device('cuda')):split=model(tokens,8,actions=(actions,),stage_backbone=graphs)
                        actual=gradient(split['loss'],model,retain=False)
                        delta=float((split['byte_costs'].detach().cpu()-full_costs).abs().max())
                        del split
                    row['actual_split_replay_vs_explicit_slot0']=comparison(actual,slots[0]+g_mod)
                    row['split_cost_max_abs_difference']=delta
                    row['split_graphs']=graphs.stats();graphs.clear()
                    model.single_route_ntp=False;model.deduplicate_routes=False
                report['batches'].append(row)
                write(folder/f'step-{step}-partial.json',report)
            write(target,report)
            print('gradients',step,flush=True)

    def compatibility(self):
        folder=self.out/'compatibility'
        states={s:self.state(s) for s in self.anchors};masks={s:self.masks(s) for s in self.anchors}
        for experiment in ['policy_transfer','weight_swap']:
            for receiver in self.anchors:
                for donor in self.anchors:
                    target=folder/f'{experiment}-{donor}-{receiver}.json'
                    if target.exists():continue
                    state=states[receiver] if experiment=='policy_transfer' else mixed_state(states[donor],states[receiver])
                    self.model.load_state_dict(state);self.model.eval();self.model.single_route_ntp=False
                    output=dict(experiment=experiment,donor=donor,receiver=receiver,modes={})
                    for mode in ['threshold','sampled','shuffled_threshold','shuffled_sampled','ablate_threshold']:
                        results=[];rates=[]
                        for seedidx,seed in enumerate(self.manifest['seeds'][:1] if 'threshold' in mode else self.manifest['seeds']):
                            perbook=[];perrate=[]
                            for i in range(len(self.starts)):
                                mask=masks[donor]['threshold'][i:i+1].copy() if 'threshold' in mode else masks[donor]['sampled'][seedidx,i].copy()
                                if mode.startswith('shuffled'):
                                    gen=np.random.default_rng(seed+90000+i)
                                    mask[:,:-1]=mask[:,:-1][:,gen.permutation(mask.shape[-1]-1)]
                                cost=self.score(self.tokens(i),mask,ablate=mode=='ablate_threshold')
                                perbook.append(float(cost.mean()));perrate.append(float(mask.mean()))
                            results.append(perbook);rates.append(perrate)
                        output['modes'][mode]=dict(nll_by_seed_book=results,emission_by_seed_book=rates,
                                                  nll=float(np.mean(results)),ppl=float(np.exp(np.mean(results))))
                    if donor==receiver:
                        # Reload a native checkpoint independently of the mixed-state construction.
                        self.load(receiver).eval()
                        check=float(self.score(self.tokens(0),masks[receiver]['threshold'][0:1]).mean())
                        output['diagonal_control_abs_error']=abs(check-output['modes']['threshold']['nll_by_seed_book'][0][0])
                        assert output['diagonal_control_abs_error']<1e-5
                    write(target,output);print(experiment,donor,receiver,flush=True)

    def execution_controls(self):
        from experiments.backbone_graph import AttentionBackboneGraphs
        training=json.loads((self.out/'gradients/manifest.json').read_text())
        data=open_bytes(self.config.data,'train')
        tokens=windows(data,training['batches'][0],self.config.length,torch.device('cuda'))
        slices={};offset=0
        for name,param in self.model.named_parameters():
            slices.setdefault(parameter_group(name),[]).extend(range(offset,offset+param.numel()));offset+=param.numel()
        slices['all']=list(range(offset))
        for step in [0,500,15000,20000,25000,self.config.steps]:
            target=self.out/'execution-controls'/f'step-{step}.json'
            if target.exists():continue
            model=self.load(step).train();model.single_route_ntp=True;model.deduplicate_routes=True;model.optimize_routes=True
            gen=torch.Generator(device='cuda').manual_seed(training['sampling_seed'])
            with torch.no_grad(),autocast(torch.device('cuda')):
                fine=model.stages[0](model.embedding(tokens))[:,None]
                p=model.gates[0](fine).squeeze(-1).float().sigmoid()
                actions=torch.rand((8,8,self.config.length),device='cuda',generator=gen)<p
            with np.load(self.out/'gradients'/f'step-{step}-batch-0-gradients.npz') as raw:
                reference=torch.from_numpy(raw['ntp_slots'][0].copy()+raw['rl_modulated'].copy())
            graphs=AttentionBackboneGraphs(model,2,reward_replay=True,routing_replay=True,selected_replay=True,
                                          coarse_bucket_size=4096,reward_cache=2,bucket_reward_rows=True)
            for _ in range(5):
                with autocast(torch.device('cuda')):result=model(tokens,8,actions=(actions,),stage_backbone=graphs)
                actual=gradient(result['loss'],model,retain=False);del result
            write(target,dict(step=step,groups={name:comparison(actual[ix],reference[ix]) for name,ix in slices.items()},
                              note='Fresh repeated split/replay gradient compared with stored explicit slot0 NTP + shared-RL reference. Frozen weights, same train batch and generator.'))
            np.savez_compressed(target.with_suffix('.npz'),actual=actual.numpy(),reference=reference.numpy())
            graphs.clear();print('execution-controls',step,flush=True)

    @torch.no_grad()
    def cross_gate(self):
        folder=self.out/'cross-gate'
        states={s:self.state(s) for s in self.points}
        pairs=[(0,500),(500,1000),(5000,15000),(15000,20000),(20000,25000),(25000,40000),(40000,self.config.steps)]
        with np.load(self.out/'bump/positions.npz') as raw:
            bump=torch.from_numpy(raw['transient'].copy())
        for earlier,later in pairs:
            path=folder/f'{earlier}-{later}.json'
            if path.exists():continue
            output=dict(earlier=earlier,later=later,book_metrics=[])
            for i in range(len(self.starts)):
                values={}
                for encoder in [earlier,later]:
                    self.load(encoder).eval()
                    with autocast(torch.device('cuda')):fine=self.model.stages[0](self.model.embedding(self.tokens(i)))[:,None]
                    for gate in [earlier,later]:
                        self.model.gates[0].load_state_dict({k[len('gates.0.'):]:v for k,v in states[gate].items() if k.startswith('gates.0.')})
                        with autocast(torch.device('cuda')):z=self.model.gates[0](fine).float().squeeze().cpu()
                        values[f'{encoder}-{gate}']=z
                old=values[f'{earlier}-{earlier}'];new=values[f'{later}-{later}']
                record={}
                for key,z in values.items():
                    record[key]=dict(mean_abs_logit=float(z.abs().mean()),entropy=float((torch.nn.functional.softplus(-z.abs())+z.abs()*torch.sigmoid(-z.abs())).mean()),
                                     disagreement_with_old=float(((z>=0)!=(old>=0)).float().mean()),disagreement_with_new=float(((z>=0)!=(new>=0)).float().mean()),
                                     mean_probability=float(z.sigmoid().mean()))
                    chosen=z[bump[i]]
                    record[key]['bump_subset']=dict(count=chosen.numel(),
                        mean_probability=float(chosen.sigmoid().mean()) if chosen.numel() else None,
                        confident_fraction=float(((chosen.sigmoid()<.01)|(chosen.sigmoid()>.99)).float().mean()) if chosen.numel() else None,
                        mean_abs_logit=float(chosen.abs().mean()) if chosen.numel() else None)
                output['book_metrics'].append(record)
            write(path,output);print('cross-gate',earlier,later,flush=True)
        self.pressure_strata()

    @torch.no_grad()
    def pressure_strata(self):
        from experiments.analyze_checkpoint_timeline import lexical_flags
        training=json.loads((self.out/'gradients/manifest.json').read_text())
        data=open_bytes(self.config.data,'train')
        for step in [0,500,1000,5000,15000,20000,25000,40000,self.config.steps]:
            path=self.out/'routing-strata'/f'step-{step}.json'
            if path.exists():continue
            self.load(step).eval();self.model.single_route_ntp=False;self.model.deduplicate_routes=False
            output=[]
            for bi,starts in enumerate(training['batches']):
                tokens=windows(data,starts,self.config.length,torch.device('cuda'))
                flags=[lexical_flags(np.array(data[s:s+self.config.length])) for s in starts]
                masks={key:torch.as_tensor(np.stack([f[key] for f in flags]),device='cuda')[:,None] for key in flags[0]}
                raw=tokens[:,:-1];following=tokens[:,1:]
                masks['inside_utf8_character']=((following&192)==128)[:,None]
                masks['between_ascii_spaces']=((raw==32)&(following==32))[:,None]
                gen=torch.Generator(device='cuda').manual_seed(training['sampling_seed']+bi)
                with autocast(torch.device('cuda')):
                    fine=self.model.stages[0](self.model.embedding(tokens))[:,None]
                    logits=self.model.gates[0](fine).squeeze(-1).float().expand(8,8,-1)
                    actions=torch.rand(logits.shape,device='cuda',generator=gen)<logits.sigmoid()
                    result=self.model(tokens,8,actions=(actions,))
                output.append(dict(batch=bi,route_loss=float(result['route_loss']),
                     strata=pressure_by_stratum(result['byte_costs'],logits,actions,masks,self.model.routing_decay,self.model.efficiency_temperature)))
            write(path,dict(step=step,batches=output,note='Frozen no-grad reward forward; predictive/modulated pressure share identical rewards and actions. Ascent in gate output-bias direction, not total parameter update.'))
            print('routing-strata',step,flush=True)

    def intervention_positions(self):
        path=self.out/'interventions/positions.json'
        if path.exists():return json.loads(path.read_text())
        from experiments.analyze_checkpoint_timeline import lexical_flags
        final=self.masks(self.config.steps)
        with np.load(self.timeline/f'step-{self.config.steps}-raw.npz') as f:
            reference_logits=f['logits'].copy()
            prob=torch.from_numpy(reference_logits).sigmoid().numpy()
        gen=np.random.default_rng(4455);records=[]
        for i in range(16):
            raw=np.asarray(self.data[self.starts[i]:self.starts[i]+self.config.length]);flags=lexical_flags(raw)
            valid=np.arange(8192,self.config.length-8192);used=set()
            choices=[('confident_word_start',valid[(flags['word_start'][valid])&(prob[i,valid]>.99)])]*2
            choices += [('confident_inside_word',valid[(flags['inside_word'][valid])&(prob[i,valid]<.01)])]*2
            least=valid[np.argsort(np.abs(reference_logits[i,valid]))]
            choices += [('least_confident',least[:32])]*2
            choices += [('after_punctuation',valid[flags['after_punctuation'][valid]]),('uniform',valid)]
            for label,pool in choices:
                pool=np.array([x for x in pool if int(x) not in used]);fallback=not len(pool)
                if fallback:pool=np.array([x for x in valid if int(x) not in used])
                pos=int(gen.choice(pool));used.add(pos)
                records.append(dict(book_index=i,position=pos,stratum=label,fallback=fallback,reference_probability=float(prob[i,pos]),context=bytes(raw[pos-24:pos+25]).decode('utf8','replace')))
        write(path,records);return records

    @torch.no_grad()
    def layout_control(self, tokens, base):
        """One dummy coarse prefix shifts kernel tiling, with no mathematical effect past the coarse RF."""
        from model.routed import interval_offsets
        from torch.nn import functional as F
        m=self.model;mask=torch.as_tensor(base,device='cuda')[None]
        positions=mask[0].nonzero().flatten()
        if positions.numel()<255:return dict(available=False)
        n=positions.numel()
        with autocast(torch.device('cuda')):
            fine=m.stages[0](m.embedding(tokens))[:,None]
            ends=interval_offsets(mask[:,None],n)
            sequence=m.pool_norms[0](m.pooling[0](fine,ends))[:,0]
            original=m.stages[1](F.pad(sequence,(0,0,0,m.coarse_slots(n,tokens.size(1))-n)))[:,:n]
            shifted=m.stages[1](F.pad(sequence,(0,0,1,m.coarse_slots(n+1,tokens.size(1))-n-1)))[:,1:n+1]
            coarse=torch.stack([original,shifted],dim=1)
            fused=m.merge(fine,coarse,mask[:,None].expand(-1,2,-1))
            _,costs=m._byte_objective([fused],tokens)
        cutoff=int(positions[254]);effect=(costs[0,1]-costs[0,0]).float().cpu().numpy()[cutoff+1:]
        return dict(available=True,cutoff=cutoff,max_abs=float(np.abs(effect).max()),mean_abs=float(np.abs(effect).mean()),
                    mean=float(effect.mean()),note='Dummy-prefix mathematical equivalence only after the 255-token coarse receptive field; bf16 index/tiling noise control.')

    @torch.no_grad()
    def interventions(self):
        folder=self.out/'interventions';positions=self.intervention_positions()
        checkpoints=[0,500,15000,20000,25000,self.config.steps]
        for step in checkpoints:
            target=folder/f'step-{step}.json'
            if target.exists():continue
            self.load(step).eval();self.model.single_route_ntp=False
            masks=self.masks(step);book_outputs=[];curves=[];layout={}
            with np.load(self.timeline/f'step-{step}-raw.npz') as raw:
                probability=torch.from_numpy(raw['logits']).sigmoid().numpy()
            for item in positions:
                i,t=item['book_index'],item['position'];tokens=self.tokens(i)
                if i not in layout:layout[i]=self.layout_control(tokens,masks['threshold'][i])
                record=dict(**item,conditions=[])
                for mode in ['threshold','sampled']:
                    seeds=range(1) if mode=='threshold' else range(3)
                    for seed in seeds:
                        base=select_intervention_base(masks,mode,seed,i)
                        pair=intervention_masks(torch.from_numpy(base),t).numpy()
                        costs=self.score(tokens,pair)[0].float().cpu().numpy()
                        pre=float(np.max(np.abs(costs[0,:t+1]-costs[1,:t+1])))
                        if pre>.002:raise AssertionError(f'Pre-intervention causality failure {step} {t}: {pre}')
                        effect=costs[1,t+1:t+8193]-costs[0,t+1:t+8193]
                        # Bound via next shared completed interval + two 128-wide coarse blocks.
                        shared=np.flatnonzero(base[t+1:])+t+1
                        cutoff=int(shared[255]) if len(shared)>255 else None
                        unchanged=self.score(tokens,np.stack([base,base]))[0].float().cpu().numpy()
                        identical=float(np.max(np.abs(unchanged[0]-unchanged[1])))
                        ablated=self.score(tokens,pair,ablate=True)[0].float().cpu().numpy()
                        ablated_max=float(np.max(np.abs(ablated[0]-ablated[1])))
                        candidate=np.flatnonzero(base[t+1:min(t+65,len(base))]!=base[t])
                        shift_effect=None;comp=None
                        if len(candidate):
                            comp=t+1+int(candidate[0]);changed=base.copy();changed[t]=~changed[t];changed[comp]=~changed[comp]
                            assert changed.sum()==base.sum()
                            shifted=self.score(tokens,np.stack([base,changed]))[0].float().cpu().numpy()
                            shift_effect=shifted[1,t+1:t+8193]-shifted[0,t+1:t+8193]
                        entry=dict(mode=mode,seed_index=seed,baseline_route_index=0,probability_at_step=float(probability[i,t]),
                                   baseline_emit=bool(base[t]),pre_max_difference=pre,identical_max_difference=identical,ablation_max_difference=ablated_max,
                                   next_shared_boundary=int(shared[0]) if len(shared) else None,receptive_cutoff=cutoff,shift_compensation=comp,
                                   horizons={},coarse_distance_bins={})
                        if item is positions[0] and seed==0 and mode=='threshold' and step in [20000,self.config.steps]:
                            precise=self.score(tokens,pair,precision='fp32')[0].float().cpu().numpy()
                            precise_effect=precise[1,t+1:t+8193]-precise[0,t+1:t+8193]
                            entry['fp32_control']=dict(pre_max=float(np.abs(precise[0,:t+1]-precise[1,:t+1]).max()),
                                horizons={f'{lo}-{hi}':float(precise_effect[lo-1:hi].mean()) for lo,hi in [(1,128),(129,512),(513,2048),(2049,8192)]},
                                beyond_receptive_bound_max_abs=float(np.abs(precise_effect[(np.arange(t+1,t+8193)>cutoff)]).max()) if cutoff is not None and cutoff<t+8192 else None)
                        distances=np.arange(t+1,t+8193)
                        for lo,hi in [(1,128),(129,512),(513,2048),(2049,8192)]:
                            entry['horizons'][f'{lo}-{hi}']=dict(emit_advantage_mean_nll=float(effect[lo-1:hi].mean()),emit_advantage_sum_nll=float(effect[lo-1:hi].sum()),
                                  shift_mean_nll=float(shift_effect[lo-1:hi].mean()) if shift_effect is not None else None)
                        coarse_distance=np.searchsorted(shared,distances,side='left')
                        for lo,hi in [(0,0),(1,1),(2,32),(33,128),(129,255),(256,100000)]:
                            chosen=(coarse_distance>=lo)&(coarse_distance<=hi)
                            entry['coarse_distance_bins'][f'{lo}-{hi}']=dict(count=int(chosen.sum()),mean_nll=float(effect[chosen].mean()) if chosen.any() else None)
                        if cutoff is not None:
                            after=distances>cutoff
                            entry['beyond_receptive_bound_max_abs']=float(np.max(np.abs(effect[after]))) if after.any() else None
                        record['conditions'].append(entry);curves.append(effect)
                book_outputs.append(record)
                write(folder/f'step-{step}-partial.json',dict(step=step,positions=book_outputs))
            np.savez_compressed(folder/f'step-{step}-curves.npz',emit_advantage=np.stack(curves))
            write(target,dict(step=step,positions=book_outputs,index_shift_layout_controls=layout));print('interventions',step,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--stage',choices=['gradients','compatibility','cross-gate','interventions','execution-controls'],required=True)
    a=p.parse_args();study=Study(a.run,a.stage)
    getattr(study,a.stage.replace('-','_'))()


if __name__=='__main__':main()
