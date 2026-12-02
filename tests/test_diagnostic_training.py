from contextlib import nullcontext
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from experiments.train_with_diagnostics import Diagnostics,run


def test_hooks_journal_checkpoint_cadence_and_delegated_region_writes(tmp_path):
    model=torch.nn.Linear(2,1);saved=[]
    class Region:
        enabled=True
        def __call__(self,value):return value+1
    class Runtime:
        def __init__(self,*args,**kwargs):self.selected=Region()
        def step_boundary(self):pass
    def save(out,instances,filename='weights.pt'):
        saved.append(filename);torch.save({'model':'unchanged'},out/filename)
    experiment=SimpleNamespace(training_batches=lambda *args:iter([[0,5]]*1001),
        make_optimizer=lambda model:torch.optim.AdamW(model.parameters()),
        AttentionBackboneGraphs=Runtime,save_weights=save,evaluate_models=lambda *args:{'ppl':3.},
        backward_microbatch=lambda loss,*args,**kwargs:loss.backward(),
        optimizer_step=lambda model,optimizer,*args:optimizer.step())
    original=experiment.training_batches
    diagnostics=Diagnostics(tmp_path,event_limit=4,device='cpu')
    try:
        with diagnostics.instrument(experiment):
            optimizer=experiment.make_optimizer(model)
            experiment.backward_microbatch(model(torch.ones(1,2)).sum())
            experiment.optimizer_step(model,optimizer)
            assert {event['region'] for event in diagnostics.events}=={'backward_microbatch','optimizer_step'}
            runtime=experiment.AttentionBackboneGraphs(model)
            runtime.selected.enabled=False
            assert runtime.selected._value.enabled is False
            torch.testing.assert_close(runtime.selected(torch.ones(2)),torch.full((2,),2.))
            for step,batch in enumerate(experiment.training_batches(None,None,np.random.default_rng(1)),1):
                runtime.step_boundary()
                if step in (1,1000,1001):experiment.save_weights(tmp_path,{'model':model})
                if step==200:
                    experiment.save_weights(tmp_path,{'model':model},'weights-step-200.pt')
                    assert torch.load(tmp_path/'diagnostic_state.pt',weights_only=False)['step']==1
            assert experiment.evaluate_models()=={'ppl':3.}
        assert experiment.training_batches is original
        state=torch.load(tmp_path/'diagnostic_state.pt',weights_only=False)
        assert state['step']==1001 and state['optimizers']['model']['state']
        assert 'torch_rng_state' in state and 'numpy_rng_state' in state
        assert 'cuda_rng_state_all' not in state
        assert saved==['weights.pt','weights-step-200.pt','weights.pt','weights.pt']
        assert len(diagnostics.events)<=4
        assert len((tmp_path/'batch_offsets.jsonl').read_text().splitlines())==1001
    finally:diagnostics.close()


def test_error_journal_is_cpu_only_and_never_precreates_model_artifacts(tmp_path,monkeypatch):
    from experiments import experiment
    out=tmp_path/'run';config=tmp_path/'config.json'
    config.write_text(json.dumps({'output':str(out)}))
    monkeypatch.setattr('execution.backend_lifetime.install_backend_lifetime_guards',lambda:{'installed':True})
    monkeypatch.setattr('experiments.trace_kernel_lifetime.trace_kernel_lifetime',lambda path:nullcontext())
    for name in ('synchronize','get_rng_state_all','memory_snapshot'):
        monkeypatch.setattr(torch.cuda,name,lambda *args,**kwargs:pytest.fail('CUDA call in poisoned-context error handler'))
    class Region:
        def __call__(self,value):raise RuntimeError('simulated CUDA illegal memory access')
    class Runtime:
        def __init__(self,*args,**kwargs):self.selected=Region()
        def step_boundary(self):pass
    monkeypatch.setattr(experiment,'AttentionBackboneGraphs',Runtime)
    monkeypatch.setattr(experiment,'training_batches',lambda *args:iter([[4,8]]))
    def train(config,out,device):
        next(experiment.training_batches(config,None,np.random.default_rng(2)))
        experiment.AttentionBackboneGraphs(None).selected(torch.ones(2))
    monkeypatch.setattr(experiment,'train',train)
    with pytest.raises(RuntimeError,match='illegal memory access'):run(config)
    status=json.loads((out/'status.json').read_text())
    events=json.loads((out/'diagnostic_events.json').read_text())
    assert status['status']=='failed' and status['step']==1
    assert events['events'][-1]['phase']=='error' and 'traceback' in events
    assert not (out/'config.json').exists() and not (out/'weights.pt').exists()
    assert not (out/'diagnostic_state.pt').exists()


def test_requested_region_fences_and_window_counts_preserve_order(tmp_path,monkeypatch):
    from execution.cache import ReplayCache
    order=[]
    diagnostics=Diagnostics(tmp_path,device='cuda',synchronize_regions=True,trace_window_lengths=True)
    diagnostics.step=17
    monkeypatch.setattr(torch.cuda,'synchronize',
        lambda *args:order.append('sync:'+diagnostics.events[-1]['region']))
    model=SimpleNamespace(policy_probability=lambda x:x.sigmoid(),
        coarse_slots=lambda n,length,grid:min((n+grid-1)//grid*grid,length))
    masks=torch.zeros(2,3,6,dtype=torch.bool)
    counts=[[2,3,1],[0,6,4]]
    for b in range(2):
        for g in range(3):masks[b,g,:counts[b][g]]=True
    logits=torch.zeros(2,1,6)
    policy=(logits.expand_as(masks),masks,torch.ones_like(masks))
    layout=diagnostics.wrap('layout',lambda *args:(policy,None,None,None),model)
    class Region:
        coarse_bucket_size=4;bucket_rows=True
        def __init__(self,name,rows):
            self.name=name;self.model=model;self.cache=ReplayCache(4)
            self.cache.describe('serving',(rows,6,6));self.cache.entries['serving']=object()
        def __call__(self,*args,**kwargs):
            order.append(self.name+'_work');self.cache.observe('requested');self.cache.accessed('serving')
            return torch.ones(1)
    try:
        layout(logits,None)
        assert order==[]  # Count staging adds no CUDA fence before model metadata wait.
        order.append('metadata_wait')
        tokens=torch.zeros(2,6,dtype=torch.long);fine=torch.zeros(2,1,6,4)
        diagnostics.wrap('selected',Region('selected',2))(
            tokens,fine,torch.arange(2),masks[:,0],emission_count=2)
        diagnostics.wrap('reward',Region('reward',4))(
            tokens,fine,torch.tensor([0,0,1,1]),masks[:,1:].flatten(0,1),emission_count=6,max_rows=4)
        diagnostics.wrap('backward_microbatch',lambda:order.append('backward_work'))()
        diagnostics.wrap('optimizer_step',lambda:order.append('optimizer_work'))()
        assert order==['metadata_wait','sync:upstream_before_selected','selected_work','sync:selected',
            'reward_work','sync:reward','backward_work','sync:backward_microbatch',
            'optimizer_work','sync:optimizer_step']
        rows=[json.loads(line) for line in (tmp_path/'coarse_tokens.jsonl').read_text().splitlines()]
        assert rows[0]['step']==17 and rows[0]['counts']==counts
        assert rows[0]['maximum']==6 and rows[0]['window_max']==[3,6]
        assert rows[0]['window_mean']==[2.,10/3]
        assert rows[0]['mean']==16/6
        assert rows[0]['predicted_mean_probability']==[[.5],[.5]]
        assert rows[1]['requested_capacity']==4 and rows[1]['served_capacity']==[2,6,6]
        assert rows[1]['replayed'] and not rows[1]['captured']
        assert rows[2]['requested_capacity']==6 and rows[2]['served_capacity']==[4,6,6]
    finally:diagnostics.close()


def test_first_failed_region_fence_is_journaled_without_error_handler_cuda(tmp_path,monkeypatch):
    diagnostics=Diagnostics(tmp_path,device='cuda',synchronize_regions=True)
    order=[]
    def synchronize(*args):
        region=diagnostics.events[-1]['region'];order.append(region)
        if region=='selected':raise RuntimeError('simulated CUDA illegal memory access')
    monkeypatch.setattr(torch.cuda,'synchronize',synchronize)
    selected=diagnostics.wrap('selected',lambda value:value+1)
    try:
        with pytest.raises(RuntimeError,match='illegal memory access'):selected(torch.ones(1))
        assert order==['upstream_before_selected','selected']
        monkeypatch.setattr(torch.cuda,'synchronize',lambda *args:pytest.fail('CUDA query after fault'))
        diagnostics.flush(error='simulated failure')
        events=json.loads((tmp_path/'diagnostic_events.json').read_text())['events']
        assert [(e['region'],e['phase']) for e in events if e['phase']=='synchronize_error']==[
            ('selected','synchronize_error')]
        assert not any(e['region']=='selected' and e['phase']=='end' for e in events)
    finally:diagnostics.close()
