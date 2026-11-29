from argparse import Namespace
from collections import Counter

import pytest
import torch

from experiments.experiment import Metrics, emitted_lengths, emitted_length_histogram


def result(actions, loss=1.25):
    p=torch.full(actions.shape,.3)
    return dict(byte_loss=torch.tensor(loss,requires_grad=True),ntp_loss=torch.tensor(loss+.125,requires_grad=True),
                route_loss=torch.tensor(.25,requires_grad=True),actions=(actions,),probabilities=(p,),
                eligible=(torch.ones_like(actions),),unique_routes=3)


@pytest.mark.parametrize('masks', [
    [[False]*5]*3,
    [[False,True,False,False,True]]*3,
    [[False,False,False,False,True]]*3,
    [[True]*5,[False,True,True,False,True],[True,False,False,True,False]],
])
def test_device_histogram_preserves_original_routes(masks):
    actions=torch.tensor([masks])
    histogram=emitted_length_histogram(actions).tolist()
    assert {i:n for i,n in enumerate(histogram) if n} == dict(emitted_lengths(actions))


def test_packed_metrics_match_weighted_values_and_keep_details_optional(monkeypatch):
    config=Namespace(architecture='attention')
    detailed=Metrics(config)
    light=Metrics(config,details=False)
    masks1=torch.tensor([[[False,True,False,False,True]]*3])
    masks2=torch.tensor([[[True,False,True]]*3])
    expected=Counter()
    for masks,loss in [(masks1,1.25),(masks2,1.5)]:
        tokens=torch.zeros(1,masks.size(-1),dtype=torch.long)
        value=result(masks,loss)
        for metrics in [detailed,light]:metrics.add(value,tokens)
        expected.update(emitted_lengths(masks))
    d=detailed.summary();l=light.summary()
    assert d['byte_nll']==(5*1.25+3*1.5)/8
    assert d['ntp_nll']==(5*1.375+3*1.625)/8
    assert d['route_surrogate']==.25
    assert d['executed_routes_per_window']==3
    gate=d['gates'][0]
    assert gate['eligible']==24 and gate['emitted']==12
    assert gate['token_length_counts_bytes']==dict(sorted(expected.items()))
    assert 'token_length_counts_bytes' not in l['gates'][0]
    del gate['token_length_counts_bytes']
    assert d==l
    assert not light._values.requires_grad


def test_light_metrics_never_compute_histograms(monkeypatch):
    def forbidden(*args):raise AssertionError('histogram must be omitted')
    monkeypatch.setattr('experiments.experiment.emitted_length_histogram',forbidden)
    m=Metrics(Namespace(architecture='attention'),details=False)
    m.add(result(torch.ones(1,8,5,dtype=torch.bool)),torch.zeros(1,5,dtype=torch.long))
    assert 'token_length_counts_bytes' not in m.summary()['gates'][0]


def test_baseline_metrics_have_no_gates_or_route_fields():
    m=Metrics(Namespace(architecture='attention'),details=False)
    m.add(dict(byte_loss=torch.tensor(2.),actions=(),probabilities=(),eligible=()),torch.zeros(2,7))
    d=m.summary()
    assert d['gates']==[] and d['byte_nll']==2.
    assert 'route_surrogate' not in d


@pytest.mark.parametrize('flag,layers', [('cuda_graph_forward',[[2,2]]),('cuda_graph_selected',[[2,2]])])
def test_replay_flags_reject_invalid_combinations_before_data_access(tmp_path,monkeypatch,flag,layers):
    from experiments import experiment
    config=Namespace(steps=1,length=5,batch_size=2,eval_windows=1,log_every=1,head_dim=2,width=4,
                     checkpoint_every=250,layers_per_scale=layers,group_size=8,**{flag:True})
    monkeypatch.setattr(experiment,'open_bytes',lambda *args:pytest.fail('validation must precede data access'))
    with pytest.raises(ValueError,match='--cuda-graph'):
        experiment.train(config,tmp_path/'invalid',torch.device('cpu'))


@pytest.mark.parametrize('hierarchy',[False,True])
def test_training_wires_region_replay_without_nested_stage_graphs(tmp_path,monkeypatch,hierarchy):
    import json
    import numpy as np
    from experiments import experiment,region_graph
    calls=[]

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__();self.weight=torch.nn.Parameter(torch.tensor(1.))
            self.gates=torch.nn.ModuleList([torch.nn.Identity()] if hierarchy else [])
        def forward(self,tokens,routes,**kwargs):
            assert ('stage_backbone' in kwargs)==hierarchy
            loss=self.weight.square()
            actions=(torch.zeros(tokens.size(0),routes,tokens.size(1),dtype=torch.bool),) if hierarchy else ()
            return dict(loss=loss,byte_loss=loss,coarse_loss=None,route_loss=loss*0,actions=actions,
                        probabilities=tuple(a.float()+.25 for a in actions),eligible=tuple(torch.ones_like(a) for a in actions))

    class Stage:
        def __init__(self,model,*args,**kwargs):
            assert hierarchy and kwargs['selected_replay'];calls.append('stage')
        def stats(self):return {'type':'stage'}
        def clear(self):calls.append('clear-stage')

    class Whole:
        def __init__(self,model):self.model=model;calls.append('whole')
        def __call__(self,tokens,routes):return self.model(tokens,routes)
        def stats(self):return {'type':'whole'}
        def clear(self):calls.append('clear-whole')

    config=Namespace(steps=2,length=5,batch_size=2,eval_windows=1,log_every=1,head_dim=2,width=4,
        checkpoint_every=250,layers_per_scale=[[1,1] if hierarchy else [2]],group_size=8,lr=.001,seed=23,
        cuda_graph_forward=not hierarchy,cuda_graph_selected=hierarchy,cuda_graph_backbone=True,
        single_route_ntp=hierarchy,optimize_routes=hierarchy,data='unused',eval_split='validation',
        full_validation=False,epochs=None,cosine=False,architecture='attention',log_details_every=0)
    monkeypatch.setattr(experiment,'models',lambda *a:{'test':Model()})
    monkeypatch.setattr(experiment,'open_bytes',lambda *a:np.arange(64,dtype=np.uint8))
    monkeypatch.setattr(experiment,'initial_reference',lambda *a:{})
    monkeypatch.setattr(experiment,'evaluate_models',lambda *a:{'done':True})
    monkeypatch.setattr(experiment,'AttentionBackboneGraphs',Stage)
    monkeypatch.setattr(region_graph,'WholeModelGraphs',Whole)
    out=tmp_path/'training'
    assert experiment.train(config,out,torch.device('cpu'))=={'done':True}
    assert calls==(['stage','clear-stage'] if hierarchy else ['whole','clear-whole'])
    logs=[json.loads(line) for line in (out/'training.jsonl').read_text().splitlines()]
    assert len(logs)==2
    assert logs[-1]['replay']['test']['type']==('stage' if hierarchy else 'whole')
    if hierarchy:assert 'token_length_counts_bytes' not in logs[-1]['models']['test']['gates'][0]
