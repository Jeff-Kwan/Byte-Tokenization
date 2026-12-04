"""Frozen-anchor compatibility is setup validation, never GPU calibration."""
import json
from contextlib import nullcontext
from types import SimpleNamespace
from diagnostics.replay_costs import _route_anchors
import pytest
import torch

from model.runtime.replay_costs import PredictorCosts, artifact_identity


def artifact(tmp_path):
    model = torch.nn.Module()
    model.stages = torch.nn.ModuleList((torch.nn.Sequential(torch.nn.Linear(4,4)),
                                       torch.nn.Sequential(torch.nn.Linear(4,4))))
    model.post = torch.nn.Sequential(torch.nn.Linear(4,4))
    model.readout = torch.nn.Linear(4,256)
    model.merge = torch.nn.Linear(8,4)
    model.coarse_dim = 4
    values = dict(status='measured', **artifact_identity(model),
        regions={name:dict(capacity=[2,128,64], native_ms=5., replay_ms=2.,
                           capture_ms=10., retire_ms=3.) for name in ('selected','reward')})
    path = tmp_path/'costs.json'
    path.write_text(json.dumps(values))
    return model, path, values


def test_compatible_costs_preserve_accepted_scaling(tmp_path):
    model,path,values = artifact(tmp_path)
    costs = PredictorCosts(model,path,['selected','reward'])
    assert costs.get('selected',(2,128,64)) == (5.,2.,10.)
    assert costs.get('selected',(4,128,64)) == (10.,4.,10.)
    assert costs.retire('selected') == 3.


@pytest.mark.parametrize('field', ['work_features','model_parameter_shapes','model_execution','backend','gpu','torch'])
def test_incompatible_artifact_identity_fails_setup(tmp_path,field):
    model,path,values = artifact(tmp_path)
    values[field] = 'foreign'
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match=field):
        PredictorCosts(model,path,['selected','reward'])


def test_incomplete_or_unprovenanced_costs_fail_setup(tmp_path):
    model,path,values = artifact(tmp_path)
    values['status'] = 'partial'
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match='complete'):
        PredictorCosts(model,path,['selected','reward'])
    values['status'] = 'measured'
    del values['work_features']
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match='work_features'):
        PredictorCosts(model,path,['selected','reward'])


def test_execution_changes_with_identical_shapes_fail_setup(tmp_path):
    model,path,values = artifact(tmp_path)
    model.stages[1].add_module('activation', torch.nn.SiLU())
    values.update(artifact_identity(model))
    path.write_text(json.dumps(values))
    model.stages[1].activation = torch.nn.GELU()
    with pytest.raises(ValueError,match='model_execution'):
        PredictorCosts(model,path,['selected','reward'])


def test_unset_and_zero_workspace_setting_have_same_identity(tmp_path,monkeypatch):
    model,path,values = artifact(tmp_path)
    monkeypatch.delenv('TORCH_CUBLAS_WORKSPACE_CACHE',raising=False)
    unset = artifact_identity(model)
    monkeypatch.setenv('TORCH_CUBLAS_WORKSPACE_CACHE','0')
    assert artifact_identity(model) == unset


def test_shared_cost_protocol_has_distinct_roles_and_rejects_legacy(tmp_path):
    model,path,values=artifact(tmp_path)
    protocol='reward-first-shared-training-v1'
    with pytest.raises(ValueError,match='protocol'):
        PredictorCosts(model,path,['selected'],execution_protocol=protocol)
    values['execution_protocol']=protocol
    values['regions']['selected']['roles']={
        'ntp':dict(native_ms=5.,replay_ms=2.),'reward':dict(native_ms=2.,replay_ms=.5)}
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match='protocol'):
        PredictorCosts(model,path,['selected'])
    costs=PredictorCosts(model,path,['selected'],execution_protocol=protocol)
    assert costs.get('selected',(2,128,64))==(5.,2.,10.)
    assert costs.get('selected',(2,128,64),role='reward')==(2.,.5,10.)
    values['regions']['selected']['roles']['ntp']['native_ms']=6.
    path.write_text(json.dumps(values))
    with pytest.raises(ValueError,match='full-training'):
        PredictorCosts(model,path,['selected'],execution_protocol=protocol)


def test_real_route_preparation_preserves_group_and_detached_leaf_surfaces(monkeypatch):
    monkeypatch.setattr(torch, 'autocast', lambda *args, **kwargs: nullcontext())
    pattern = torch.tensor([[[.1, .9, .9, .9], [.9, .1, .9, .9], [.9, .9, .1, .9]]])
    monkeypatch.setattr(torch, 'rand_like', lambda x: pattern.expand_as(x))
    class Pool:
        def prepare(self, fine):
            return (fine*2,)
    class Model:
        emission_ceiling = .5
        pooling = [Pool()]
        def encode_policy_level(self, level, tokens):
            return torch.ones(*tokens.shape[:1], 1, tokens.size(1), 2), torch.zeros(tokens.size(0), 1, tokens.size(1))
        def policy_probability(self, logits):
            return logits.sigmoid()
        def coarse_slots(self, n, length, bucket):
            return n
    config = SimpleNamespace(group_size=3, bucket_reward_rows=True, coarse_bucket_size=1)
    selected, reward, stats = _route_anchors(Model(), config, torch.ones(2, 4, dtype=torch.long))
    assert stats['group_size'] == 3 and stats['actual_reward_rows'] == 4
    assert selected.capacity == (2, 4, 1) and reward.capacity == (4, 4, 1)
    assert selected.identity_rows
    assert all(x.is_leaf for x in selected.tensors)
    assert selected.tensors[1].requires_grad and selected.tensors[4].requires_grad
    assert all(not x.requires_grad for x in reward.tensors)


def test_automatic_training_costs_reuse_and_publish(tmp_path, monkeypatch):
    from pathlib import Path
    from experiments.tools.replay_costs import ensure_replay_costs
    model, path, values = artifact(tmp_path)
    model.gates = [object()]
    config = SimpleNamespace(replay_costs=str(path), cuda_graph_backbone=True,
        cuda_graph_reward=True, batch_size=2,
        microbatch_size=None, within_book=True, drop_book_tails=False, epochs=1,
        length=128, group_size=2, coarse_bucket_size=64, bucket_reward_rows=True)
    monkeypatch.setenv('BYTE_REPLAY_COST_CACHE', str(tmp_path/'cache'))
    calls=[]
    def worker(command, **kwargs):
        calls.append(command)
        Path(command[command.index('--output')+1]).write_text(json.dumps(values))
    monkeypatch.setattr('experiments.tools.replay_costs.subprocess.run', worker)
    assert ensure_replay_costs(model, config) == str(path.resolve())
    assert not calls
    # Foreign explicit data must not replace the matching cache or be overwritten.
    foreign = dict(values, gpu='foreign')
    path.write_text(json.dumps(foreign))
    before = torch.get_rng_state().clone()
    resolved = ensure_replay_costs(model, config)
    assert len(calls) == 1 and resolved != str(path)
    assert torch.equal(before, torch.get_rng_state())
    assert json.loads(path.read_text())['gpu'] == 'foreign'
    assert ensure_replay_costs(model, config) == resolved
    assert len(calls) == 1
    assert not list((tmp_path/'cache').glob('prepare-*'))


def test_automatic_costs_do_not_publish_partial_data(tmp_path, monkeypatch):
    from pathlib import Path
    from experiments.tools.replay_costs import ensure_replay_costs
    model, path, values = artifact(tmp_path)
    model.gates = [object()]
    config = SimpleNamespace(replay_costs=None, cuda_graph_backbone=True,
        cuda_graph_reward=True, batch_size=2,
        microbatch_size=None, within_book=True, drop_book_tails=False, epochs=1,
        length=128, group_size=2, coarse_bucket_size=64, bucket_reward_rows=True)
    monkeypatch.setenv('BYTE_REPLAY_COST_CACHE', str(tmp_path/'cache'))
    def worker(command, **kwargs):
        Path(command[command.index('--output')+1]).write_text(json.dumps(dict(values, status='partial')))
    monkeypatch.setattr('experiments.tools.replay_costs.subprocess.run', worker)
    with pytest.raises(ValueError, match='complete'):
        ensure_replay_costs(model, config)
    assert not list((tmp_path/'cache').iterdir())
    model.gates = []
    assert ensure_replay_costs(model, config) is None
