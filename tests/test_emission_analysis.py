import argparse
from contextlib import nullcontext
import json

import numpy as np
import pytest
import torch

from experiments import analyze_emissions as probe


@pytest.mark.parametrize('masks,within_book', [
    ([[False, True, False, True], [False, True, True, False]], False),
    ([[False] * 4] * 2, True),
    ([[False, False, False, True]] * 2, False),
])
def test_placement_report_uses_emitted_boundaries(tmp_path, monkeypatch, masks, within_book):
    config = dict(data='unused', eval_split='validation', length=4, group_size=2,
                  layers_per_scale=[[1, 1]], within_book=within_book)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    actions = torch.tensor([masks])
    tokens = torch.tensor([[ord('a'), ord(' '), ord('b'), ord('!')]])

    class Model:
        def load_state_dict(self, state):
            pass

        def eval(self):
            pass

        def __call__(self, tokens, routes):
            return {'actions': (actions,)}

    monkeypatch.setattr(probe, 'parse_args', lambda: argparse.Namespace(
        run=str(tmp_path), windows=1, batch=1, passage=4, seed=1234))
    monkeypatch.setattr(probe, 'open_bytes', lambda *a: np.zeros(4, dtype=np.uint8))

    def book_windows(*args):
        assert within_book
        return {0: 4}

    monkeypatch.setattr(probe, 'book_windows', book_windows)
    monkeypatch.setattr(probe, 'windows', lambda *a: tokens)
    monkeypatch.setattr(probe, 'models', lambda *a: {'1-1': Model()})
    monkeypatch.setattr(probe, 'autocast', lambda *a: nullcontext())
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: {'1-1': {}})
    probe.main()
    text = (tmp_path / 'emission-placement.json').read_text()
    assert 'NaN' not in text
    report = json.loads(text)
    assert report['eligible_positions'] == 6
    if actions[..., :-1].any():
        assert report['emissions'] == 4
        assert report['classified_emissions'] == 3
        assert report['rate'] == .5
        space = report['categories']['after_space']
        assert space['observed_rate'] == pytest.approx(2 / 3)
        assert space['chance_rate'] == pytest.approx(1 / 3)
        assert space['lift'] == pytest.approx(2.)
        assert report['patch_bytes']['mean'] == 1.75
    else:
        assert report['classified_emissions'] == report['rate'] == 0
        assert all(c['observed_rate'] == 0 and c['lift'] is None
                   for c in report['categories'].values())
        if actions.any():
            assert report['emissions'] == 2
            assert report['patch_bytes']['mean'] == 4.
        else:
            assert report['emissions'] == 0
            assert all(value is None for value in report['patch_bytes'].values())


def test_policy_probe_uses_non_book_data_and_configured_routes(tmp_path, monkeypatch):
    from experiments import probe_emission_policy as policy

    config = dict(data='unused', eval_split='validation', length=4, group_size=3,
                  layers_per_scale=[[1, 1]], within_book=False)
    (tmp_path / 'config.json').write_text(json.dumps(config))
    calls = []

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(256, 2)
            self.stages = torch.nn.ModuleList([torch.nn.Identity()])
            self.gates = torch.nn.ModuleList([torch.nn.Linear(2, 1)])
            torch.nn.init.zeros_(self.gates[0].weight)
            torch.nn.init.constant_(self.gates[0].bias, 20.)

        def load_state_dict(self, state):
            pass

        def forward(self, tokens, routes, actions=None, **kwargs):
            calls.append(routes)
            if actions is None:
                actions = (torch.ones(1, routes, 4, dtype=torch.bool),)
            return dict(byte_loss=torch.tensor(1.), actions=actions)

    monkeypatch.setattr('sys.argv', ['probe', '--run', str(tmp_path), '--windows', '1'])
    monkeypatch.setattr(policy, 'open_bytes', lambda *a: np.zeros(4, dtype=np.uint8))
    monkeypatch.setattr(policy, 'windows', lambda *a: torch.zeros(1, 4, dtype=torch.long))
    monkeypatch.setattr(policy, 'models', lambda *a: {'1-1': Model()})
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: {'1-1': {}})
    policy.main()
    report = json.loads((tmp_path / 'emission-policy-probe.json').read_text())
    assert calls == [3, 2, 2, 2, 2, 2]
    assert report['learned']['emission_rate'] == 1.
    assert report['all_off']['emission_rate'] == 0.


@pytest.mark.parametrize('mode', ['learned', 'random'])
def test_policy_sampling_uses_local_seed_across_windows(monkeypatch, mode):
    from experiments import probe_emission_policy as policy

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(256, 2)
            self.stages = torch.nn.ModuleList([torch.nn.Identity()])
            self.gates = torch.nn.ModuleList([torch.nn.Linear(2, 1)])
            torch.nn.init.zeros_(self.gates[0].weight)
            torch.nn.init.zeros_(self.gates[0].bias)
            self.masks = []

        def forward(self, tokens, routes, actions=None, **kwargs):
            assert actions is not None
            assert actions[0].shape == (1, routes, tokens.size(1))
            self.masks.append(actions[0].clone())
            return dict(byte_loss=1 + actions[0].float().mean(), actions=actions)

    model = Model().eval()
    monkeypatch.setattr(policy, 'autocast', lambda *a: nullcontext())
    data = np.zeros(512, dtype=np.uint8)

    def sample(seed):
        model.masks.clear()
        before = torch.get_rng_state().clone()
        report = policy.evaluate(model, data, [0, 256], [256, 256], mode, seed, group_size=3)
        assert torch.equal(before, torch.get_rng_state())
        return torch.cat(model.masks), report

    first, a = sample(17)
    torch.rand(100)  # Unrelated caller activity must not affect policy samples.
    repeated, b = sample(17)
    different, _ = sample(18)
    assert torch.equal(first, repeated)
    assert not torch.equal(first, different)
    assert not torch.equal(first[0], first[1])  # Stream advances between windows.
    assert a['nll'] == b['nll']
    assert a['emission_rate'] == b['emission_rate']
