"""Public backward hooks preserve diagnostics without inspecting graph closures."""
import gc
import json
from types import MappingProxyType
import weakref
import pytest
import torch
from execution import capture
from experiments.replay_diagnostics import synchronize_replay_backwards


class Owner:
    identity = 17


def fake_capture(*args, **kwargs):
    class Function(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2, x * 3
        @staticmethod
        def backward(ctx, a, b):
            return a * 2 + b * 3
    owner = Owner()
    owner.replay = Function.apply
    return owner


def test_public_hooks_snapshot_fences_restore_and_release(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, 'capture_autograd', fake_capture)
    calls=[]; snapshots=[]
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: calls.append('sync'))
    with synchronize_replay_backwards(tmp_path/'nodes.jsonl', annotations=False,
            snapshot=lambda label, owner, grads: snapshots.append((label, owner.identity, tuple(g.clone() for g in grads)))):
        owner = capture.capture_autograd(torch.nn.Identity())
        x = torch.ones(2, requires_grad=True)
        a, b = owner.replay(x)
        (a + b).sum().backward()
        assert torch.equal(x.grad, torch.full_like(x, 5))
        assert calls == ['sync', 'sync']
        assert snapshots[0][:2] == ('Identity', 17) and len(snapshots[0][2]) == 2
        owner_ref = weakref.ref(owner)
        del owner, a, b
        gc.collect()
        assert owner_ref() is None
    assert capture.capture_autograd is fake_capture
    rows = [json.loads(line) for line in (tmp_path/'nodes.jsonl').read_text().splitlines()]
    assert [row['event'] for row in rows] == ['begin', 'input_fence', 'gpu_complete']


def test_public_hook_post_fence_localizes_node_error(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, 'capture_autograd', fake_capture)
    calls=[]
    def fence():
        calls.append(None)
        if len(calls) == 2:
            raise RuntimeError('simulated CUDA fault')
    monkeypatch.setattr(torch.cuda, 'synchronize', fence)
    with synchronize_replay_backwards(tmp_path/'nodes.jsonl', annotations=False):
        owner=capture.capture_autograd(torch.nn.Identity())
        x=torch.ones(2, requires_grad=True)
        a,b=owner.replay(x)
        with pytest.raises(RuntimeError, match='simulated CUDA fault'):
            (a+b).sum().backward()
    rows=[json.loads(line) for line in (tmp_path/'nodes.jsonl').read_text().splitlines()]
    assert rows[-1]['event']=='error' and rows[-1]['phase']=='node'


def test_annotations_are_explicit_and_opt_in(tmp_path, monkeypatch):
    from torch.cuda import graph_annotations
    observed=[]
    def capture_mock(*args, **kwargs):
        observed.append(kwargs)
        return fake_capture()
    monkeypatch.setattr(capture,'capture_autograd',capture_mock)
    monkeypatch.setattr(graph_annotations,'is_available',lambda:True)
    registry={17:{'name':'Identity'}}
    monkeypatch.setattr(graph_annotations,'get_kernel_annotations',lambda:MappingProxyType(registry))
    path=tmp_path/'nodes.jsonl'
    with synchronize_replay_backwards(path):
        capture.capture_autograd(torch.nn.Identity())
        registry.clear()  # Native graph retirement drops live annotation entries.
    assert observed == [{'enable_annotations':True}]
    assert json.loads((tmp_path/'nodes.jsonl.annotations.json').read_text()) == {'17':{'name':'Identity'}}
    assert json.loads(path.read_text().splitlines()[0]) == {'event':'annotation_support','available':True}
