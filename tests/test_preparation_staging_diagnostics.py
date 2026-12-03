"""CPU controls for diagnostic staging; these do not validate CUDA kernels."""
import torch
import pytest
from experiments.preparation_staging_diagnostics import staged_backward


@pytest.mark.parametrize('layout',['contiguous','transpose','expanded','offset'])
def test_staging_matches_copy_and_fences_before_replay(layout):
    base=torch.arange(16.).reshape(4,4)
    source={'contiguous':base,'transpose':base.t(),
            'expanded':base[:1].expand(4,4),
            'offset':torch.arange(20.).reshape(5,4)[1:]}[layout]
    destination=torch.full((4,4),-99.)
    events=[]
    class Graph:
        def replay(self):
            torch.testing.assert_close(destination,source)
            events.append('actual_replay')
    returned=torch.ones(3)
    fn=staged_backward((destination,),(returned,),Graph(),
        lambda event,**kw:events.append(event),lambda:events.append('sync'))
    out=fn(None,source)
    assert out[0].data_ptr()==returned.data_ptr()
    assert events.index('copy_complete')<events.index('actual_replay')
    assert events[-1]=='replay_complete'


def test_same_pointer_layout_difference_is_not_validated_by_torch_rule():
    destination=torch.arange(9.).reshape(3,3)
    source=destination.t();expected=source.clone()
    events=[]
    class Graph:
        def replay(self):pass
    fn=staged_backward((destination,),(),Graph(),lambda event,**kw:events.append(event),lambda:None)
    fn(None,source)
    assert 'copy_skipped_same_pointer' in events
    assert not torch.equal(destination,expected)


def test_partial_overlap_is_rejected_by_copy():
    buffer=torch.arange(10.)
    class Graph:
        def replay(self):raise AssertionError('must fail before replay')
    fn=staged_backward((buffer[:-1],),(),Graph(),lambda *a,**k:None,lambda:None)
    with pytest.raises(RuntimeError,match='single memory location'):
        fn(None,buffer[1:])


@pytest.mark.slow
@pytest.mark.cpu
def test_context_wraps_generated_backward_and_restores_it(monkeypatch,tmp_path):
    from execution import capture
    from execution.lifetime import OwnedReplay
    from experiments.preparation_staging_diagnostics import preparation_staging_fences
    static_grad_outputs=(torch.zeros(2),)
    static_grad_inputs=(torch.ones(2),)
    class Graph:
        def replay(self):pass
    bwd_graph=Graph()
    class Graphed(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x*2
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx,*grads):
            for g,grad in zip(static_grad_outputs,grads):g.copy_(grad)
            bwd_graph.replay()
            return tuple(b.detach() for b in static_grad_inputs)
    def replay(x):return Graphed.apply(x)
    owner=OwnedReplay(replay)
    original_backward=Graphed.backward
    original_capture=lambda *a,**kw:owner
    monkeypatch.setattr(capture,'capture_autograd',original_capture)
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:None)
    class PreparationRegion:pass
    path=tmp_path/'events.jsonl'
    with preparation_staging_fences(path):
        captured=capture.capture_autograd(PreparationRegion(),())
        x=torch.ones(2,requires_grad=True);captured(x).sum().backward()
        torch.testing.assert_close(x.grad,torch.ones(2))
    assert Graphed.backward is original_backward
    assert capture.capture_autograd is original_capture
    assert 'replay_complete' in path.read_text()
