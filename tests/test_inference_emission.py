import argparse
import pytest
import torch
from model.architecture.attention_hierarchy import AttentionHierarchy
from experiments.tools.experiment import score


def test_inference_threshold_and_explicit_sampling():
    model = AttentionHierarchy((1,1), dim=8)
    assert model._inference_threshold('auto') is None
    model.eval()
    assert model._inference_threshold('auto') == .5
    assert model._inference_threshold(None) is None
    assert model._inference_threshold(.3) == .3
    class Spy:
        training = False
        def __call__(self, tokens, group, **kwargs): return kwargs
    config=argparse.Namespace(group_size=5)
    assert score(Spy(),None,config)['threshold'] == .5
    config.stochastic_evaluation=True
    assert score(Spy(),None,config)['threshold'] is None
    assert score(Spy(),None,config,threshold=.5)['threshold'] == .5
    Spy.training=True
    assert 'threshold' not in score(Spy(),None,config)
    class TrainingReplay:
        def __call__(self, tokens, group, **kwargs): return kwargs
    assert 'threshold' not in score(TrainingReplay(),None,config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='FlexAttention needs CUDA')
@pytest.mark.slow
def test_eval_default_matches_explicit_threshold():
    torch.manual_seed(42)
    model = AttentionHierarchy((1,1),dim=32,heads=1,window=16).cuda().eval()
    # At p=.5, deterministic emission must include ties; random masks differ.
    for gate in model.gates: gate.bias.data.zero_()
    tokens=torch.randint(256,(1,32),device='cuda')
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        a=model(tokens,2)
        b=model(tokens,2,threshold=.5)
        sampled=model(tokens,2,threshold=None)
    for x,y in zip(a['actions'],b['actions']):
        assert torch.equal(x,y)
    assert a['actions'][0].all()
    assert not sampled['actions'][0].all()
    torch.testing.assert_close(a['byte_loss'],b['byte_loss'])
    model.train()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        train=model(tokens,2)
    assert not train['actions'][0].all()
