import argparse
import pytest
import torch
from torch import nn
from model.architecture.variable_width_attention import VariableWidthAttentionBaseline
from model.architecture.attention_hierarchy import LocalAttentionBlock
from experiments.tools.experiment import models


def test_layout_and_factory():
    config=argparse.Namespace(layers_per_scale=[[4]],width=64,head_dim=32,
        lambda_byte=1.,lambda_route=1.,layer_widths=[32,64,64,32],attention_window=512)
    name,m=next(iter(models(config,torch.device('cpu')).items()))
    assert name=='4-widths-32-64-64-32'
    blocks=[b for b in m.modules() if isinstance(b,LocalAttentionBlock)]
    assert [b.attention.qkv.in_features for b in blocks]==[32,64,64,32]
    assert all(b.attention.heads==2 and b.attention.window==512 for b in blocks)
    assert [type(b) for b in m.stages[0]]==[LocalAttentionBlock,nn.RMSNorm,nn.Linear,LocalAttentionBlock,LocalAttentionBlock,nn.RMSNorm,nn.Linear,LocalAttentionBlock]
    assert m.embedding.embedding_dim==32 and m.readout.in_features==32
    assert not m.gates and all(b.bias is None for b in m.stages[0] if isinstance(b,nn.Linear))
    with pytest.raises(ValueError):VariableWidthAttentionBaseline((3,))


def test_invalid_layer_mixers():
    with pytest.raises(ValueError,match='one swa/global-rope'):
        VariableWidthAttentionBaseline((4,),layer_mixers=['swa'])
