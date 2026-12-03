"""Prepared protocol checks; GPU tests are explicitly selected by the readiness queue."""
import copy
import pytest
import torch
from experiments.hierarchy_readiness import config,runtime
from experiments.experiment import models,make_optimizer,set_learning_rate


@pytest.mark.slow
def test_hierarchy_protocol_cpu():
    # The readiness default moved from the pruned 32D preset to the 128D preset.
    c=config()
    assert (c.batch_size,c.length,c.group_size,c.epochs)==(16,16384,3,1)
    assert c.layers_per_scale==[[1,2]] and c.post_fine_layers==1
    assert (c.width,c.coarse_width,c.head_dim,c.attention_window)==(128,128,32,512)
    assert c.scale_integration=='film' and c.pooling=='mean-query-flex'
    assert c.coarse_bucket_size==1024 and c.reward_graph_admission_hits==4
    assert c.routing_decay==.999
    assert (c.lambda_emit,c.lambda_gate_confidence,c.gate_confidence_bound)==(.5,0.,4)
    assert (c.lr,c.min_lr,c.weight_decay)==(.001,.0001,.1)
    assert (c.log_every,c.checkpoint_every)==(200,1000)
    assert not c.cuda_graph_train_step and not c.compile_whole_baseline
    _,m=next(iter(models(c,torch.device('cpu')).items()))
    from model.pooling import FlexMeanQueryAttentionPool
    from model.scale_integration import FiLMFusion
    assert isinstance(m.pooling[0],FlexMeanQueryAttentionPool)
    assert m.pooling[0].value.in_features==128 and m.pooling[0].output.out_features==128
    assert isinstance(m.merge,FiLMFusion)
    # Hardwired squared mean-probability penalty (power 2, no option).
    z=torch.tensor([[[-6.,-4.,0.,4.,6.]]],requires_grad=True)
    actions=torch.zeros(1,3,5,dtype=torch.bool);eligible=torch.ones_like(actions);eligible[...,-1]=False
    costs=torch.zeros(1,3,5)
    result=m._result([],None,[(z.expand_as(actions),actions,eligible)],byte_objective=(None,costs))
    expected=.5*z[...,:4].sigmoid().mean().square()
    torch.testing.assert_close(result['loss'],expected)
    torch.testing.assert_close(torch.autograd.grad(result['loss'],z)[0],torch.autograd.grad(expected,z)[0])
