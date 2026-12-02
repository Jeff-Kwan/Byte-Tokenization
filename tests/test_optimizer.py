from argparse import Namespace

import torch

from experiments.experiment import cosine_lr, learning_rate_metrics, make_optimizer, set_learning_rate


def test_gate_learning_rate_default_override_and_cosine():
    model = torch.nn.Module()
    model.gates = torch.nn.ModuleList([torch.nn.Linear(2, 1)])
    model.backbone = torch.nn.Linear(2, 1)
    for multiplier in (None, 1.):
        optimizer = (make_optimizer(model, 3e-4) if multiplier is None else
                     make_optimizer(model, 3e-4, multiplier))
        main, gate = optimizer.param_groups[0], optimizer.param_groups[2]
        assert {id(p) for g in optimizer.param_groups[2:] for p in g['params']} == {id(p) for p in model.gates.parameters()}
        assert {id(p) for g in optimizer.param_groups[:2] for p in g['params']} == {id(p) for p in model.backbone.parameters()}
        ratio = .1 if multiplier is None else multiplier
        for step in (1, 50, 100):
            lr = cosine_lr(step, 100, 3e-4)
            set_learning_rate(optimizer, lr)
            assert main['lr'] == lr
            assert gate['lr'] == lr * ratio
            logged = learning_rate_metrics(Namespace(gate_lr_multiplier=ratio), lr)
            assert logged == dict(lr=main['lr'], gate_lr=gate['lr'])
        for p in model.parameters():
            p.data.fill_(1.)
            p.grad = torch.ones_like(p)
        set_learning_rate(optimizer, 3e-4)
        optimizer.step()
        actual_ratio = (1 - model.gates[0].weight[0, 0]) / (1 - model.backbone.weight[0, 0])
        torch.testing.assert_close(actual_ratio, torch.tensor(ratio), atol=1e-3, rtol=0)


def test_tokenizer_learning_rate_group_covers_fine_encoder():
    import pytest
    from experiments.experiment import tokenizer_parameters
    from model.attention_hierarchy import AttentionHierarchy

    model = AttentionHierarchy((1, 1))
    optimizer = make_optimizer(model, 1e-3, 1., .25)
    main = optimizer.param_groups[0]
    tokenizer = next(g for g in optimizer.param_groups if g["lr_multiplier"] == .25)
    expected = {id(p) for module in (model.embedding, model.stages[0], *model.gates,
                                     *model.pooling, *model.pool_norms, model.merge)
                for p in module.parameters()}
    assert {id(p) for p in tokenizer_parameters(model)} == expected
    assert {id(p) for g in optimizer.param_groups if g['lr_multiplier']==.25 for p in g['params']} == expected
    assert {id(p) for g in optimizer.param_groups if g['lr_multiplier']==1. for p in g['params']} == {id(p) for p in model.parameters()} - expected
    for lr in (1e-3, 3e-4):
        set_learning_rate(optimizer, lr)
        assert main['lr'] == lr
        assert tokenizer['lr'] == lr * .25
        logged = learning_rate_metrics(Namespace(gate_lr_multiplier=1., tokenizer_lr_multiplier=.25), lr)
        assert logged == dict(lr=main['lr'], gate_lr=tokenizer['lr'], tokenizer_lr=tokenizer['lr'])
    for bad_multiplier, bad_gate in ((0., 1.), (-.1, 1.), (.25, .1)):
        with pytest.raises(ValueError):
            make_optimizer(model, 1e-3, bad_gate, bad_multiplier)


def test_centered_gate_readout_decay_preserves_other_decay_and_lr():
    import pytest
    from model.attention_hierarchy import AttentionHierarchy
    for tokenizer in [None,.25]:
        model=AttentionHierarchy((1,1),dim=8,emission_gate='mlp-centered')
        opt=make_optimizer(model,.001,.1 if tokenizer is None else 1.,tokenizer,
                           gate_output_weight_decay=.1)
        output=model.gates[0][-1];seen=[]
        for group in opt.param_groups:
            for p in group['params']:
                seen.append(id(p))
                exempt = any(p is getattr(module, 'bias', None) or (isinstance(module, (torch.nn.RMSNorm, torch.nn.LayerNorm)) and any(p is q for q in module.parameters(recurse=False))) for module in model.modules())
                assert group['weight_decay']==(0. if exempt else (.1 if p is output.weight else .01))
                p.data.fill_(1.);p.grad=torch.zeros_like(p)
        assert len(seen)==len(set(seen))==len(list(model.parameters()))
        set_learning_rate(opt,.002)
        expected={id(p):1-group['lr']*group['weight_decay'] for group in opt.param_groups for p in group['params']}
        opt.step()
        for p in model.parameters():torch.testing.assert_close(p,torch.full_like(p,expected[id(p)]))
        # Centered activation is mean-zero and L2 normalized, without affine terms.
        activation=model.gates[0][2](torch.randn(3,8))
        torch.testing.assert_close(activation.mean(-1),torch.zeros(3),atol=1e-7,rtol=0)
        torch.testing.assert_close(activation.norm(dim=-1),torch.ones(3))
    for invalid in [-.1,float('nan'),float('inf')]:
        with pytest.raises(ValueError):make_optimizer(model,.001,gate_output_weight_decay=invalid)



def test_global_clipping_precedes_adamw_across_parameter_groups():
    from experiments.experiment import optimizer_step
    model=torch.nn.Linear(1,1)
    model.weight.grad=torch.full_like(model.weight,3.)
    model.bias.grad=torch.full_like(model.bias,4.)
    opt=torch.optim.AdamW([{'params':[model.weight]},{'params':[model.bias]}],lr=.001)
    norm=optimizer_step(model,opt,1.)
    torch.testing.assert_close(norm,torch.tensor(5.))
    torch.testing.assert_close(model.weight.grad,torch.full_like(model.weight,.6))
    torch.testing.assert_close(model.bias.grad,torch.full_like(model.bias,.8))
    torch.testing.assert_close(opt.state[model.weight]['exp_avg'],torch.full_like(model.weight,.06))
    torch.testing.assert_close(opt.state[model.bias]['exp_avg'],torch.full_like(model.bias,.08))


def test_cosine_floor_and_configurable_weight_decay():
    from experiments.experiment import cosine_lr
    assert cosine_lr(1,101,.001,.0001)==.001
    assert cosine_lr(101,101,.001,.0001)==.0001
    assert abs(cosine_lr(51,101,.001,.0001)-.00055)<1e-12
    assert cosine_lr(101,101,.001)==0.
    model=torch.nn.Linear(2,1)
    optimizer=make_optimizer(model,.001,weight_decay=.1)
    for p in model.parameters():p.data.fill_(1.);p.grad=torch.zeros_like(p)
    optimizer.step()
    torch.testing.assert_close(model.weight,torch.full_like(model.weight,.9999))
    torch.testing.assert_close(model.bias,torch.ones_like(model.bias))
    assert {g['weight_decay'] for g in optimizer.param_groups}=={0.,.1}


def test_decay_exclusions_preserve_vector_weights_none_and_adamw_state():
    import copy
    model=torch.nn.Module()
    model.norm=torch.nn.RMSNorm(3)
    model.layer=torch.nn.Linear(3,2)
    model.vector=torch.nn.Parameter(torch.ones(3))
    model.unused=torch.nn.Parameter(torch.ones(2))
    other=copy.deepcopy(model)
    actual=make_optimizer(model,.01,weight_decay=.2)
    named=dict(other.named_parameters())
    reference=torch.optim.AdamW([
        dict(params=[named[n] for n in ('layer.weight','vector','unused')],weight_decay=.2),
        dict(params=[named[n] for n in ('layer.bias','norm.weight')],weight_decay=0.)],lr=.01)
    for _ in range(3):
        for left,right in zip(model.parameters(),other.parameters()):
            left.grad=None if left is model.unused else torch.full_like(left,.3)
            right.grad=None if left.grad is None else left.grad.clone()
        actual.step();reference.step()
        for left,right in zip(model.parameters(),other.parameters()):
            torch.testing.assert_close(left,right,atol=0,rtol=0)
            assert (left in actual.state)==(right in reference.state)
            for k in actual.state.get(left,{}):torch.testing.assert_close(actual.state[left][k],reference.state[right][k],atol=0,rtol=0)
    assert model.unused not in actual.state
