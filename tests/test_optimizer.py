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
        main, gate = optimizer.param_groups
        assert {id(p) for p in gate['params']} == {id(p) for p in model.gates.parameters()}
        assert {id(p) for p in main['params']} == {id(p) for p in model.backbone.parameters()}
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
    main, tokenizer = optimizer.param_groups
    expected = {id(p) for module in (model.embedding, model.stages[0], *model.gates,
                                     *model.pooling, *model.pool_norms, model.merge)
                for p in module.parameters()}
    assert {id(p) for p in tokenizer_parameters(model)} == expected
    assert {id(p) for p in tokenizer['params']} == expected
    assert {id(p) for p in main['params']} == {id(p) for p in model.parameters()} - expected
    for lr in (1e-3, 3e-4):
        set_learning_rate(optimizer, lr)
        assert main['lr'] == lr
        assert tokenizer['lr'] == lr * .25
        logged = learning_rate_metrics(Namespace(gate_lr_multiplier=1., tokenizer_lr_multiplier=.25), lr)
        assert logged == dict(lr=main['lr'], gate_lr=tokenizer['lr'], tokenizer_lr=tokenizer['lr'])
    for bad_multiplier, bad_gate in ((0., 1.), (-.1, 1.), (.25, .1)):
        with pytest.raises(ValueError):
            make_optimizer(model, 1e-3, bad_gate, bad_multiplier)
