import torch

from experiments.tools.experiment import cosine_lr
from experiments.tools.optimizer import make_optimizer, set_learning_rate


def test_shared_learning_rate_and_schedule_include_gate():
    model = torch.nn.Module()
    model.gates = torch.nn.ModuleList([torch.nn.Linear(2, 1)])
    model.backbone = torch.nn.Linear(2, 1)
    optimizer = make_optimizer(model, 3e-4, weight_decay=.1)
    assert len(optimizer.param_groups) == 2
    assert all('lr_multiplier' not in group for group in optimizer.param_groups)
    assert {id(p) for group in optimizer.param_groups for p in group['params']} == {id(p) for p in model.parameters()}
    for step in (1, 50, 100):
        lr = cosine_lr(step, 100, 3e-4)
        set_learning_rate(optimizer, lr)
        assert all(group['lr'] == lr for group in optimizer.param_groups)
    for p in model.parameters():
        p.data.fill_(1.)
        p.grad = torch.ones_like(p)
    set_learning_rate(optimizer, 3e-4)
    optimizer.step()
    torch.testing.assert_close(model.gates[0].weight, model.backbone.weight, atol=0, rtol=0)
    torch.testing.assert_close(model.gates[0].bias, model.backbone.bias, atol=0, rtol=0)
    # Full-step capture changes LR storage to tensors; scheduling preserves it.
    for group in optimizer.param_groups:
        group['lr'] = torch.tensor(group['lr'])
    rates = [group['lr'] for group in optimizer.param_groups]
    set_learning_rate(optimizer, 1e-4)
    for group, value in zip(optimizer.param_groups, rates):
        assert group['lr'] is value
        torch.testing.assert_close(value, torch.tensor(1e-4))


def test_cosine_floor_and_configurable_weight_decay():
    from experiments.tools.experiment import cosine_lr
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
