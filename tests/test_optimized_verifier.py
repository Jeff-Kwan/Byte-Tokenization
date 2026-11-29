import copy

import pytest
import torch

from experiments.verify_optimized_pg19 import compare,cpu_snapshot,parse_args,route_cases


def example():
    return dict(scalars=dict(loss=1.,byte_loss=1.,route_loss=0.),costs=torch.ones(2,8,64),
                gradients=dict(active=torch.tensor([1.,2.]),unused=None),
                after=dict(weights=dict(active=torch.tensor([.3,.4]),unused=torch.tensor([.1])),
                           optimizer=dict(state={0:dict(step=torch.tensor(3.),exp_avg=torch.tensor([.1,.2]),
                                                        exp_avg_sq=torch.tensor([.01,.02]))},
                                          param_groups=[dict(params=[0,1],lr=.001,lr_multiplier=1.)])))


def test_partial_fixture_keeps_g8_and_unequal_original_multiplicities():
    base=torch.zeros(8,8,96,dtype=torch.bool)
    for route in range(8):base[:,route,route]=True
    cases=route_cases(base)
    assert set(cases)=={'partial','identical','unique','all_off','all_emit'}
    assert all(mask.shape==(8,8,96) for mask in cases.values())
    assert torch.equal(cases['partial'][0],base[0,[0,0,0,1,1,2,2,2]])
    assert torch.equal(cases['partial'][1],base[1,[0,0,0,0,0,0,1,1]])
    assert [torch.unique(row,dim=0).size(0) for row in cases['partial']]==[3,2,2,4,3,2,2,4]
    assert all(torch.unique(row,dim=0).size(0)==8 for row in cases['unique'])
    assert not cases['partial'][...,-32:].any()
    assert not cases['all_off'].any() and cases['all_emit'].all()
    assert torch.equal(base[...,0].sum(),torch.tensor(8))  # Inputs were not mutated.


def test_cpu_snapshots_do_not_alias_later_optimizer_mutations():
    original=example();saved=cpu_snapshot(original)
    original['after']['optimizer']['state'][0]['exp_avg'].zero_()
    original['gradients']['active'].zero_()
    assert saved['after']['optimizer']['state'][0]['exp_avg'].tolist()==pytest.approx([.1,.2])
    assert saved['gradients']['active'].tolist()==[1.,2.]
    assert compare(saved,copy.deepcopy(saved))['passed']


@pytest.mark.parametrize('change,expected',[
    (lambda r:r['gradients'].__setitem__('unused',torch.zeros(1)),'Gradient None mismatch'),
    (lambda r:r['gradients'].pop('unused'),'Parameter gradient key mismatch'),
    (lambda r:r['scalars'].pop('route_loss'),'Scalar key mismatch'),
    (lambda r:r['after']['optimizer']['state'][0].__setitem__('step',torch.tensor(4.)),'AdamW step mismatch'),
    (lambda r:r['after']['optimizer']['state'][0]['exp_avg'].mul_(2),'AdamW exp_avg relative L2'),
    (lambda r:r['after']['weights']['active'].add_(.01),'AdamW parameter max difference'),
    (lambda r:r['gradients']['active'].fill_(float('nan')),'Nonfinite gradient'),
])
def test_verifier_rejects_semantics_or_numerical_failures(change,expected):
    reference=example();candidate=copy.deepcopy(reference);change(candidate)
    result=compare(reference,candidate)
    assert not result['passed']
    assert any(expected in failure for failure in result['failures'])


def test_zero_reference_gradient_does_not_hide_nonzero_candidate():
    reference=example();reference['gradients']['active'].zero_()
    candidate=copy.deepcopy(reference);candidate['gradients']['active'].fill_(1e-6)
    result=compare(reference,candidate)
    assert not result['passed'] and result['gradient']['relative_l2'] is None


def test_verifier_defaults_and_execution_choices_are_explicit():
    args=parse_args(['--layout','hierarchy','--output','unused'])
    assert args.repeats==4 and args.warmup_per_case==8
    assert args.checkpoint.endswith('weights-step-20000.pt')
    tuned=parse_args(['--layout','hierarchy','--output','unused','--coarse-cache','3','--reward-admission-hits','2'])
    assert tuned.coarse_cache==3 and tuned.reward_admission_hits==2
    with pytest.raises(SystemExit):parse_args(['--layout','hierarchy','--output','unused','--warmup-per-case','3'])


def test_deterministic_policy_is_explicit_before_cuda_and_unsupported_ops_fail(monkeypatch):
    from experiments.verify_optimized_pg19 import configure_backend
    import os
    args=parse_args(['--layout','hierarchy','--output','unused','--deterministic'])
    assert args.deterministic
    requested=[]
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG',raising=False)
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:False)
    monkeypatch.setattr(torch,'use_deterministic_algorithms',lambda mode,**options:requested.append((mode,options)))
    configure_backend(args)
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    assert requested==[(True,dict(warn_only=False))]
    monkeypatch.setattr(torch.cuda,'is_initialized',lambda:True)
    with pytest.raises(RuntimeError,match='before CUDA'):configure_backend(args)
