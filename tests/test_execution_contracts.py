"""Generic replay contracts without architecture or objective dependencies."""
import gc
import weakref
import pytest
import torch
from cuda_runtime.cache import ReplayCache
from cuda_runtime.lifetime import OwnedReplay
from cuda_runtime.staging import OutputRegistry,BorrowedInputs


def test_owned_buffers_reject_overlap_and_retained_backward():
    owner=OwnedReplay(lambda x:x.square())
    x=torch.ones(3,requires_grad=True)
    y=owner(x)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward(retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    y.sum().backward()  # Completing backward releases saved buffer use.
    z=owner(x);z.sum().backward()
    del y,z;gc.collect()
    assert not owner.in_use


def test_registry_requires_published_tensor_and_complete_metadata():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry();x=torch.arange(16.).view(4,4)
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].owner is owner
    key=registry.borrow((x,))[0].key
    assert registry.borrow((x.detach(),))[0].key==key
    assert registry.borrow((x.view_as(x),x[:,1:],x.clone()))=={}
    registry.clear();assert registry.borrow((x,))=={}
    registry.publish(x,owner,'hidden')
    assert registry.borrow((x,))[0].key==key  # No execution marker in keys.
    x.transpose_(0,1)
    assert registry.borrow((x,))=={}


def test_registry_never_matches_unrelated_empty_storage_by_zero_pointer():
    owner=OwnedReplay(lambda x:x)
    registry=OutputRegistry()
    source=torch.empty(0);other=torch.empty(0)
    assert source.data_ptr()==other.data_ptr()==0
    registry.publish(source,owner,'empty')
    assert registry.borrow((source,))[0].owner is owner
    assert registry.borrow((other,))=={}
    assert registry.borrow((source.detach(),))=={}  # No pointer-only empty aliases.


def test_borrowed_contract_checks_before_replay_can_overwrite_producer():
    producer=OwnedReplay(lambda x:x)
    source=torch.ones(2,2,requires_grad=True)
    registry=OutputRegistry();registry.publish(source,producer,'fine')
    captured=source.detach()  # Capture's gradient flag differs from publication.
    bindings=registry.borrow((captured,))
    calls=[]
    def replay(value):
        # Model make_graphed_callables' staging rule: a different pointer copies
        # into its static sample, which aliases producer-owned source storage.
        calls.append(True)
        if value.data_ptr()!=captured.data_ptr():captured.copy_(value)
        return captured*2
    consumer=OwnedReplay(replay,input_contract=BorrowedInputs.capture((captured,),bindings))
    torch.testing.assert_close(consumer(captured.detach()),torch.full((2,2),2.))
    assert len(calls)==1
    for invalid in (torch.full((2,2),7.),captured.t(),captured[:1],source,
                    captured.view(torch.int32)):
        with pytest.raises(RuntimeError,match='borrowed replay input'):
            consumer(invalid)
        torch.testing.assert_close(source,torch.ones_like(source))
        assert len(calls)==1
    with pytest.raises(RuntimeError,match='input count'):
        consumer()
    with pytest.raises(RuntimeError,match='input count'):
        consumer(captured,torch.ones(1))
    assert len(calls)==1


def test_reset_does_not_destroy_resources_needed_by_backward():
    class Resource:pass
    resource=Resource();ref=weakref.ref(resource)
    owner=OwnedReplay(lambda x:x.square(),resources=(resource,))
    cache=ReplayCache();cache.entries['held']=(owner,)
    x=torch.ones(3,requires_grad=True);result=owner(x)
    cache.reset();del owner,resource;gc.collect()
    assert ref() is not None
    result.sum().backward();torch.testing.assert_close(x.grad,torch.full_like(x,2))
    del result;gc.collect();assert ref() is None


def test_parameter_only_grad_query_releases_replay_use():
    x=torch.ones(2,requires_grad=True);w=torch.nn.Parameter(torch.ones(2))
    owner=OwnedReplay(lambda x,w:x*w,(w,))
    y=owner(x)
    torch.autograd.grad(y.sum(),w)
    z=owner(x)  # Completed parameter-only backward must permit reuse.
    torch.autograd.grad(z.sum(),w,retain_graph=True)
    with pytest.raises(RuntimeError,match='unfinished or retained'):owner(x)
    torch.autograd.grad(z.sum(),w);owner(x)


def test_capture_staging_preserves_gapped_masks_and_expanded_values():
    from cuda_runtime.capture import staging_sample
    gapped = torch.arange(3 * 5 * 7).reshape(3, 5, 7)[:, 2]
    sample = staging_sample(gapped)
    assert sample.shape == gapped.shape and sample.stride() == gapped.stride()
    sample.copy_(gapped)
    assert torch.equal(sample, gapped)
    expanded = torch.ones(1, 7).expand(3, 7)
    sample = staging_sample(expanded)
    sample.copy_(expanded)
    assert torch.equal(sample, expanded)


def test_native_hierarchy_is_default_without_calibration(monkeypatch):
    from experiments.tools.config import normalize_config
    from model.runtime.execution import TrainingExecution
    from model.runtime.native_variable import NativeVariableRegions
    from experiments.tools.model_factory import models
    from experiments.tools.config import build_parser
    config=normalize_config(dict(output='unused',layers_per_scale=[[1,1]],width=8,head_dim=4))
    assert config.compile and config.optimize_routes
    def forbidden(*args, **kwargs):
        pytest.fail('native setup launched a subprocess')
    monkeypatch.setattr('subprocess.run',forbidden)
    model=next(iter(models(config, 'cpu').values()))
    execution=TrainingExecution(model,None,config)
    assert isinstance(execution.backbone,NativeVariableRegions)
    assert not hasattr(execution.backbone,'allocation')
    assert not hasattr(execution.backbone,'residency')
    reference=normalize_config(dict(vars(config),optimize_routes=False))
    reference_model=next(iter(models(reference,'cpu').values()))
    assert TrainingExecution(reference_model,None,reference).backbone is None
    assert not build_parser().parse_args(['train','--output','unused','--no-optimize-routes']).optimize_routes


def test_fixed_cache_admission_exact_variants_and_clear():
    cache=ReplayCache(admission_hits=2)
    first=('shape',128,'grad');other=('shape',128,'no-grad')
    assert not cache.observe(first)
    assert cache.observe(first)
    began=cache.captured();cache.entries[first]=object();cache.capture_finished(began)
    cache.accessed(first)
    assert other not in cache.entries
    # Capture cooldown is global to this fixed region, not a resident-entry cap.
    for _ in range(63):
        assert not cache.observe(other)
    assert cache.observe(other)
    began=cache.captured();cache.entries[other]=object();cache.capture_finished(began)
    assert len(cache.entries)==2 and cache.stats()['captures']==2
    assert cache.stats()['hits']==1 and cache.stats()['capture_ms']>=0
    cache.reset();assert not cache.entries


@pytest.mark.parametrize('group', [2,3])
def test_native_variable_bucket_gradients_optimizer_and_rng(group):
    import copy
    from model.architecture.attention_hierarchy import AttentionHierarchy
    from model.runtime.native_variable import NativeVariableRegions
    from experiments.tools.optimizer import make_optimizer
    from tests.attention_reference import cpu_attention
    torch.manual_seed(97)
    native = cpu_attention(AttentionHierarchy((1,1), dim=8, heads=2, window=16,
        post_depth=1, scale_integration='co-modulation', lambda_emit=.1, lambda_gate_confidence=.1, emission_ceiling=.5))
    native.optimize_routes = True
    reference = copy.deepcopy(native)
    runtime = NativeVariableRegions(native)
    optimizers = [make_optimizer(m, 1e-4, weight_decay=.1) for m in (reference,native)]
    tokens = torch.randint(256, (2,384))
    requests = []
    original = native._packed_route_objective
    def packed(*args, **kwargs):
        requests.append((kwargs['slots'],torch.is_grad_enabled(),kwargs['identity_rows']))
        return original(*args, **kwargs)
    native._packed_route_objective = packed
    for count, rejected in ((0,False),(32,False),(129,False),(32,False),(32,True)):
        masks = torch.zeros(2,group,384,dtype=torch.bool)
        for route in range(group):
            masks[:,route] = (torch.arange(384)<count).roll(route*3)
        if rejected:
            masks[1] = True
        for optimizer in optimizers:optimizer.zero_grad(set_to_none=True)
        expected = reference(tokens,group,actions=(masks,))
        actual = native(tokens,group,actions=(masks,),stage_backbone=runtime)
        torch.testing.assert_close(actual['byte_costs'],expected['byte_costs'],atol=2e-6,rtol=2e-5)
        torch.testing.assert_close(actual['loss'],expected['loss'],atol=2e-6,rtol=2e-5)
        for result in (expected,actual):result['loss'].backward()
        for (name,p),q in zip(reference.named_parameters(),native.parameters()):
            assert (p.grad is None)==(q.grad is None),name
            if p.grad is not None:
                torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=3e-4,msg=name)
        if count == 0:
            assert all(p.grad is None for p in native.pooling.parameters())
            assert all(p.grad is None for p in native.stages[1].parameters())
        for optimizer in optimizers:optimizer.step()
        for p,q in zip(reference.parameters(),native.parameters()):
            torch.testing.assert_close(p,q,atol=2e-6,rtol=2e-4)
            for key in ('exp_avg','exp_avg_sq'):
                if key in optimizers[0].state[p]:
                    torch.testing.assert_close(optimizers[0].state[p][key],optimizers[1].state[q][key],atol=2e-6,rtol=3e-4)
        runtime.step_boundary()
    assert {0,128,256} <= {slots for slots,_,_ in requests}
    assert all(identity for _,grad,identity in requests if grad)
    assert all(identity == (group == 2) for _,grad,identity in requests if not grad)
    # Native policy/layout must consume precisely the same sampling RNG.
    state = torch.get_rng_state()
    actual = native(tokens,group,stage_backbone=runtime)
    after = torch.get_rng_state()
    torch.set_rng_state(state)
    expected = reference(tokens,group)
    assert torch.equal(actual['actions'][0],expected['actions'][0])
    assert torch.equal(after,torch.get_rng_state())
    runtime.clear()


def test_runtime_imports_and_dependency_boundary():
    import ast
    import importlib
    from pathlib import Path
    import pkgutil
    import cuda_runtime
    import model.runtime
    for package in (cuda_runtime, model.runtime):
        for entry in pkgutil.iter_modules(package.__path__):
            importlib.import_module(package.__name__ + '.' + entry.name)
    for path in Path(cuda_runtime.__file__).parent.glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('model')
            if isinstance(node, ast.Import):
                assert not any(alias.name.startswith('model') for alias in node.names)


def test_cpp_cache_paths_are_quoted_without_changing_flags(monkeypatch):
    import shlex
    from torch._inductor.cpp_builder import CppBuilder,BuildOptionsBase
    from cuda_runtime.compile import _guard_cpp_paths
    # Restore native class methods after this isolated command-building check.
    monkeypatch.setattr(CppBuilder,'get_command_line',CppBuilder.get_command_line)
    monkeypatch.setattr(CppBuilder,'__init__',CppBuilder.__init__)
    _guard_cpp_paths();installed=CppBuilder.get_command_line;_guard_cpp_paths()
    assert CppBuilder.get_command_line is installed
    source='/cache with spaces/generated.cpp'
    builder=CppBuilder('generated',[source],BuildOptionsBase(compiler='g++',cflags=['O3','shared']),output_dir='/cache with spaces')
    command=shlex.split(builder.get_command_line())
    assert command[0]=='g++' and source in command
    assert command[command.index('-o')+1]=='/cache with spaces/generated.so'
    assert '-O3' in command and '-shared' in command
    assert builder._quoted_source_paths==(source,)
    from cuda_runtime.compile import _quote_command_paths
    header='/cache with spaces/generated.h';pch=header+'.gch'
    command=f'g++ -x c++-header {header} -o {pch}'
    expected=['g++','-x','c++-header',header,'-o',pch]
    fixed=_quote_command_paths(command,[header,pch])
    assert shlex.split(fixed)==expected
    assert _quote_command_paths(fixed,[header,pch])==fixed


def test_three_scale_adapter_preserves_gradients_and_compiler_dispatch(monkeypatch):
    import copy
    from types import SimpleNamespace
    from experiments.tools.config import normalize_config
    from experiments.tools.model_factory import models
    from model.runtime.native_variable import ThreeScaleVariableRegions
    from tests.attention_reference import cpu_attention
    config=normalize_config(dict(output='unused',layers_per_scale=[[1,1,1]],
        width=8,head_dim=4,length=16,batch_size=2,group_size=2,
        scale_mixers=['swa','global-rope','global-rope'],decoder_depths=[1,1],
        emission_ceilings=[.5,.8],lambda_emit_levels=[.1,.2],
        lambda_gate_softplus_levels=[.05,.005],gate_softplus_power=2.,
        latent_ntp='low_rank',latent_ntp_weights=[0.,1.]))
    fast=cpu_attention(next(iter(models(config,'cpu').values())))
    reference=copy.deepcopy(fast)
    runtime=ThreeScaleVariableRegions(fast)
    tokens=torch.randint(256,(2,16))
    for empty in (False,True):
        lower=torch.zeros(2,2,16,dtype=torch.bool)
        if not empty:
            lower[0,0,::4]=True
            lower[0,1,::3]=True
        upper=torch.ones_like(lower)
        for model in (fast,reference):model.zero_grad(set_to_none=True)
        rng=torch.get_rng_state()
        got=fast(tokens,2,actions=(lower,upper),stage_backbone=runtime)
        expected=reference(tokens,2,actions=(lower,upper))
        assert torch.equal(rng,torch.get_rng_state())
        for key in ('loss','byte_costs','latent_ntp_loss'):
            torch.testing.assert_close(got[key],expected[key])
        got['loss'].backward();expected['loss'].backward()
        for p,q in zip(fast.parameters(),reference.parameters()):
            assert (p.grad is None)==(q.grad is None)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad)
        runtime.step_boundary()
    runtime.clear()
    # Exercise CUDA dispatch contracts without another GPU compilation campaign.
    calls=[]
    def compiler(model,*args):
        calls.append(model)
        return 'compiled'
    for name in ('middle_compiler','downstream_compiler','upper_compiler'):
        monkeypatch.setattr(runtime,name,compiler)
    monkeypatch.setattr('model.runtime.native_variable.attention_resources',lambda *args:None)
    fine=SimpleNamespace(is_cuda=True,device=torch.device('cpu'))
    middle=torch.empty(2,1,2,8);capacity=torch.empty(2)
    assert runtime.middle(fine,None,lower,None,capacity)=='compiled'
    assert runtime.upper_loss(fine,())=='compiled'
    assert runtime.downstream('selected',tokens,fine,None,lower,middle,None,
        upper,None,capacity,False,None,True,False,False)=='compiled'
    assert calls==[fast,fast,fast]
