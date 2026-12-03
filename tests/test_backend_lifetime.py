"""CPU reproductions of Inductor module/launcher cleanup aliasing."""
import types
import inspect
import gc
import weakref
import pytest
import torch
from torch._inductor.autotune_process import TensorMeta, TritonBenchmarkRequest
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from cuda_runtime.backend_lifetime import install_backend_lifetime_guards


@pytest.fixture
def backend_scope():
    contracts = [(TritonBenchmarkRequest, name) for name in ('make_run_fn', 'precompile', 'cleanup_run_fn')]
    contracts += [(CachingAutotuner, name) for name in ('_close_static_launcher',
        '_release_static_launchers_except', 'benchmark_all_configs', '_execution_lifetime_guard_version')]
    before = {(cls, name): cls.__dict__.get(name) for cls, name in contracts}
    # Controls remain valid when another CUDA/model test installed the guards
    # earlier in the same pytest process.
    for (cls, name), value in before.items():
        if name == '_execution_lifetime_guard_version':
            if value is not None:delattr(cls, name)
        elif isinstance(value, staticmethod):
            setattr(cls, name, staticmethod(inspect.unwrap(value.__func__)))
        elif value is not None:
            setattr(cls, name, inspect.unwrap(value))
    yield
    for (cls, name), value in before.items():
        if value is None:
            if name in cls.__dict__:delattr(cls, name)
        else:setattr(cls, name, value)


def module_request(tmp_path):
    path = tmp_path / 'benchmark.py'
    path.write_text('''from types import SimpleNamespace
class Kernel:
    def __init__(self):
        self.closed = 0
        self.function = 123
        self.launchers = [SimpleNamespace(n_regs=1, n_spills=0)]
    def precompile(self):pass
    def run(self, x, out, length, *, stream, benchmark_run=False):out.copy_(x+1)
    def release_benchmark_artifacts(self):
        self.closed += 1
        self.function = None
kernel = Kernel()
''')
    key = 'backend_lifetime_cpu'
    native = PyCodeCache.load_by_key_path(key, str(path), set_sys_modules=False)
    meta = TensorMeta(torch.device('cpu'), torch.float32, (2,), (1,), 0)
    request = TritonBenchmarkRequest('kernel', [meta], meta, (2,), str(path), key, 1, 1)
    return str(path), native, request


def test_benchmark_module_is_private_and_cleanup_is_idempotent(tmp_path, backend_scope):
    install_backend_lifetime_guards()
    path, native, request = module_request(tmp_path)
    out = torch.empty(2)
    request.make_run_fn(torch.ones(2), out=out)()
    private = request._benchmark_module
    assert private is not native and private.kernel is not native.kernel
    torch.testing.assert_close(out, torch.full((2,), 2.))
    request.cleanup_run_fn();request.cleanup_run_fn()
    assert private.kernel.closed == 1
    assert native.kernel.closed == 0 and native.kernel.function == 123
    assert PyCodeCache.modules_no_attr[path] is native
    assert request._execution_codecache is None
    ref = weakref.ref(private.kernel)
    del private
    gc.collect()
    assert ref() is None  # The guard adds no permanent benchmark-kernel root.


class Kernel:
    def __init__(self):self.function=123;self.closed=0
    def run(self):return self.function
    def close(self):self.closed+=1;self.function=None


def launcher(kernel):
    def template():return runner()
    result = types.FunctionType(template.__code__, {'runner': kernel.run})
    result._is_static = True
    return result


def test_winner_owner_survives_aliased_loser_and_other_owner_is_freed(backend_scope):
    install_backend_lifetime_guards()
    owner=Kernel();other=Kernel();a=launcher(owner);b=launcher(owner);c=launcher(other)
    tuner=object.__new__(CachingAutotuner);tuner.launchers=[a,b,c];tuner.compile_results=[]
    tuner._release_static_launchers_except(a)
    assert owner.closed==0 and a()==123
    assert other.closed==1


def test_install_is_idempotent_and_unknown_runtime_is_explicit(monkeypatch, backend_scope):
    first=install_backend_lifetime_guards();function=TritonBenchmarkRequest.make_run_fn
    assert install_backend_lifetime_guards()==first
    assert TritonBenchmarkRequest.make_run_fn is function
    monkeypatch.setattr(torch, '__version__', '99.0.0')
    with pytest.raises(RuntimeError, match='need review'):
        install_backend_lifetime_guards()
