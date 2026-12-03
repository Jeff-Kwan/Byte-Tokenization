"""Project-local ownership repairs for the supported Inductor backend.

No installed package edits, disabled launchers, or permanent kernel roots. The
guards affect compilation/benchmark cleanup, not warmed kernel dispatch.
"""
from collections import Counter
import functools
import inspect
from pathlib import Path
import threading
import types

_LOCK = threading.Lock()
_BENCHMARK = threading.local()
_VERSION = 1


def _owner(launcher):
    retained = getattr(launcher, '_static_kernel_owner', None)
    return retained if retained is not None else getattr(
        getattr(launcher, '__globals__', {}).get('runner'), '__self__', None)


def _clone_function(function, **globals_override):
    clone = types.FunctionType(function.__code__, {**function.__globals__, **globals_override},
                               function.__name__, function.__defaults__, function.__closure__)
    clone.__kwdefaults__ = function.__kwdefaults__
    return clone


class _RequestCodeCache:
    """Only a benchmark request owns these modules and their cleanup indexes."""
    def __init__(self, request, codecache, tuner_class):
        self.request = request
        self.codecache = codecache
        self.tuner_class = tuner_class
        self.modules_no_attr = {}
        self.modules = []
        self.linemaps = {}

    def load_by_key_path(self, key, path, *, set_sys_modules=False):
        if path in self.modules_no_attr:
            return self.modules_no_attr[path]
        module = self.codecache._reload_python_module(key, path, set_sys_modules=False)
        name = self.request.kernel_name
        kernel = getattr(module, name)
        # A generated wrapper may call async_compile.triton, which itself loads
        # a globally cached JIT-source module. Isolate that inner owner too.
        native_modules = (*self.codecache.PyCodeCache.modules_no_attr.values(),
                          *self.codecache.PyCodeCache.modules)
        native_alias = any(getattr(m, name, None) is kernel for m in native_modules)
        if isinstance(kernel, self.tuner_class):
            function = kernel.fn.fn
            if function is None:
                # Resolve source metadata without assigning into the live tuner.
                reloaded = kernel._reload_kernel()
                function = reloaded.fn.fn
            if function is None:
                raise RuntimeError('Cannot resolve benchmark kernel source without mutating native owner')
            source = function.__code__.co_filename
        else:
            source = path
        if isinstance(kernel, self.tuner_class) and (native_alias or Path(source) != Path(path)):
            if not Path(source).is_file():
                raise RuntimeError(f'Cannot isolate shared benchmark kernel source: {source}')
            inner = self.codecache._reload_python_module(Path(source).stem, source, set_sys_modules=False)
            isolated = getattr(inner, name)
            if isolated is kernel:
                raise RuntimeError('Benchmark source reload retained a native kernel owner')
            setattr(module, name, isolated)
        self.modules_no_attr[path] = module
        self.modules.append(module)
        return module


def install_backend_lifetime_guards():
    """Install idempotently before compilation/capture; fail on unknown APIs.

    Supports the audited PyTorch 2.14 and 2.15 runtimes. A backend upgrade needs
    review, rather than silently replacing unknown private methods.
    """
    import torch
    if torch.__version__.split('+', 1)[0].split('.')[:2] not in (['2', '14'], ['2', '15']):
        raise RuntimeError(f'Backend lifetime guards need review for torch {torch.__version__}')
    from torch._inductor import codecache
    from torch._inductor.autotune_process import TritonBenchmarkRequest
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner, StaticTritonCompileResult, triton_hash_to_path_key

    with _LOCK:
        installed = getattr(CachingAutotuner, '_execution_lifetime_guard_version', None)
        if installed == _VERSION:
            return dict(version=_VERSION, torch=torch.__version__, installed=True)
        if installed is not None:
            raise RuntimeError(f'Conflicting backend lifetime guard version: {installed}')
        contracts = [(TritonBenchmarkRequest, 'make_run_fn', ('self', 'input_tensors', 'out')),
                     (TritonBenchmarkRequest, 'precompile', ('self',)),
                     (TritonBenchmarkRequest, 'cleanup_run_fn', ('self',)),
                     (CachingAutotuner, '_close_static_launcher', ('launcher',)),
                     (CachingAutotuner, '_release_static_launchers_except', ('self', 'keep_launcher')),
                     (CachingAutotuner, 'benchmark_all_configs', ('self', 'args', 'kwargs'))]
        for cls, name, arguments in contracts:
            if tuple(inspect.signature(getattr(cls, name)).parameters) != arguments:
                raise RuntimeError(f'Unsupported Inductor lifetime API: {cls.__name__}.{name}')

        def private_cache(request):
            cache = getattr(request, '_execution_codecache', None)
            if cache is None:
                cache = _RequestCodeCache(request, codecache, CachingAutotuner)
                request._execution_codecache = cache
            return cache

        def request_wrapper(original, *, cleanup=False):
            @functools.wraps(original)
            def wrapped(request, *args, **kwargs):
                cache = private_cache(request)
                function = _clone_function(original, PyCodeCache=cache)
                try:
                    return function(request, *args, **kwargs)
                finally:
                    if cleanup:
                        cache.modules_no_attr.clear()
                        cache.modules.clear()
                        request._execution_codecache = None
            return wrapped

        close_static = CachingAutotuner._close_static_launcher
        @functools.wraps(close_static)
        def guarded_close(launcher):
            owner = _owner(launcher)
            protected = getattr(_BENCHMARK, 'protected', ())
            if owner is not None and id(owner) in protected:
                return
            close_static(launcher)

        benchmark = CachingAutotuner.benchmark_all_configs
        @functools.wraps(benchmark)
        def guarded_benchmark(tuner, *args, **kwargs):
            previous = getattr(_BENCHMARK, 'protected', ())
            counts = Counter(id(owner) for launcher in tuner.launchers
                             if (owner := _owner(launcher)) is not None)
            _BENCHMARK.protected = set(previous) | {owner for owner, count in counts.items() if count > 1}
            try:
                return benchmark(tuner, *args, **kwargs)
            finally:
                _BENCHMARK.protected = previous

        @functools.wraps(CachingAutotuner._release_static_launchers_except)
        def release_except(tuner, keep_launcher):
            keep_hash = getattr(keep_launcher, 'cache_hash', None)
            keep_results = [result for result in tuner.compile_results
                            if isinstance(result, StaticTritonCompileResult)
                            and getattr(keep_launcher, '_is_static', False) and keep_hash is not None
                            and triton_hash_to_path_key(result.kernel.hash) == keep_hash]
            protected = {id(_owner(keep_launcher))}
            if len(keep_results) == 1:
                protected.add(id(keep_results[0].kernel))
            closed = set()
            def release(owner):
                if owner is not None and id(owner) not in protected | closed:
                    owner.close()
                    closed.add(id(owner))
            for launcher in tuner.launchers:
                if getattr(launcher, '_is_static', False):
                    release(_owner(launcher))
            if len(keep_results) == 1:
                for result in tuner.compile_results:
                    if isinstance(result, StaticTritonCompileResult):
                        release(result.kernel)
                tuner.compile_results = keep_results

        for name in ('make_run_fn', 'precompile', 'cleanup_run_fn'):
            setattr(TritonBenchmarkRequest, name, request_wrapper(
                getattr(TritonBenchmarkRequest, name), cleanup=name == 'cleanup_run_fn'))
        CachingAutotuner._close_static_launcher = staticmethod(guarded_close)
        CachingAutotuner.benchmark_all_configs = guarded_benchmark
        CachingAutotuner._release_static_launchers_except = release_except
        CachingAutotuner._execution_lifetime_guard_version = _VERSION
        return dict(version=_VERSION, torch=torch.__version__, installed=True)
