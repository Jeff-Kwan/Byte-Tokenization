"""Opt-in backend lifetime tracing for isolated CUDA diagnostics, not training.

Records identities/handles only: keeping kernel objects in the trace would hide
the lifetime defect being investigated. This adds no GPU work or synchronization.
"""
from contextlib import contextmanager
import functools
import json
import sys
import time


@contextmanager
def trace_kernel_lifetime(path):
    from torch._inductor.runtime.static_triton_launcher import StaticallyLaunchedTritonKernel
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner

    stream = open(path, 'x', buffering=1)

    def kernel_metadata(kernel):
        return dict(owner_id=id(kernel), name=getattr(kernel, 'name', None),
                    module=getattr(kernel, 'module', None), function=getattr(kernel, 'function', None))

    def record(event, **details):
        # A late __del__ may fire while unwinding a failed process. Diagnostic
        # I/O must not replace the original exception or keep owner references.
        try:
            stream.write(json.dumps(dict(time_ns=time.monotonic_ns(), event=event, **details), default=str)+'\n')
        except (OSError, ValueError):
            pass

    originals = {}
    replacements = {}

    def patch(cls, name, replacement):
        originals[cls, name] = cls.__dict__[name]
        replacements[cls, name] = replacement
        setattr(cls, name, replacement)

    close = StaticallyLaunchedTritonKernel.close
    @functools.wraps(close)
    def traced_close(kernel):
        record('close', caller=sys._getframe(1).f_code.co_name, **kernel_metadata(kernel))
        return close(kernel)

    load = StaticallyLaunchedTritonKernel.load_kernel
    @functools.wraps(load)
    def traced_load(kernel, device):
        result = load(kernel, device)
        record('load', device=device, **kernel_metadata(kernel))
        return result

    build = CachingAutotuner._build_fast_launcher
    @functools.wraps(build)
    def traced_build(tuner, launcher):
        result = build(tuner, launcher)
        if result is not None:
            owner = getattr(result, '_static_kernel_owner', None)
            record('fast_launcher', tuner_id=id(tuner), launcher_id=id(result),
                   retained_owner=owner is not None, **kernel_metadata(owner))
        return result

    release = CachingAutotuner.release_benchmark_artifacts
    @functools.wraps(release)
    def traced_release(tuner):
        record('benchmark_cleanup', tuner_id=id(tuner),
               kernel_name=getattr(getattr(tuner, 'fn', None), '__name__', None),
               compiled=[kernel_metadata(getattr(result, 'kernel', None))
                         for result in tuner.compile_results])
        return release(tuner)

    def launcher_owner(launcher):
        owner = getattr(launcher, '_static_kernel_owner', None)
        if owner is None:
            owner = getattr(getattr(launcher, '__globals__', {}).get('runner'), '__self__', None)
        return owner

    release_except = CachingAutotuner._release_static_launchers_except
    @functools.wraps(release_except)
    def traced_release_except(tuner, winner):
        record('autotune_release_losers', tuner_id=id(tuner),
               winner=kernel_metadata(launcher_owner(winner)),
               candidates=[kernel_metadata(launcher_owner(launcher)) for launcher in tuner.launchers])
        return release_except(tuner, winner)

    patch(StaticallyLaunchedTritonKernel, 'close', traced_close)
    patch(StaticallyLaunchedTritonKernel, 'load_kernel', traced_load)
    patch(CachingAutotuner, '_build_fast_launcher', traced_build)
    patch(CachingAutotuner, 'release_benchmark_artifacts', traced_release)
    patch(CachingAutotuner, '_release_static_launchers_except', traced_release_except)
    try:
        yield
    finally:
        for (cls, name), original in originals.items():
            if cls.__dict__[name] is replacements[cls, name]:
                setattr(cls, name, original)
        stream.close()
