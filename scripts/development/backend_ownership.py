"""Tiny CUDA regression for benchmark/native module ownership separation."""
from pathlib import Path
import pytest
import torch

pytestmark = [pytest.mark.compile,
              pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA backend ownership')]


def test_benchmark_cleanup_preserves_native_fast_launcher_and_graph():
    from torch._inductor import config
    from torch._inductor.autotune_process import TensorMeta, TritonBenchmarkRequest
    from torch._inductor.codecache import PyCodeCache
    from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    from execution.backend_lifetime import install_backend_lifetime_guards

    install_backend_lifetime_guards()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # A cold FX wrapper ensures this test can identify the tiny add region;
        # no production cache/launcher settings are changed outside this scope.
        with config.patch({'fx_graph_cache': False, 'use_static_triton_launcher': True,
                           'use_fast_triton_launcher': True, 'triton.cudagraphs': False}):
            x = torch.arange(128, device='cuda', dtype=torch.float32)
            compiled = torch.compile(lambda value: value + 1, fullgraph=True, dynamic=False)
            for _ in range(3):compiled(x)
            torch.cuda.synchronize()

            found = None
            modules = list(dict.fromkeys([*PyCodeCache.modules,
                                         *PyCodeCache.modules_no_attr.values()]))
            for module in reversed(modules):
                for name, tuner in vars(module).items():
                    if (name == 'triton_poi_fused_add_0' and isinstance(tuner, CachingAutotuner)
                            and tuner._cached_launcher is not None):
                        found = (module, name, tuner)
                        break
                if found is not None:break
            assert found is not None, 'expected a loaded add kernel in the audited Inductor backend'
            module, name, tuner = found
            fast = tuner._cached_launcher
            owner = fast._static_kernel_owner
            assert tuple(tuner.fn.arg_names[:3]) == ('in_ptr0', 'out_ptr0', 'xnumel')
            before = owner.module, owner.function
            assert all(value is not None for value in before)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                graph_output = compiled(x)
            graph.replay();torch.cuda.synchronize()
            torch.testing.assert_close(graph_output, x + 1)

            path = module.__file__
            # Exercise the attrs={} FX-cache case: native ownership may exist
            # in PyCodeCache.modules without a modules_no_attr index entry.
            prior = PyCodeCache.modules_no_attr.pop(path, None)
            try:
                out = torch.empty_like(x)
                meta = TensorMeta(x.device, x.dtype, tuple(x.shape), tuple(x.stride()), 0)
                chosen = tuner.launchers[0].config
                request = TritonBenchmarkRequest(name, [meta], meta, (x.numel(),), path,
                    Path(path).stem, chosen.num_stages, chosen.num_warps)
                run = request.make_run_fn(x, out=out)
                private = request._benchmark_module
                assert private is not module and getattr(private, name) is not tuner
                run();torch.cuda.synchronize()
                torch.testing.assert_close(out, x + 1)
                request.cleanup_run_fn();request.cleanup_run_fn()
                # Check handles BEFORE any post-cleanup GPU launch. If this
                # regresses, fail safely instead of launching a dangling pointer.
                assert (owner.module, owner.function) == before
                assert tuner._cached_launcher is fast
                assert path not in PyCodeCache.modules_no_attr

                x.add_(2)
                fast(x, out, x.numel(), stream=torch.cuda.current_stream().cuda_stream)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, x + 1)
                graph.replay();torch.cuda.synchronize()
                torch.testing.assert_close(graph_output, x + 1)
            finally:
                if prior is not None:PyCodeCache.modules_no_attr[path] = prior
                torch.cuda.synchronize()
    finally:
        torch.set_num_threads(threads)
