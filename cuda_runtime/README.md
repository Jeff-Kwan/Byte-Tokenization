# CUDA runtime

Model-independent compilation, fixed-shape capture and buffer ownership.
Model adapters live in [model/runtime/](../model/runtime/README.md).

| Module | Responsibility |
| --- | --- |
| `compile.py` | Compile actual methods with context isolation, native mutation guards and generated C++ path quoting |
| `capture.py` | Differentiable/forward-only capture, captured entries and retained resources |
| `lifetime.py` | Backward completion, ownership and overwrite protection |
| `staging.py` | Producer-buffer publication, validated borrowing and binding identity |
| `cache.py` | Exact-signature fixed replay admission and counters |
| `memory_metrics.py` | Allocator usage, peaks and private-pool reservation counters |
| `utilization.py` | Host-only NVML sampling |
| `backend_lifetime.py` | Inductor benchmark/module ownership guards |

Use PyTorch 2.15.0+cu132 with `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero.
Adapters own capture eligibility, exact signatures and safe completion before
clearing. Fixed variants remain owned until explicit clear. Variable hierarchy
regions use compiled native execution.

[Compiler caches](../cache/README.md) ·
[Contracts](../docs/reports/IMPLEMENTATION_REFERENCE.md#cuda-runtime-contracts)
