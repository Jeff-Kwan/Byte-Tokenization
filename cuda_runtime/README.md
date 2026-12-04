# CUDA runtime

Model-independent compilation, graph capture, allocation, ownership and memory
residency. Model adapters live in [model/runtime/](../model/runtime/README.md).

| Module | Responsibility |
| --- | --- |
| `spec.py` | Allocation and retained-resource contracts |
| `compile.py` | Compile actual module methods with isolated execution contexts |
| `capture.py` | Differentiable and forward-only capture |
| `regions.py` | Training/forward entries and retained tensor inventories |
| `lifetime.py` | Replay ownership, backward completion and overwrite protection |
| `staging.py` | Producer-buffer publication, validated borrowing and binding identity |
| `cache.py` | Requested demand, compatible serving, explicit native/capture decisions and counters |
| `replay_policy.py` | Pure-Python `EconomicPolicy` and fixed-region `Demand` admission/LRU |
| `allocation.py` | Coordinate registered economic regions, bounded reviews and native-choice telemetry |
| `residency.py` | Shared physical feasibility, complete-step reservations and safe retirement |
| `estimates.py` | Memory forecasts from contextual observations and allocation features |
| `accounting.py` | Deduplicate retained storage and private-pool footprints |
| `memory_metrics.py` | Preserve reporting peaks across measurement resets |
| `utilization.py` | Host-only NVML sampling for training and diagnostics |
| `backend_lifetime.py` | Version-checked Inductor benchmark/module ownership guards |

Use PyTorch 2.15.0+cu132 with `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero.
Compiler/backend cache defaults live in [cache/](../cache/README.md).
Adapters provide callables, capacities and resources to `ReplayAllocation` and
`ResidencyManager`; `PoolLease` coordinates shared training providers.

[Integration, scheduling and lifetime contracts](../docs/reports/IMPLEMENTATION_REFERENCE.md#cuda-runtime-contracts) ·
[Cost preparation](../diagnostics/README.md) ·
[Verification and results](../docs/reports/SHARED_DOWNSTREAM_REPLAY.md)
