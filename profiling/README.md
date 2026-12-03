# Profiling

Standalone tools for measuring training runtime, GPU utilization and allocator
memory. Run commands from the repository root with the project environment.
Importing these modules runs no GPU work. Training never launches them
automatically; load stress checks live separately in `diagnostics`.

## Index

| Module | Job | Interface |
| --- | --- | --- |
| [profile_global_middle.py](profile_global_middle.py) | Fixed-weight PG19 baseline/hierarchy training-step measurements using the production compiler and replay paths | Direct command |
| [training.py](training.py) | Model-independent measurement of a complete step and named components | `TrainingProfiler` API |
| [metrics.py](metrics.py) | NVML sampling, time-weighted utilization, timing statistics and state-preserving callable wrappers | Shared helpers |

## Run the existing model comparison

Run either command independently; each needs a new output directory:

```bash
.venv/bin/python -m profiling.profile_global_middle baseline --width 128 --steps 500 --trace-steps 10 --output runs/profile-baseline
.venv/bin/python -m profiling.profile_global_middle hierarchy --width 128 --steps 500 --trace-steps 10 --output runs/profile-hierarchy
```

The driver uses the PG19 training corpus, batch 16, context 16,384, four heads,
SWA outer layers and global causal attention with coarse-index RoPE in the middle.
The baseline is `[4]`; the hierarchy is `[1,2]+[1]`, G3, Flex pooling and FiLM fusion.
Width is configurable; `--config` selects a resolved training configuration. The resolved configuration is saved in `report.json`.
Use `--checkpoint RUN/weights.pt` with the matching configuration to measure a
learned routing policy; otherwise initialization is random. The checkpoint uses
the trainer's named-model format. Fresh caches and optimizer state make this a
fixed-weight runtime diagnostic, rather than a continuation of the original run.

There are 320 warmup steps before the measured window. AdamW executes at LR zero
and parameters are checked unchanged. Input loading is included; training logging,
checkpoints and validation are excluded. Results are in `report.json`, with an
optional `trace.json`. Set `--trace-steps 0` for timing without component tracing.
These commands are performance measurements, not training or correctness gates.

## Measure another model without another profiling script

Supply the real complete training callable to the shared API:

```python
from profiling.training import TrainingProfiler

meter = TrainingProfiler('cuda')

def step():
    optimizer.zero_grad(set_to_none=True)
    with meter.region('forward'):
        loss = model(batch)
    with meter.region('backward'):
        loss.backward()
    with meter.region('optimizer'):
        optimizer.step()
    return loss.detach()

report, last = meter.measure(step, warmup=20, steps=100, trace_steps=3,
                             utilization=True)
```

The caller owns data loading, autocast, optimizer settings and execution-runtime
step boundaries. Return detached reporting values. Existing execution callables
can be wrapped with `meter.wrap(callable, 'name')`, which forwards mutable adapter
state. Model equations stay in model code; the profiler introduces no layer hooks.

Clean wall and current-stream timings are measured first. The optional component
trace runs additional real updates, advancing optimizer and RNG state, outside
that timing window. It reports inclusive component timing, allocated/freed bytes,
net allocation and device-wide allocator peaks during range submission. Nested
ranges overlap: neither their times nor memory peaks should be summed. Already
resident graph storage is not allocated again on each replay. A complete-step
CUDA graph is opaque unless it exposes internal annotations.

Overall peak allocated/reserved memory includes the resident working set. Missing
NVML coverage is reported as unavailable, not zero utilization. Detailed tracing
adds overhead; use clean timing for speed comparisons. Artifacts belong under
ignored `runs/`, not in Git.

Model execution is built with the same `TrainingExecution` and configured optimizer
as training. Device counters are converted to reporting scalars only after measurement.

The model driver requires exactly one configured model before construction.
It uses the trainer’s window filtering policy and samples complete eligible
training windows; all-NUL filtering follows the supplied configuration.

One-off profiling drivers and experiments belong in [`tmp/`](../tmp/README.md). Reuse this directory’s shared measurement tools; save generated profiles in `runs/`.
