# Byte Tokenization

Research on learned byte compression for hierarchical language models. A fine
encoder reads bytes, learned gates close patches, pooling creates coarser tokens,
and fusion conditions byte prediction on completed coarse states. One-, two- and
three-scale models support sliding-window attention and coarse global Flash
attention with index RoPE.

## Start here

- [METHOD.md](docs/METHOD.md): architectures, pooling/fusion and routing objectives.
- [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md): current execution, numerical controls,
  measured speed/memory and limitations.
- [REPLAY_POLICY.md](docs/REPLAY_POLICY.md): reusable bucket admission, safe graph
  retirement and buffer ownership.
- [PG19_PROTOCOL.md](docs/PG19_PROTOCOL.md): training/data protocol and historical
  reproduction presets. Exact run settings belong in saved configs.
- [TO_OPTIMIZE.md](docs/TO_OPTIMIZE.md): outstanding work, including aggregate
  replay-cache/capture memory under emission-regime changes.

`model/` holds model code; `execution/` holds shared replay ownership, staging,
cache bookkeeping and scheduling. `experiments/` holds training, profiling and
diagnostic adapters; `tests/` holds current tests. Datasets and run artifacts stay under
ignored `data/` and `runs/`. Retired implementations and historical launchers live
in [archive/](archive/README.md), outside normal imports and test collection.

## Environment and data

Run from the repository root with `.venv/bin/python`. The environment uses the
host CUDA PyTorch build:

```bash
/venv/main/bin/python -m venv --without-pip --system-site-packages .venv
uv pip install --python .venv/bin/python transformers==5.6.2
```

PG19 byte streams and book offsets live in `data/pg19/bytes/`; use training data
for fitting and validation data for model selection. Training windows stay within
books. For hg38 preparation, see [HG38_DATA_PLAN.md](docs/HG38_DATA_PLAN.md).

## Training and evaluation

```bash
.venv/bin/python -m experiments.experiment train --help
.venv/bin/python -m experiments.experiment evaluate --output runs/example
```

Architectures, pooling/fusion choices and RL objectives remain selectable. Fast
hierarchy training uses one byte-NTP gradient route and sampled reward routes,
with exact per-window deduplication. Trajectory counts always match the request.
Current execution enables compiled pooling preparation, whole SWA byte blocks
and producer-owned replay inputs. Sampling/routing remain outside deterministic
captures. Three-scale training reuses a pool/encoder/gate region per policy level;
all intermediate policies retain gradients before the final NTP/reward split.
The sole supported replay scheduler is adaptive `bucket`.

A static baseline uses `--no-cuda-graph-backbone --compile-whole-baseline
--cuda-graph-train-step`.
A fast hierarchy uses `--single-route-ntp --optimize-routes --cuda-graph-backbone
--cuda-graph-selected --cuda-graph-reward --deduplicate-routes`. Use
`--pooling mean-query-flex` for the current Flex pooling implementation.

Logging is normally every200 steps plus first/final; rolling checkpoints every
1,000 steps. Extra diagnostic snapshots are opt-in. Before large hierarchy runs,
check complete optimizer steps at about60% emission with warmed replay buffers.
Capacity failures are advisory warnings, not launch guards; actual training OOMs
remain errors. Preserve the requested batch/context/G when reporting failures.

Existing one-epoch launcher/config presets reproduce their named experiments;
they are not instructions to overwrite newer architecture choices. Historical
WikiText,32k/G8 and older penalty-sweep launchers are archived.
The separate stage-only replay backend and its obsolete tests are archived under
`archive/stage_replay/`; current hierarchy replay requires the fast-route pipeline.

## Current profiling and diagnostics

```bash
# Random-init B16×16k, G3, [1,2]+[1], global middle layers;320 warmup +500 steps.
.venv/bin/python -m experiments.profile_global_middle hierarchy --width 256 --output runs/new-profile
# Use baseline instead of hierarchy for [4]. --stress-after adds advisory stress.
```

- `experiments.profile_pool_training`: G3/G5 channel/Flex matched-route timing.
- `experiments.benchmark_pool_preparation`: isolated preparation compiler control.
- `experiments.benchmark_global_attention`: attention backend/width comparisons.
- `experiments.profile_attention_inference`: prefill/generation profiling.
- `experiments.probe_emission_policy` and `experiments.analyze_emissions`: gate
  confidence, boundary statistics and intervention diagnostics.
- `experiments.profiling`: shared measurement-only timing/NVML helpers.

`--legacy-execution` remains only in the current comparison profiler as a compact
reference control. It does not expose retired runtime scheduling policies.

## Tests

```bash
.venv/bin/python -m pytest
.venv/bin/python -m pytest -m compile
```

Compile-marked tests build CUDA graphs/Flex kernels and are excluded by default.
`pytest.ini` limits collection to `tests/`; archived tests are historical source.
