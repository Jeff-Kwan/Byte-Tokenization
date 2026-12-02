# Byte Tokenization

Research on learned byte compression for hierarchical language models. A fine
encoder reads bytes, learned gates close patches, pooling creates coarser tokens,
and fusion conditions byte prediction on completed coarse states. One-, two- and
three-scale models support sliding-window attention and coarse global Flash
attention with index RoPE.

## Start here

- [METHOD.md](docs/METHOD.md): architectures, pooling/fusion and routing objectives.
- [Execution README](execution/README.md): reusable replay, ownership, shared
  headroom, script roles, numerical controls and measured limits.
- [PG19_PROTOCOL.md](docs/PG19_PROTOCOL.md): current training/data protocol. Exact run settings
  belong in saved configs.
- [TO_OPTIMIZE.md](docs/TO_OPTIMIZE.md): remaining execution work and validation gaps.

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

- `experiments.profile_pool_training`: historical checkpoint-dependent pooling
  control; deleted run paths must be supplied/replaced before reuse.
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

## Training compute ceiling and basic data filtering

Current PG19 hierarchy presets choose a **50% sampled emission ceiling**
(`--emission-ceiling 0.5`). After sampling, if any trajectory in an input window
exceeds50%, that window's whole trajectory group skips downstream prediction
and REINFORCE; its per-window probability-squared penalty still trains the gate
and encoder. Other windows in the same batch continue normally. The check sits
beside route-layout/deduplication and shares its metadata transfer. At higher
scales, percentages use that gate's eligible positions; rejected windows skip
remaining downstream stages. Already-computed shared encoder/preparation work
can remain. Validation evaluates every window normally.

This is a chosen practical compute failsafe. Set the ceiling **above the model's
compression operating point** so normal training is unaffected. Adjust it as a
hyperparameter, or use `--emission-ceiling none` to remove it, accepting the risk
of spurious dense emissions exhausting VRAM. It bounds accepted unpadded lengths;
bucketing and retained caches still require normal headroom planning. No gradient
clipping, gate-probability clamp or target emission rate is implied.

Within-book tiled training excludes windows consisting entirely of NUL bytes by
default. Mixed NUL/text windows remain. `training_filter.json` records exclusions;
source corpus bytes and validation are preserved. Baseline and hierarchy use the
same filtering. Disable with `--no-filter-all-nul-windows` for historical controls.
Frozen completed runs retain their original selection and methodology.


## Lean training metrics

Normal training stays asynchronous: logs every200 steps plus first/final,
checkpoints every1,000. Logs include NLL/gate summaries, interval wall time,
compact replay counters, actual/padded coarse-token volume and cumulative ceiling
statistics. Buffered `ceiling_events.jsonl` records skipped windows only, with
step/row/source offset/book and triggering counts. Final totals go into
`training-summary.json`. Heavy tracing, full token journals and phase fences
remain opt-in debugging tools; detailed contracts are in the
[execution README](execution/README.md).
