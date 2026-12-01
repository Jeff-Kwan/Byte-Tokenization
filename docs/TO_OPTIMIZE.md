# Optimizations to revisit

- **Multiscale training step:** profile the current `[1,1,2]+[1,1]` implementation before another full run. The earlier32k/G5 prototype was stopped for poor throughput; its timings and replay gaps do not describe the current nested replay adapters.
- Measure CPU dispatch, synchronization, pooling, nested decoding, actual replay coverage and prefix deduplication. Preserve gradients through the first pooling and middle encoder for the second gate RL objective; reward-only computation after the final gate can run without gradients.
- Preserve the explicitly requested B/context/G. Verify gradient and optimizer behavior and report reward-rounding effects separately. Default warmed emission stress is about60%, advisory; extreme density is optional. Do not resume training automatically.

Historical run artifacts: `runs/pg19-t8/hier-1-1-2-post1-1-g5-t4-2epoch/`. Inspect checkpoints before any explicitly requested resume.

## Current three-scale preparation

`docs/MULTISCALE.md` describes the prepared widths32/64/128 architecture, two
conditional gates, independent SWA/global-Flash-RoPE choices, exact prefix/joint
route dedup and nested decoder replay. First pooling and middle encoding remain
differentiable for all policy samples; restored duplicate prefixes accumulate
original multiplicities. Replay residency is bounded and adaptive, with
ownership-aware retirement at completed-step boundaries.

The protected two-scale NTP run completed training and validation successfully.
The diagnostic-only queue (`experiments/check-pg19-multiscale.sh`) supplies tests,
advisory60%-emission optimizer checks and500-step real profiles for all four
mixer combinations; inspect artifacts for its status. No full multiscale
training is authorized/launched.
Results belong under `runs/multiscale-preparation/`; inspect failures and measured
tradeoffs before calling an architecture ready. The historical32k run above is
only provenance, not the current16k protocol or a future resume instruction.

## Remaining execution work

- The stage-only backend is retired. Three-scale policy levels now reuse the
  two-scale encoder/gate region infrastructure, including incoming pooling and
  borrowed producer buffers. Repeated smaller-capacity demand can admit a closer
  fit even while a larger graph serves it. Gradient/optimizer and variable-shape
  replay checks passed; new full-size throughput and memory profiles are pending.

- Local native RMSNorm/MLP compilation is integrated and enabled by default.
  Bucket-demand reward replay is the current default; selected training graphs
  use bounded adaptive caches with safe retirement. Current measurements,
  numerical controls and the reference switches are in OPTIMIZATIONS.md.
- Investigate additional residual/activation/copy fusion and packing efficiency.
  The random-init2000-step profiles were predominantly GPU work; CPU event waits
  include queued GPU execution and are not independent removable overhead.
- Coverage scoring and historical scheduling controls are archived. The active
  runtime has one bucket policy. Any future scoring experiment should live
  outside the trainer until supported by measurements. Do not reintroduce
  lifetime capture caps.
- Whole-byte-block and mean-query preparation compilation, plus producer-owned
  borrowed replay inputs, are now implemented. Width256 steps improved106.57→
  92.52ms; reserved memory18.54→16.12GiB. See OPTIMIZATIONS.md for controls.
- **Aggregate cache/capture memory under regime changes:** width256 B16×16k/G3
  passed80 warmed60%-emission steps (30.48GiB reserved), then OOMed admitting
  the sparse10% regime while earlier pools remained resident (24.24GiB private
  pools). Investigate cache-owned residency and transient capture workspace
  across selected/reward/upstream adapters. Preserve safe adaptive scheduling;
  do not disable eviction/admission, add lifetime caps or change batch/G. This
  is an advisory memory-headroom warning, not a launch guard.

## Optional follow-on modularization

Replay ownership, staging, common cache orchestration and storage accounting now
live in `execution/`. Keep further extractions separate from algorithm changes:

- Pinned metadata transfer could expose generic enqueue/read ownership while
  preserving overlap with pool preparation and the existing read boundary.
- Route-layout primitives could share representatives, capacities and restoration
  helpers. Equivalence keys and differentiable versus detached restoration remain
  architecture/objective decisions; do not move sampling or credit assignment
  into a universal executor.
- Additional telemetry should reuse existing counters without hot-path device
  synchronization or more frequent logging.
