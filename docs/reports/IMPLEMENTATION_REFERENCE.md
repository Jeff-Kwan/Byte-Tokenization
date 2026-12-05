# Implementation and workflow reference

Current model, training and execution contracts. Directory READMEs contain only
navigation and usage. Reports about variable-shape replay allocation, shared
providers and cost calibration describe historical implementations; they are not
current setup instructions.

## Environment and training protocol

### Environment and commands

Run from the repository root with `.venv/bin/python`. The current runtime is
PyTorch 2.15.0+cu132. Keep `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero; enabling
the legacy stream cache restores unsafe workspace behavior.

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/example
```

Use saved configs for exact model/training settings. Current hierarchy training
uses one byte-NTP gradient route and sampled no-grad reward routes. Every
sampled route executes independently, including identical masks. The selected NTP route runs first, followed by packed no-grad reward routes.
Variable pooling/coarse/fusion/decoder work uses compiled native execution.
Fixed encoder/gate, pooling preparation, policy/layout and joint loss retain replay. Model, objective and execution code share one
mathematical implementation. Validation uses deterministic p>=0.5 emissions by
default, fixed B/T with masked right padding, and real-byte-weighted NLL.

Normal training is asynchronous, with logs every 200 steps plus first/final and
rolling checkpoints every 1,000. Profiling and load diagnostics run only when
called directly. Use focused correctness checks before performance comparisons;
large compiler/stress checks are not routine training requirements.

### Compute ceiling and data filtering

Current PG19 hierarchy presets use a 50% sampled emission ceiling. Choose
`--emission-ceiling-mode skip|truncate` (default `skip`, including old configs).
The ceiling is training-only in both modes; validation/inference score every
window using uncapped boundaries.

- **skip:** if any route exceeds `floor(X * eligible_positions)`, only that
  window's trajectory group skips downstream prediction and REINFORCE; its
  emission-suppression penalties remain. Selected and reward work preserve batch
  size using zero-emission dummy rows and masked losses. Entirely rejected batches
  skip prediction. Other windows continue.
- **truncate:** independently retain each trajectory's first K sampled emissions,
  where `K = floor(X * eligible_positions)`. No window is rejected. Removing the
  rightmost boundaries requires one cumulative count and boolean mask, not a
  recursive merge loop. K counts emitted coarse tokens, excluding the unfinished
  suffix; there is no forced final emission. K=0 still trains byte NTP using no
  coarse tokens.

Both modes preserve original sampled actions and full B/G/T RNG consumption.
In truncation mode, pooling, coarse/fusion work, selected NTP, no-grad reward
routes and optional latent targets use executed capped boundaries. Detached
per-byte costs and advantages come from those executions. REINFORCE scores the
original eligible action log-probabilities, including actions removed by the cap;
regularizers likewise keep their original eligibility. The merging mask has no
policy gradient. No deduplication, early stopping of sampling or budget sharing
between routes is introduced.

This is a practical compute failsafe. Adjust `--emission-ceiling`, or set it to
`none` to disable either mode. The normal recommendation is a ceiling above the
compression operating point. Skipping removes prediction exposure; truncation
can leave a long suffix conditioned on the last retained coarse token. Neither
mode guarantees that an arbitrary batch/model fits in memory. Positive executed
coarse lengths still round up to the existing native 128-token alignment.

Within-book training filters entirely NUL windows; mixed corruption remains.
Filtering records exclusions without changing corpus bytes or validation.
Use training data for fitting and held-out validation for model selection. Keep
all datasets and generated results out of Git.

### Truncation verification

Focused CPU verification passed 64 unique controls across budget transforms,
reference/native losses and gradients, raw-action policy scoring, detached
returns, regularizers, latent targets, telemetry and config compatibility. A tiny
exact enumeration confirms the expected REINFORCE gradient equals the expected
capped-execution cost gradient. An initial test-oracle-only `.prod` API typo was
corrected; its focused rerun passed. CPU check invocations totalled 23.48 seconds.

The existing single-model GPU workflow passed all nine reporting angles across
17 cases in 204.66 seconds including compilation (192.86 seconds inside pytest).
It covers original-action preservation, capped positive and zero capacities,
full-window NTP/rewards, BF16 gradient and optimizer participation, latent masks,
fixed replay, checkpoint and inference behavior. BF16 checks use the existing
per-parameter norm criterion `delta <= 1e-4 + 0.08 * reference_norm`, with exact
grad=None participation. The raw report's `worst_relative_by_module` is the
largest individual parameter ratio, not an aggregate module norm: pooling records
5937 for a near-zero reference gradient while passing the absolute tolerance.
That ill-conditioned ratio is not a 5937-fold error in total pooling gradients;
no bitwise BF16 optimizer-equivalence claim is made. The new policy/layout transform
was actually captured and replayed; a completed-boundary test-only cache clear
avoids running 64 extra model steps solely to expire admission cooldown. No
production replay cooldown was changed.

GPU verification began only after the existing training queue and validation
finished. No new training, benchmark sweep or full-capacity stress run was
launched. This is functional verification, not a memory guarantee for arbitrary
architectures. [Raw CPU/GPU records](../../runs/checks/ceiling-truncate-20261205/)
include per-module gradients and sampled/executed ceiling events.

## CUDA runtime contracts

### Model integration

The model is the single source of mathematical computation. `CompiledMethod`
compiles actual module methods; the CUDA runtime does not reconstruct attention,
pooling, fusion or objectives. The generic runtime must not import model code.
Architecture parameter names and identities are unchanged by execution selection.
Parameter geometry is marked static inside the traced method entrypoint. Warmed
Python dispatch keeps execution/input-context keys but does not walk parameters,
construct parameter metadata signatures or call mark_static. Native Dynamo guards
handle parameter/module mutations and retracing; activation axes remain dynamic.
No model freezing, manual mutation cache or alternate compiler wrapper is used.

Model adapters supply capture callables, input signatures and strong references to
prepared resources. They prepare attention masks and RoPE tables before capture
and retain the exact buffers consumed by the graph. The coarse RoPE horizon is
prepared once at model construction so variable coarse lengths do not repeatedly
replace module-buffer shapes.

### Fixed replay

`ReplayCache` is exact-key bookkeeping only. Upstream and policy/layout regions
require two requests in their last 32 calls; joint-loss regions require four.
Captures retain the existing 64-call cooldown per cache. Requests that are not
eligible or admitted use ordinary native execution. No compatible-capacity search,
cost scoring, eviction, headroom calibration or admission quotas remain.

Keys include device, dtype, shape, stride, gradient participation and applicable
policy/loss semantics. Pooling preparation also includes borrowed producer
identity. This allows required fixed-shape semantic variants without treating
every batch as the same graph. Entries live until explicit runtime close; cache
clear resets demand history but keeps lifetime telemetry counters.

### Lifetimes and memory safety

`OwnedReplay` protects capture output/input buffers from overwrite while backward
is unfinished or retained. The capture helper preserves parameter identities and
unused-parameter participation, private cotangents and isolated returned input
gradients. Borrowed inputs must still match their captured storage/view/gradient
contract; a replay must never copy unrelated inputs into producer-owned storage.
Producer ownership remains attached through the native autograd chain.

Each training capture has its own forward/backward graph pool and stream. Warmup,
capture and replay preserve stream ordering. There are no shared variable-bucket
providers or cross-entry cotangent banks. Attention masks/RoPE resources remain
strongly owned for as long as their graph may need them. Runtime completion
records an event after optimizer consumption before the next producer overwrite;
close synchronizes before releasing graph entries. Scoped diagnostics use native
CUDA graph lifecycle hooks; replay-end is enqueue notification, not completion.

Backend lifetime guards remain: the PyTorch workspace repair does not remove
separate compiled-kernel/benchmark ownership contracts. Keep
`TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero.

Removing variable-graph allocation planning does not guarantee capacity. Fixed
replay pools coexist with native downstream activations/workspace. An actual OOM
propagates; there is no silent smaller batch, context, G or skipped-step recovery.

## Model execution adapters

`model/runtime/baseline.py` contains baseline compilation and complete-step
replay. `fixed_regions.py` contains the separate encoder/gate, pooling preparation,
policy/layout and result graph classes; sharing a file does not fuse these graph
or autograd boundaries. `compilation.py` owns model compilation setup, Flex
Attention dispatch and attention-resource preparation for both adapters. The
common facade, native variable predictor, routed execution and route arithmetic
remain separate modules.

Generic captured-entry records live beside capture helpers in
`cuda_runtime/capture.py`; allocator/private-pool counters live in
`memory_metrics.py`. Staging and lifetime protection remain separate contracts,
and generic runtime modules do not import model code.

`TrainingExecution(model, optimizer, config)` is the shared training/diagnostic
entrypoint. For a compiled optimized hierarchy, it constructs
`NativeVariableRegions` directly. `finish_step()` follows each optimizer update;
`close()` safely releases retained state. Native optimized execution is the hierarchy default. `--no-optimize-routes`
selects the explicit reference route, and existing compilation controls remain
available.

The native adapter retains four fixed replay boundaries: encoder/gate, separate
shared byte K/V-prefix preparation, policy/layout, and joint loss. Preparation
stays separate so all-off routes do not change unused pooling gradients from
None into zero. Sampling remains outside replay and consumes the original full
random tensor once per real forward. Fixed capture warmup does not sample.

The selected byte-NTP route runs before the packed no-grad rewards. Variable
pooling, coarse layers, fusion, byte decoder and logits/CE invoke the actual
model methods inside one combined downstream compilation region. The existing host metadata read provides emission counts and
ceiling decisions. Native calls round positive coarse demand upward to the
128-token grid before pooling and interval construction, bounded by the byte
horizon. Zero stays zero, keeping unused pooling/coarse gradients None. Group
size remains configurable (default G2); masks are never deduplicated.

Ceiling-rejected rows remain padded in selected and reward work, with prediction
losses and policy credit masked as before. Entirely rejected groups skip prediction
and retain the existing emission-penalty behavior in skip mode. Truncate mode
executes every window with capped boundaries instead. Byte costs remain
separate from optional latent-loss statistics and diagnostic logits.

Baselines retain actual-method compilation and eligible fixed-shape complete-step
forward/backward/AdamW replay. Their full-step invocation already includes backward
and optimizer; callers must not repeat either operation. Ordinary validation uses
deterministic emission threshold 0.5 and does not create a training adapter.

### Saved configuration migration

Hierarchy replay flags, native-mode toggle, coarse scheduling bucket, cost paths,
horizons and economic diagnostic fields are retired. One explicit ignored-field
list at configuration normalization loads historical saved configs without
restoring those implementations. Unknown unrelated fields remain errors. New
configs serialize only supported options. Resuming an old checkpoint uses the
current runtime; saved old sources/results remain untouched and document their
historical execution mode.

## Architecture interfaces

Training objectives belong in `../objective/`; execution adapters and compilation
helpers in `../runtime/`. Changing an activation or projection should change its
actual model method, not introduce another optimized formula.

Local and global attention implement `prepare(length, device)` and
`prepared_resources()`. Replay retains these resources through that interface;
attention types do not inherit from one another for discovery. Pool preparation
returns a tuple in every implementation. Mixers are constructed directly while
preserving projection names and seeded initialization order.

Training route planning, host metadata transfer and selected/reward execution
live in `../runtime/routed_execution.py`; this directory defines the predictor
computations used by compiled native and eager execution.

Temporary mathematical checks and prototypes belong in [`tmp/`](../../tmp/README.md), not beside maintained architecture modules.

## Objective semantics

The base computes byte losses and `_loss_terms`, then assembles diagnostic
results separately. It also pools completed byte intervals for architecture classes. All-route layout and reward-cost assembly live in `../runtime/`;
they preserve the intended objective without deduplicating repeated sampled routes.

Objectives consume a feature tensor directly. Training uses the selected route's
NTP loss while reporting full-group byte NLL; emission penalties retain the
original window denominator. Route scheduling, metadata transfer and ceiling
execution filtering belong in `../runtime/routed_execution.py`.

Use [`tmp/`](../../tmp/README.md) for one-off objective checks; keep reusable formulas here and persistent correctness controls in `tests/`.

## Model responsibilities

Architecture and objective methods own mathematics; model runtime owns routing
execution and compilation/replay boundaries; `cuda_runtime` owns generic compile,
capture, staging and lifetime protection. Training callers own optimizer/step
lifecycle. Changing an activation or projection edits its actual module, not a
parallel optimized formula. Methodology and layer/fusion choices do not require a
new execution framework. Temporary prototypes and development controls belong in
`tmp/`; maintained code does not import it.

## Diagnostic execution and metric scopes

### Unified training measurement

```bash
.venv/bin/python -m diagnostics.measure_training \
  --config CONFIG.json --checkpoint WEIGHTS.pt --output runs/training-profile \
  --warmup 200 --steps 800 --final-steps 200
```

This directly invoked command uses exactly one configured model and production
`TrainingExecution`; saved B/T/G, architecture, ceiling and filtering are retained.
It performs full forward/backward/AdamW at LR0. No calibration artifacts or
scheduler horizon are needed. Warmup ends after the requested number of steps,
not cache convergence. The default asynchronous timing and final window reuse the
same model, optimizer and compiled state. Timing streams can restore the same
initial RNG/data sequence while existing runtime/moments continue; this is not a
cache-reset randomized A/B experiment.

Optional synchronized timing, phase fences, profiler traces and setup memory
snapshots are intrusive diagnostics separated from clean timing. Normal training
never enables them automatically. Reports include wall/stream timing distributions,
utilization, memory, setup/compiler/capture costs, fixed-region replay counts,
native selected/reward calls/capacities and actual versus padded coarse volumes.
Configured smaller microbatch substitutions are not made by this driver.

The reusable `diagnostics.training.TrainingProfiler` accepts prepared callables
for measurement and tracing, without reconstructing the model. Component ranges
can overlap; stream durations are not necessarily exclusive work and allocator
peaks are device-wide, not exclusive ownership. A complete-step baseline graph
can remain opaque. Missing NVML coverage is reported explicitly.

### Training load stress

`diagnostics.stress_training` is the single directly invoked load diagnostic,
not a preflight or training hook. It preserves configured batch/context/G and
forces a dense/sparse/dense/empty schedule on real filtered training windows.
The configured ceiling bounds stress masks unless explicitly disabled. It updates
a fresh model and records phase timing/memory; these forced-mask NLLs are not
quality measurements. Failures exit nonzero without reducing the workload.

`diagnostics.capture_journal.capture_lifetime_journal(path)` installs removable
native lifecycle hooks only in its scope. It does not patch CUDA graph methods
or authorize retirement from enqueue notifications.

## Training telemetry

Normal asynchronous training logs every 200 steps plus first/final, and overwrites
the rolling checkpoint every 1,000 steps unless explicitly configured otherwise.
Metrics retain byte NLL, emission frequency/mean p, latent loss/pair count, step
wall time, NVML utilization, allocator VRAM, fixed-region captures/hits/time,
native call counts, actual/padded token volume and cumulative ceiling skips.
Sparse ceiling events preserve recoverable source-window identities, action
(`skip` or `truncate`), sampled and executed route counts; they are buffered, not
flushed each step. `windows_skipped` counts only actual skips; truncation reports
`windows_capped`, `capped_percent` and `emissions_removed` separately. Sampled
emission statistics remain raw policy statistics. Actual coarse-token volumes use
executed counts. The existing metadata payload replaces its unused representative
IDs with executed counts, retaining one host transfer without a new fence.

VRAM readings use host allocator counters at existing log boundaries. No new GPU
synchronization, snapshots or probability-array transfers are introduced. Current
and cumulative peak allocated/reserved bytes cover this process's PyTorch
allocator, including fixed graph pools, not total device usage or other processes.
Explicit diagnostic peak resets preserve prior reporting peaks. Peaks can include
setup. CPU runs record null VRAM.

Route deduplication is removed. Repeated masks execute independently and telemetry
reports executed routes. Old dedup-on evidence describes a historical algorithm.
There are no variable capture/eviction/refusal/native-bypass reason tables in new
training logs. A small native-capacity inventory describes actual executed shapes.

## Analysis definitions and generation

### Outputs and interpretation

Patch-age analysis writes `REPORT.md`, plots and tabular/JSON results. Emission
analysis writes `BOUNDARIES.md`, statistics, plots and boundary examples. Collection
also saves the shared arrays and `probe-manifest.json` under `cache/`. Keep these
artifacts in ignored `runs/`, outside Git.

Patch age is relative to emission boundaries, not absolute window position. Byte
NLL at position j predicts that byte from j−1; emission at j first affects the
prediction at j+1. Edge/censored patches and bin definitions are documented in the
generated report. Different models choose different patches, so age-conditioned
NLL comparisons alone do not establish a causal fusion effect. Boundary placement describes thresholded decisions; word categories are ASCII
based. Gate confidence is reported separately for all, emitted and skipped
positions, excluding the final window byte just as placement does. Statistics
include mean p, mean/median max(p,1-p), Bernoulli entropy in bits, and fractions
with confidence >=90%, >=99% and >=99.9%. These are probability statistics;
saturated sigmoid outputs do not recover logit magnitude. JSON and Markdown
include confidence summaries; `gate-confidence.csv` provides tabular groups.
New shared caches store probabilities from the same inference pass. Older caches
remain readable and explicitly report unavailable confidence; recollect to obtain
it. Empty groups have zero count and null statistics.

### Generation

```bash
.venv/bin/python -m analysis.generate --run runs/my-model --output runs/my-generation --new-bytes 256 --prompt-bytes 512 --seed 1234
```

This produces a continuation of a seeded random validation passage. The passage
stays within a book when the saved run uses book
boundaries. `--checkpoint` selects a diagnostic checkpoint; `--model-key` selects
a model in a multi-model checkpoint. Layer counts, widths, pooling and fusion come
from the saved config. CUDA is the default; `--device cpu` is available only when
the configured attention backend supports CPU execution.

Each step samples among the four highest next-byte logits, with softmax weights
at temperature 1. `--top-k` changes this count (`1` gives greedy decoding).
The seed controls both passage selection and a local generation RNG. Hierarchy
emissions use the usual p>=0.5 threshold. A nonempty prompt is required.

Generation recomputes context, using a fixed padded buffer to avoid changing the
fine sequence shape each step. After reaching the saved context limit, it slides
the window and recomputes routing and positions; there is no incremental KV cache.
Raw prompt/continuation `.bin` files preserve exact bytes, `.txt` files provide
UTF-8 previews with invalid sequences replaced, and `generation.json` records
checkpoint, context, seed and validation source offset. Outputs belong in ignored
`runs/`. The command does not train or modify checkpoint files.

Use [`tmp/`](../../tmp/README.md) for one-off exploratory scripts. Keep reusable probes here and generated analysis artifacts in `runs/`.

## Correctness workflow and limits

The CPU subset must complete in under one minute and exercises independent model
formulas, objectives, config migration, exact-key admission, masking, borrowing,
overwrite/retained-backward protections and entrypoint wiring. One GPU workflow
reuses one compiled G2 hierarchy to cover output/loss and broad per-module/input
gradient agreement, optimizer participation, fixed replay, variable 128-token
capacities, zero/one-patch/ceiling/latent cases, checkpoint loading and inference.
Its deadline is ten minutes including compilation. No fusion or shape matrix is
required for routine checks. BF16 finite losses and broadly matching gradients
are sufficient; near-zero-gradient AdamW sensitivity is not a bitwise gate.

These are focused integration checks, not full-capacity OOM guarantees or a long
training reproduction. Standalone stress/profiler commands run only when directly
requested. Verification results and untested scope are recorded in the cleanup
report; documentation edits alone do not trigger repeat tests.

## Optional coarse Latent NTP

`--latent-ntp dense|low_rank` enables an independent selected-route auxiliary
objective; `none` is the default and creates no predictor parameters. The weight
`--lambda-latent-ntp` defaults to 0.1. Low rank requires an even coarse width.
The target selector `--latent-ntp-target next|residual` defaults to `next`,
including when loading older saved configs. For normalized pooling outputs z
and final coarse states c, the predictor reads c[j]. `next` regresses z[j+1];
`residual` regresses z[j+1] - z[j]. Both z terms detach after the existing pooling
RMSNorm, and residual subtraction runs in FP32. These are coarse-input states
from pooling, not the final coarse-backbone output. The coarse-input/predictor
branch remains differentiable. Target selection adds no parameters or checkpoint
keys and works with either predictor type. The dense predictor is RMSNorm(D) → bias-free Linear(D,D).
The low-rank predictor is RMSNorm(D) → bias-free Linear(D,D/2) → Linear(D/2,D),
without an intermediate activation. Predictor RMSNorm uses eps=1e-5 and affine
weights, as elsewhere in the model.

SmoothL1 (beta=1) runs in FP32, averaged over channels and real adjacent patch
pairs across accepted windows. Padding, each window's last patch, unfinished byte
suffixes and ceiling-rejected windows contribute nothing. No valid pairs gives
zero. Zero/one actual patch keeps predictor gradients None, even in a larger
padded native bucket: the adapter uses the existing host emission count to
skip the unused predictor, preserving its optimizer-participation contract.

Per-window loss sums/counts travel as an optional third selected-predictor
output. They are masked by the ceiling before reduction. The weighted scalar is
added outside the parameter-free result replay region, keeping byte costs and RL
returns unchanged. Only the selected gradient route computes the auxiliary loss;
no-grad rewards and validation omit it. The actual predictor method is compiled
when model compilation is enabled. Its parameters use the ordinary backbone LR
and existing weight-decay rules.

Training logs include unweighted `latent_ntp_loss` and `latent_ntp_pairs` through
the existing packed metrics transfer. Across logged microbatches the latent loss
is pair-weighted. Validation, byte NLL/PPL, sampled actions, REINFORCE rewards,
emission penalties and confidence penalties keep their existing definitions.
Enabled checkpoints require their saved predictor configuration; disabled models
retain their prior parameter keys and initialization RNG consumption.

## Softplus gate penalty

An independent optional emission penalty is available with
`--lambda-gate-softplus WEIGHT` (default 0, disabled) and
`--gate-softplus-power K` (default 1; finite K >= 1). Its unweighted value is
`mean_batch(mean_eligible(softplus(z)) ** K)`, using raw emission logits z.
Sequence/group eligible entries are averaged within each window before raising
to K; windows have equal weight. Shared logits repeated over G do not change the
penalty. Empty eligible windows contribute connected zero, including gradients.
Softplus uses PyTorch's numerically stable implementation.

For K=1, the per-logit derivative is sigmoid(z) times the window normalization
and penalty weight. Unlike a sigmoid-probability penalty, it retains positive
suppression pressure on very large positive logits. This is a differentiable
regularizer; REINFORCE rewards and sampling are unchanged.

Set `lambda_emit=0` to replace the existing probability-squared penalty, or keep
it nonzero to combine them. `lambda_gate_confidence` independently enables the
existing confidence penalty. The softplus penalty shares the probability
penalty's eligibility/ceiling semantics: it remains active on ceiling-rejected
windows; confidence remains masked there. The existing G1 evaluation behavior is
unchanged. No parameters or checkpoint keys are added; old configurations default
to a zero softplus weight. Configure penalties before constructing execution.

Focused verification: 19 CPU objective/config/ceiling controls passed in 5.64 s.
A six-call CUDA ResultGraphs check passed loss and logit/selected-cost gradients
under BF16 autocast, including one capture and three replays (4.80 s). No full
hierarchy compile or training run was launched. [Raw check record](../../runs/checks/softplus-gate-20261205/report.json).

## Combined native downstream compilation

The native adapter compiles one downstream region that calls the model's actual
packed-route objective: pooling, coarse backbone, fusion, post-decoder and byte
head/CE. It does not duplicate their equations. Masks/RoPE resources are prepared
outside compilation. A cached empty capacity tensor supplies the aligned symbolic
coarse length; its values are never read. Already aligned pooled sequences avoid
an unnecessary zero-padding copy. Zero capacity still skips pooling/coarse work;
zero/one actual patch keeps the latent predictor unused.

FiLM and co-modulation expose their own prepare_fine/forward_prepared methods.
Fine normalization/projection is shared once across selected and detached reward
routes, and cleared at the existing step boundary. Other fusion modules keep
their ordinary model methods inside the combined region. The caller explicitly
identifies G2's padded identity reward rows; G>2 retains window-major gathers.
No row-value GPU read, sampling change, objective correction or new synchronization
is added. Existing fixed-region ownership and completion events are unchanged.

Flex pooling materializes only small sparse integer metadata across attention
heads (at least two), preserving a nonzero head stride under Inductor. The
PyTorch 2.15 sparse template's batch/head addressing can otherwise make windows
read window zero's block list when a generated singleton-head axis has zero
stride. Q/K/V retain their actual heads and views. Flex fusion uses the same
physical metadata layout rule when compiled with the downstream region.

This layout issue was confined to the temporary combined-compilation experiment;
no previously completed production learned results were implicated. The fixed
candidate passed trained-checkpoint verification before production integration.
