# Implementation and workflow reference

Current model, training and execution contracts. Directory READMEs contain only
navigation and usage.

## Environment and training protocol

### Environment and commands

[Installation, dependency pins and data commands](../../README.md#setup) and the
[reproduction contract](REPRODUCIBILITY.md) describe fresh-machine setup and
portable configurations for the reported studies.

Run from the repository root with `.venv/bin/python`. The current runtime is
PyTorch 2.15.0+cu132. Keep `TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero; enabling
the legacy stream cache restores unsafe workspace behavior.

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/example
```

Use saved configs for exact model/training settings. Current hierarchy training
uses one byte-NTP gradient route and sampled reward routes. In three-scale models,
all middle encoder/upper-policy routes remain differentiable; only work after the
upper gate splits into selected NTP and packed no-grad rewards. Every sampled
route executes independently, including identical masks. The selected NTP route
runs first, followed by packed no-grad reward routes.
Variable pooling/coarse/fusion/decoder work uses compiled native execution.
Fixed encoder/gate, pooling preparation, policy/layout and joint loss retain replay. Model, objective and execution code share one
mathematical implementation. Validation uses deterministic p>=0.5 emissions by
default, fixed B/T with masked right padding, and real-byte-weighted NLL.

AdamW uses one shared learning rate and a single global weight-decay value,
excluding biases and normalization parameters from decay. The gate readout uses
that same decay policy; gate/tokenizer LR multipliers and readout-specific decay
are removed. Saved role-specific optimizer config fields are discarded, so these
fields do not reproduce historical optimizer grouping when training is resumed.

Training clips the global gradient norm to 1.0 before AdamW, including captured
baseline steps. Normal training is asynchronous, with logs every 200 steps plus
first/final and rolling checkpoints every 1,000. Profiling and load diagnostics run only when
called directly. Use focused correctness checks before performance comparisons;
large compiler/stress checks are not routine training requirements.

### Compute ceiling and data filtering

Current PG19 hierarchy presets use a 50% sampled emission ceiling. Truncation
is the only strategy: independently retain each trajectory's first K sampled
emissions, where `K = floor(X * eligible_positions)`. No window is rejected or
removed from prediction training. Removing rightmost boundaries requires one
cumulative count and boolean mask, not a recursive merge loop. K counts emitted
coarse tokens, excluding the unfinished suffix; there is no forced final emission.
K=0 still trains byte NTP using no coarse tokens.

The ceiling is training-only; validation/inference use uncapped boundaries.
Sampling preserves the original full B/G/T RNG draw. Pooling, coarse/fusion work,
selected NTP, no-grad reward routes and optional latent targets use executed capped
boundaries. Detached per-byte costs and advantages come from those executions.
REINFORCE scores the original eligible action log-probabilities, including actions
removed by the cap; regularizers likewise retain original eligibility. The merging
mask has no policy gradient. Routes execute independently without deduplication.

Adjust `--emission-ceiling`, or set it to `none` to disable the cap. A ceiling
above the compression operating point is recommended as a compute failsafe.
Truncation can leave a long suffix conditioned on the last retained coarse token;
it does not guarantee that an arbitrary batch/model fits in memory. Positive
executed lengths still round up to native 128-token alignment.

The former skip strategy and its execution/loss masks are removed. Saved-config
loading discards the retired `emission_ceiling_mode` field, so loading an old
skip config uses current truncation semantics. It is not an exact continuation
of historical skip training. Existing frozen run sources and results are unchanged.

Within-book training filters entirely NUL windows; mixed corruption remains.
Filtering records exclusions without changing corpus bytes or validation.
Use training data for fitting and held-out validation for model selection. Keep
all datasets and generated results out of Git.

### Truncation controls

`tests/test_emission_ceiling.py` covers budget masking, original-action policy
scoring, input/parameter gradients, zero-capacity latent behavior, uncapped
inference and saved-config migration. `tests/test_policy_graph.py` checks the
single layout construction and unchanged sampling RNG. The existing single-model
GPU workflow reuses compilation across capped, mixed-density and zero-capacity
routes, including fixed replay and gradient/optimizer participation. These are
functional controls, not memory guarantees for arbitrary architectures.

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
`NativeVariableRegions` for two scales or `ThreeScaleVariableRegions` for three. `finish_step()` follows each optimizer update;
`close()` safely releases retained state. Native optimized execution is the hierarchy default. `--no-optimize-routes`
selects the explicit reference route, and existing compilation controls remain
available.

The native adapter retains four fixed replay boundaries: encoder/gate, separate
shared byte K/V-prefix preparation, policy/layout, and joint loss. Preparation
stays separate so all-off routes do not change unused pooling gradients from
None into zero. Sampling remains outside replay and consumes the original full
random tensor once per real forward. Fixed capture warmup does not sample.

For two scales, the selected byte-NTP route runs before the packed no-grad
rewards. Variable pooling, coarse layers, fusion, byte decoder and logits/CE invoke the actual
model methods inside one combined downstream compilation region. The existing host metadata read provides emission counts and
ceiling decisions. Native calls round positive coarse demand upward to the
128-token grid before pooling and interval construction, bounded by the byte
horizon. Zero stays zero, keeping unused pooling/coarse gradients None. Group
size remains configurable (default G2); masks are never deduplicated.

Truncation executes every window with capped boundaries; no window or prediction
loss is rejected. Byte costs remain separate from optional latent-loss statistics
and diagnostic logits.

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

Training objectives belong in `model/objective/`; execution adapters and compilation
helpers in `model/runtime/`. Changing an activation or projection should change its
actual model method, not introduce another optimized formula.

Local and global attention implement `prepare(length, device)` and
`prepared_resources()`. Replay retains these resources through that interface;
attention types do not inherit from one another for discovery. Pool preparation
returns a tuple in every implementation. Mixers are constructed directly while
preserving projection names and seeded initialization order.

Training route planning, host metadata transfer and selected/reward execution
live in `model/runtime/routed_execution.py`; this directory defines the predictor
computations used by compiled native and eager execution.

Temporary mathematical checks and prototypes belong in [`tmp/`](../../tmp/README.md), not beside maintained architecture modules.

## Objective semantics

The base computes byte losses and `_loss_terms`, then assembles diagnostic
results separately. It also pools completed byte intervals for architecture classes. All-route layout and reward-cost assembly live in `model/runtime/`;
they preserve the intended objective without deduplicating repeated sampled routes.

Objectives consume a feature tensor directly. Training uses the selected route's
NTP loss while reporting full-group byte NLL; emission penalties retain the
original window denominator. Route scheduling, metadata transfer and ceiling
execution filtering belong in `model/runtime/routed_execution.py`.

Use [`tmp/`](../../tmp/README.md) for one-off objective checks; keep reusable formulas here and persistent correctness controls in `tests/`.

## Three-scale composition and credit

`ThreeScaleHierarchy` adds exactly one middle→top edge to the existing model
modules. There is no arbitrary-depth executor. Existing baseline/two-scale module
names, parameter initialization and checkpoint interfaces are retained.
`--layers-per-scale 1 1 2 --decoder-depths 1 1` denotes byte/middle/top encoders,
then receiving byte/middle decoder depths; decoder list order is **byte, middle**,
not execution order. `--scale-widths` and `--scale-mixers` use byte, middle, top
order. The byte encoder/decoders use SWA; middle/top encoders select SWA or causal
global attention with index RoPE. The scalar two-scale controls remain unchanged.

Each original byte window has G paired complete trajectories, not G². Byte
encoding/gate 0 and byte pooling/fusion preparation are shared. Lower pooling,
the middle encoder and gate 1 execute with gradients for **all G routes**.
Gate-1 score gradients reach middle layers, lower pooling and byte encoding,
including routes not selected for direct byte prediction. Only after gate 1 does
execution split: one selected top/fusion/decoder/NTP path with gradients, then
G−1 packed no-grad reward paths. Middle states are reused; upper K/V/prefix
preparation is performed after this split. There is no second middle encoder pass.

Only completed patches are pooled, with no forced final emission. Each real
middle token carries its exclusive raw-byte end. Gate 1 acts at that end minus
one; top boundaries compose through the same map. Inclusive completed-patch
fusion lets a boundary at byte t first affect prediction of byte t+1. Padded
middle states are explicitly masked: a zero input is not assumed to produce a
zero gate output. Zero top capacity still permits middle decoding; zero middle
capacity uses byte-only conditioning. Mixed empty rows remain padded.

Both policies use the **same detached raw-byte NTP losses**. For route i, subtract
the leave-one-out peer cost at every byte. A decision at raw-byte t receives the
future suffix from t+1 onward, discounted per byte and divided by byte-window
length. Gate 1 gathers this suffix at its mapped byte timestamp, not its native
token index. Scores sum over eligible decisions, average over original B/G, then
sum over gates; there is no upper token-count normalization. Anchor-first
centering preserves exactly zero credit for identical cost tensors.
`--routing-decays GAMMA0 GAMMA1` sets independent **per-raw-byte** discounts;
omission broadcasts `--routing-decay`. Distinct discounts require distinct byte
suffixes. Final-byte and padded decisions have zero predictive credit. Discounts
below one intentionally change credit horizons; unequal discounts are not an
exact gradient of one shared undiscounted sequence loss.

Per-level `--lambda-emit-levels`, `--lambda-gate-softplus-levels` and
`--lambda-gate-confidence-levels` override scalar broadcast weights. Probability
and softplus means use each original window's eligible sequence/group entries
before squaring or raising to k. Empty upper windows contribute connected zero.
These are local differentiable regularizers; no lower occupancy-score correction
for the upper regularizer is introduced. Latent losses are not added to RL rewards.

`--emission-ceilings X0 X1` applies earliest-boundary truncation independently on
each native axis; scalar `--emission-ceiling` broadcasts when the pair is omitted.
Upper eligibility comes from executed lower patches. Rewards use executed masks,
while both score terms retain original samples, including post-cap actions. Caps
bound actual counts, not guaranteed VRAM. Validation is uncapped at both gates.

The runtime compiles two variable model methods: lower pooling→middle/gate 1,
and upper pooling→top→middle decoder→byte decoder/readout. Each compressed axis
independently rounds positive lengths to 128; zero remains zero. RoPE capacities
stay stable and Flex sparse metadata retains the nonzero-head-stride adjustment.
Byte encoder/gate, separate byte preparation, lower layout and first-gate joint
loss retain fixed replay; upper policy/loss stays native. Sampling occurs outside
capture once per level, byte first then middle. Upper draws use padded [B,G,S1];
padding is ignored, but changing alignment can change future RNG consumption.
Supplied actions consume no draws. One compact count transfer per dependent
level supplies capacities and telemetry without per-row host reads.

Three-scale latent NTP remains selected-only, low-rank full-state prediction.
`--latent-ntp low_rank` defaults to top placement; `--latent-ntp-weights W0 W1`
sets middle/top placement and weights explicitly, with zero disabling that
predictor. `--latent-ntp-bottlenecks R0 R1` sets each rank; defaults are half of
the receiving scale's width. Middle prediction reads the final middle state after
top fusion/decoder and targets the next normalized lower pooled input. Top
prediction reads the top backbone and targets the next normalized top pooled
input. Targets detach; real adjacent pairs never cross rows or unfinished tails.
Separate `latent_ntp_levels` losses/pairs identify each edge; no zero/one-patch
predictor call is inserted merely to manufacture zero gradients.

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
can remain opaque. Trace attribution includes runtime and driver launches; native
autograd-worker launches use the enclosing process backward range when no
thread-local range exists. Missing NVML coverage is reported explicitly.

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
native call counts, actual/padded token volume and cumulative capped-window counts.
For three scales, capped windows are counted once across both levels, with
separate level trigger counts. `middle_level0` actual/padded volume covers all G
middle-policy routes; `selected_decode_level0`/`reward_decode_level0` describe
middle decoder work, and `selected_level1`/`reward_level1` describe top tokens.
Upper gate rates and histograms use native middle-token units; the byte-equivalent
frequency divides emitted upper tokens by eligible original byte decisions.
Per-level latent numerators/pair counts join the same packed metrics transfer.
Sparse truncation events preserve recoverable source-window identities and sampled
and executed route counts; they are buffered, not flushed each step. Telemetry
reports `windows_capped`, `capped_percent` and `emissions_removed`. Sampled
emission statistics remain raw policy statistics. Actual coarse-token volumes use
executed counts. Sampled and executed counts share the existing host metadata transfer; no
additional fence or probability-array transfer is needed.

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
`--level 0` selects byte decisions; `--level 1` selects middle decisions. Upper
boundaries project to raw bytes through their endpoint maps for patch age and
text placement. Native emission rates divide by eligible middle decisions;
byte-equivalent rates use raw bytes. Missing upper decisions are **unavailable**,
never skip decisions or p=0 observations in confidence summaries. New v2 caches
record an immutable level, eligibility and native byte timestamps in addition to
probabilities from the same inference pass. Older caches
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
requested. Each direct check records verification results and untested scope under
`runs/checks/`; documentation edits alone do not trigger repeat tests.

## Optional coarse Latent NTP

`--latent-ntp low_rank` enables an independent selected-route auxiliary
objective; `none` is the default and creates no predictor parameters. The weight
`--lambda-latent-ntp` defaults to 0.1. `--latent-ntp-bottleneck R` sets the
intermediate width, a positive integer smaller than coarse width D; omitting it
uses `D//2`. D must be at least2. The predictor is RMSNorm(D) → bias-free
Linear(D,R) → Linear(R,D), without an intermediate activation. Predictor RMSNorm
uses eps=1e-5 and affine weights.

For normalized pooling outputs z and final coarse states c, the predictor reads
c[j] and regresses the FULL next pooled representation z[j+1]. The target detaches
after the existing pooling RMSNorm; the current predictor/coarse-input branch
remains differentiable. Dense projection and residual targets are removed.

SmoothL1 (beta=1) runs in FP32, averaged over channels and real adjacent patch
pairs across windows. Padding, each window's last patch and unfinished byte
suffixes contribute nothing. Truncation determines the executed patch sequence;
it does not remove windows. No valid pairs gives zero. Zero/one actual patch
keeps predictor gradients None, even in a larger padded native bucket: the adapter
uses the existing host emission count to skip the unused predictor, preserving
its optimizer-participation contract.

For two scales, per-window loss sums/counts travel as an optional third
selected-predictor output. The weighted scalar is added outside the parameter-free result replay
region, keeping byte costs and RL returns unchanged. Only the selected gradient
route computes the auxiliary loss; no-grad rewards and validation omit it. The
actual predictor method is compiled when model compilation is enabled. Its
parameters use the same LR and decay policy as the rest of the model.

Training logs include unweighted `latent_ntp_loss` and `latent_ntp_pairs` through
the existing packed metrics transfer. Across logged microbatches the latent loss
is pair-weighted. Validation, byte NLL/PPL, sampled actions, REINFORCE rewards,
emission penalties and confidence penalties keep their existing definitions.
Enabled checkpoints require their saved bottleneck width; default half-width
low-rank full-state checkpoints retain the same parameter keys and load unchanged.
Disabled models retain their prior keys and initialization RNG consumption.
Saved full-state low-rank configs may omit the bottleneck and their historical
`latent_ntp_target=next` field is discarded. Enabled dense/residual configs are
rejected rather than silently interpreted as a different model/objective; use
historical frozen sources to inspect those checkpoints.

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
existing confidence penalty. All gate penalties retain original policy eligibility; truncation changes
execution boundaries only, so no regularizer is masked by ceiling rejection. The existing G1 evaluation behavior is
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


### Generated C++ cache paths

PyTorch 2.15's C++ command builder leaves generated source/output paths unquoted.
A cache root containing spaces can therefore fail when a compiled region emits
a CPU scalar kernel (including the upper policy objective). `CompiledMethod`
installs an idempotent command-quoting guard, retaining the actual source arguments
at builder initialization; `_orig_source_paths` alone is empty for local builds.
Only shell tokenization changes. Cache location, generated math, compiler flags,
backend ownership and warmed dispatch remain unchanged. The guard does not
suppress compiler failures or switch execution backends.

### Variable-length SWA mask resources

SWA and global RoPE resources reserve the configured input horizon at model setup;
standalone modules grow capacity as needed. SWA retains a capacity mask, and uses
PyTorch's `BlockMask._adjust` to derive an exact-length view inside the compiled
math. Its logical sequence lengths therefore follow the activation's symbolic
length rather than a static module attribute. The exact-capacity path reuses the
mask directly. Causality, window width and attention equations are unchanged;
attention still computes only the requested sequence, not the reserved horizon.

This matters for three-scale middle decoding (and any variable-length SWA stage).
An exact-length module mask forces FlexAttention's shape equality check to
specialize the activation length despite `dynamic=True`. Two-scale global-coarse
models decode with SWA only at the fixed byte length and did not expose that
combination. Resource growth or genuine execution-context changes can still
compile a new variant; changing lengths within a prepared capacity must not
require one variant per length. No compiler limit is raised.

### Shared native helpers and CPU setup

Three-scale native adapters call `CompiledMethod` on the actual model's
`middle_policy`, `downstream` and `upper_objective` methods. They do not register
additional wrapper modules or duplicate these methods' equations. Explicit
adapter arguments describe downstream tensors; positional-index extraction and
unused two-scale wrapper construction are removed. Checkpoint parameter names,
parameter identities, selected/reward ordering and fixed-region ownership remain
unchanged.

Two- and three-scale probability/softplus regularizers share
`regularization_loss`; confidence aggregation retains its existing normalization.
Routing telemetry uses one decoder for the compact sampled/eligible/executed
counts, with an explicit emission level and metadata-length validation.

Model construction reserves attention resources through the existing generic
resource interface only on CUDA. CPU models prepare resources on demand. The
previous unconditional SWA setup could invoke `create_block_mask` compilation
during CPU construction; the correction removes that unintended side effect
without changing GPU training math or previously collected GPU results.
