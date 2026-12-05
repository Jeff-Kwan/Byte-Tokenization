# Native-execution cleanup

Implemented on 2026-12-05 against the accepted compiled-native hierarchy path.
No full training or performance benchmark was launched. Existing checkpoints,
frozen run sources and historical investigation evidence remain unchanged.

## Resulting implementation

- One hierarchy training adapter: compiled native variable pooling/coarse/fusion/
  decoder work, selected NTP first and then packed no-grad rewards. G2 remains the
  default, G stays configurable, and no deduplication is performed.
- Fixed replay remains for encoder/gate, separate pooling preparation,
  policy/layout and joint loss. Baselines keep compilation/full-step replay.
- Exact-key cache with the existing two-/four-in-32 admission and 64-call capture
  cooldown. Variants remain until explicit safe clear; no compatible-capacity
  search, eviction policy, allocation scorer, quotas or headroom calibration.
- Borrowed-input validation, producer/resource ownership, output overwrite and
  retained-backward guards, private cotangents, cloned input gradients, completion
  events, and backend lifetime guards remain.
- Removed variable providers, economic allocation/residency forecasts, shared-pool
  leases/cotangent banks, calibration modules, corresponding CLI/presets/launcher
  and diagnostic branches, and five obsolete test modules. No production imports
  from tmp, exported legacy copy, or parallel scheduler remain.
- Historical execution fields load through one explicit ignored-field list.
  New configs serialize only supported settings. The fixed 128-token alignment
  is defined in one model helper; old scheduling buckets cannot change it.
- Telemetry keeps actual fixed replay and native-call counts, loss/emissions,
  latent metrics, capacities, VRAM and ceiling volumes/events. Scheduler/refusal/
  dummy variable-replay counters are removed. Diagnostics no longer wait for
  scheduler convergence or require costs/horizons.

A review found and fixed a configuration-default gap: --optimize-routes had been
store_true, leaving plain hierarchy configs outside the native adapter despite
presets enabling it. It now defaults on, with --no-optimize-routes for an explicit
reference path. The completed preset-based training results were unaffected.
A focused regression now omits that field and constructs the model through the
actual factory before asserting native selection and no calibration subprocess.

## Verification

| Check | Result | End-to-end time |
|---|---|---:|
| CPU suite | 77 passed, 9 GPU checks deselected | 17.42 s |
| Focused corrected-default regression | 1 passed | 3.95 s pytest |
| Single-model GPU workflow | 9 reported checks passed, no skips/failures | 206.74 s |

CPU coverage includes old-config loading/new serialization, all maintained
presets, exact cache admission/cooldown and semantic variants, zero/one latent
participation, independent objective and masking formulas, borrowing, output
ownership, retained backward, routing RNG and native execution wiring. The full
CPU suite was not repeated for the final isolated default fix; its one relevant
regression passed. Documentation-only updates did not trigger retesting.

The GPU workflow reused one compiled D32/B2/T384/G2 hierarchy with Flex pooling,
Flex fusion, two global-RoPE coarse blocks and the dense latent objective across
13 predefined training steps. It covered changing coarse capacities (128→256→128),
zero/one-patch, mixed/all-rejected ceiling cases, outputs/losses, parameter gradient
participation, finite optimizer parameters/moments, checkpoint/RNG and deterministic
inference. A small noncompiled CUDA control retained producer/consumer borrowing,
input-gradient agreement, live-output overwrite rejection and two exact baseline
full-step forward/backward/AdamW replay updates.

Four fixed regions captured once each. Encoder/gate, preparation, layout and
result recorded 12, 11, 12 and 9 replay hits respectively. Selected/reward native
calls were 12 each (the all-rejected batch skipped both), with capacities
{0,128,256}. No variable capture was performed.

BF16 comparisons used identical detached RL returns for the reference policy
surrogate, isolating gradient correctness from small byte-CE rounding effects on
advantages. All losses were finite. Worst observed relative gradient-norm errors
were 2.09% pooling, 1.43% backbone stages, 1.17% fusion, 1.11% pooling norm,
0.62% post-decoder, 0.38% latent predictor, 0.32% readout, 0.23% embedding,
0.076% post norm and 0.0011% gate. grad=None patterns and optimizer participation
matched. Exact eager/compiled BF16 AdamW agreement near zero gradients was not a
completion criterion.

Raw evidence:

- [CPU report](../../runs/checks/20261205T082044.254814Z-cpu/report.json)
- [GPU report](../../runs/checks/20261205T082110.536970Z-gpu/report.json)
- [Per-module GPU observations](../../runs/checks/20261205T082110.536970Z-gpu/workflow.json)

Independent read-only reviews of native dispatch/signatures/objectives and of
capture ownership found no additional actionable regressions.

## Limits

This intentionally removes variable CUDA graph scheduling and its associated
execution alternatives. It is not a workaround for an unresolved numerical bug,
and no speedup is claimed from the verification elapsed times. Fixed graph pools
still occupy VRAM alongside ordinary downstream workspace; arbitrary large
B/T/G/models can still OOM and errors propagate without workload reduction.

The focused GPU check is not a full-size PG19 capacity/stress run, a fusion/width
matrix or a long training reproduction. BF16 gradient tolerances do not establish
bitwise identity. The load diagnostic and optional journal remain directly
invoked tools, not training prerequisites. PyTorch's existing create_block_mask
_compile deprecation and Triton default-fusion warnings were observed; they did
not fail verification and were not expanded into unrelated implementation work.


## File-consolidation follow-up

Completed the subsequent file consolidation without changing model equations or
replay algorithms. The retained directories contain eight generic runtime modules
and seven model-runtime modules, excluding package markers.

- Captured entry records moved from cuda_runtime/regions.py into capture.py;
  private_pool_reserved moved from accounting.py into memory_metrics.py.
- Model baseline compilation and complete-step replay share baseline.py.
- Encoder/gate, pooling preparation, policy/layout and loss classes share
  fixed_regions.py but remain separate captures and autograd regions.
- Flex compilation dispatch, compilation setup and attention-resource helpers
  share compilation.py. Baselines no longer import resource preparation from a
  hierarchy replay module. Architecture imports remain inside configuration
  functions to avoid cycles.
- The eight superseded source files were deleted after maintained callers were
  updated. No import-forwarding compatibility modules remain. Obsolete
  whole_byte_compile/whole_global_compile in-memory flag cleanup was removed;
  these were not checkpoint parameters or live execution settings.

Lifetime/staging remain separate safety contracts. Private cotangents, cloned
input gradients, resource/producer references, borrowed-view validation and
retained-backward protection are unchanged. Standalone safe clear/shutdown
behavior is unchanged; no new lifecycle flags or unsafe internal-clear API were
added to optimize cold shutdown. The separate pending CompiledMethod performance
proposal was not implemented here.

An independent static review found no concrete bug in class-body preservation,
imports or generic/model responsibility boundaries. One new CPU control imports
all retained runtime modules, asserts absence of forwarding paths and checks that
generic runtime modules do not import model code.

Checks ran once after the moves:

| Check | Result | End-to-end time |
|---|---|---:|
| Focused CPU/import suite | 78 passed, 9 GPU checks deselected | 17.27 s |
| Existing single-model GPU workflow | 9 passed, no skips/failures | 108.16 s |

The GPU workflow reused one compiled model across the same 13 native training
steps and small baseline/ownership controls documented above. Compiler caches
were reused; these elapsed times are verification durations, not training runtime
measurements or a claimed speedup. No training, fusion/architecture matrix,
capacity sweep or benchmark was launched. Existing scope and BF16 caveats remain.
Documentation-only final edits did not trigger another test run.

[CPU evidence](../../runs/checks/20261205T083445.183930Z-cpu/report.json) ·
[GPU evidence](../../runs/checks/20261205T083516.912930Z-gpu/report.json) ·
[Per-module observations](../../runs/checks/20261205T083516.912930Z-gpu/workflow.json).
