# Coarse Latent NTP implementation and verification

> Initial integration record, before retirement of variable-shape replay and
> calibration. Its numerical evidence is preserved; current execution contracts
> are in [the maintained reference](IMPLEMENTATION_REFERENCE.md).

The optional selected-route auxiliary objective is implemented. Its
[definition and configuration](IMPLEMENTATION_REFERENCE.md#optional-coarse-latent-ntp)
cover dense and D/2 low-rank readouts, normalized detached pooling targets,
SmoothL1 regression and a default weight of 0.1. It is disabled by default.
No training or performance benchmark was launched.

## Verification

Focused CPU controls passed for both predictor types: independent SmoothL1
alignment/masking oracle, detached target gradients, prediction-path gradients,
byte-cost/RL isolation, initialization and sampling RNG, checkpoint round-trip,
configuration validation, metrics, native-adapter gradients/AdamW updates,
ceiling handling, zero/one-patch grad=None participation, shared-provider keys and
native reward exclusion. Existing emission-ceiling, replay-cost, shared-pool and
training-telemetry controls also passed. No full test suite was run.

The tiny CUDA control reused one 8D hierarchy, mean pooling and native SDPA
attention with the actual production SelectedRegion/capture helper. The actual
LatentNTP method used Inductor compilation. Two captured buckets served
128 → 256 → 128 coarse capacities with changing masks. Every invocation included
forward, backward and optimizer work; valid-pair counts were 190, 382 and 254.

- FP32: losses matched, maximum observed parameter-gradient absolute difference
  was 2.33e-9. Input gradients, grad=None patterns, optimizer parameters and moments
  passed focused comparisons. Control time was 32.8 seconds including compilation
  and capture, not a training-performance measurement.
- BF16: all losses were finite and matched at the reported precision; gradients
  broadly matched (maximum observed module gradient difference 6.11e-5).
  Predictor gradient differences were below 5e-10. Control time was 16.9 seconds
  with compiler caches reused. BF16 is a numerical sanity check, not an exact
  eager/compiled optimizer-equivalence gate.
- A strict initial BF16 parameter comparison failed: one near-zero backbone
  gradient produced about 1.96e-4 parameter-update difference at LR 1e-4. FP32
  checks passed; this is consistent with BF16 rounding sensitivity amplified by
  AdamW. The feature's predictor updates matched in the recorded BF16 checks.
  No production workaround or relaxed execution semantics were introduced.

[FP32 raw evidence](../../runs/checks/latent-ntp/fp32.json) and
[BF16 raw evidence](../../runs/checks/latent-ntp/bf16.json) include per-module errors.
Development-control sources are stored alongside these ignored run artifacts.
The permanent CPU regressions are in tests/test_latent_ntp.py.

## Coverage limits

This verifies the new objective and selected captured-output contract, not
full-size PG19 throughput, Flex pooling, all fusion architectures or an allocator
stress campaign. Shared-provider optional-output dispatch and role exclusion
received focused CPU wiring checks; the complete shared-pool GPU scheduling path
was not rerun. Existing pool lease/accounting controls were reused. Low-rank math
received CPU coverage; the tiny GPU control used the dense predictor.

Existing objectives and rewards remain separate. Reward-native execution omits
auxiliary work; shared captured providers retain the full training graph and
ignore auxiliary outputs for rewards. Enabled replay keys distinguish pair-bearing
from zero/one-patch requests, preserving unused predictor optimizer participation.
No new scheduler, headroom estimator or online calibration policy was introduced.
