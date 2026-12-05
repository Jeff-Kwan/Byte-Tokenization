# Lean replay allocation: production integration

> Historical implementation: variable-shape replay allocation, shared providers
> and cost calibration have been retired. Measurements below retain their original
> execution context. See [the current reference](IMPLEMENTATION_REFERENCE.md).

## Status

The accepted lean scheduler is now the sole economic scheduler in `cuda_runtime`.
Model adapters provide cost/work features and exact capture inputs. Production has
no scratch imports, process-local class replacement, predictor proxies or hidden
entries. The broader-search implementation and temporary investigation checks were
removed after verification; raw evidence remains under `runs/`.

## Correctness

Focused CPU controls cover eligibility, investment liveness, contextual refusal
backoff and expiry, compatible/native service, cheap unchanged boundaries,
dependency ownership, shared physical accounting, actual release and offline capture.
Artifact controls reject foreign model shapes/work features, execution settings,
Torch/CUDA/GPU and backend identities. Timing values and extrapolation are unchanged.

One small compiled G3 hierarchy was reused for output, per-parameter gradients,
own-gradient AdamW updates/moments, exact `grad=None`, RNG, borrowed buffers and
variable-capacity replay. Numerical angles passed. The initial short sequence
missed a paired exact capture opportunity: dedup changed reward rows before the
plan could complete. Two targeted replay checks corrected the demand sequence;
the final 20-step observation has no recorded errors, with two selected and two
reward captures and one eviction in each region. No tolerance was relaxed.

Final observed worst relative parameter-gradient norm error was 1.63% (backbone),
1.18% (pooling), and 0% (gate); worst per-module moment norm error was 1.24%.
Controls retain BF16 tolerances: gradient norm `5e-5 + .06*reference_norm`,
moments `1e-6 + .12*reference_norm`, parameter coordinate atol `2.1e-4` at LR `1e-4`.
These are numerical-equivalence checks, not bitwise or long-run convergence claims.

Evidence: [correctness summary](../../runs/verification/lean-production/correctness-summary.json),
[initial GPU observations](../../runs/verification/lean-production/gpu-tmp/shared-gpu0/report.json),
[final transition observations](../../runs/verification/lean-production/replay-final-tmp/shared-gpu0/report.json).

## Single learned-checkpoint run

Saved 256D FiLM configuration/weights, B16/T16384/G3, saved deduplication and
ceiling settings, BF16, real filtered training windows, LR0 full forward/backward/
AdamW. Fresh optimizer/cache state and the saved initial RNG. Horizon 42,792;
200 warmup + 800 measured + 200 final steps, no additional trace or other arms.
Model weights remained exactly unchanged. Main input, routing-metadata and ending
RNG hashes match the saved temporary-runtime check.

| Window | Mean wall ms | Median stream ms | P95 stream ms | GPU utilization | Peak allocated / reserved GiB | Compiler seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| main (800) | 117.39 | 75.93 | 102.65 | 57.53% | 11.29 / 25.11 | 29.74 |
| final (200) | 76.41 | 71.75 | 94.78 | 90.21% | 9.92 / 25.11 | 0.00 |

Total invocation: **374.40s**; setup/warmup 262.29s.
The main window is slower than the saved 87.45ms / 76.82% result: it includes
29.74s of compiler activity (seven FX cache misses), versus 8.91s previously.
Its longest step was 30.33s. These costs remain in the reported mean; no outliers
were filtered and compiler time is not subtracted into a claimed counterfactual.
The final window had no compilation and measured 76.41ms / 90.21%, versus the
saved 78.77ms / 84.61%. Final windows use different later data because this run
omitted the historical 64-step trace; this is not a paired speedup claim.
Startup compiler/cache temperature differed. The unchanged serving decisions and
final clean timing support the migration; the unadjusted main average did regress.

| Window | Selected / reward native | Captures / evictions | Capture time ms | Scheduler CPU ms/step | Actual reviews / evaluated states |
| --- | ---: | ---: | ---: | ---: | ---: |
| main | 347 / 383 | 0 / 0 | 0.00 | 11.23 | 25 / 348 |
| final | 95 / 83 | 0 / 0 | 0.00 | 8.41 | 6 / 72 |

Scheduler CPU measures the direct resolution/boundary scopes, not all host work;
it overlaps GPU execution. The earlier main scope was 9.54ms/step; accounting
and refusal behavior are now explicit production paths. No new per-step snapshots,
GPU synchronization or online component timing were added for scoring.

Main native reasons are exactly the saved allocation: selected 347 missing
compatible graphs; reward 117 missing and 266 deliberate estimated-cost bypasses.
Final native reasons: selected 95 missing; reward 24 missing and 59 bypasses.
Coverage misses are not automatically memory refusals. Detailed requested/available
capacities, estimated costs and admission labels are retained in the raw JSON.

Across setup and all windows, selected captured twice and evicted once; reward
captured twice without eviction. Their inclusive capture-helper/accounting timers
were 43.72s / 18.16s and include initial compilation. The native capture recorder
counted 13 low-level capture calls totaling .174s; that narrower API timer omits
compiler, helper warmup, instantiation and physical accounting. These are different
scopes and must not be added or compared as interchangeable capture overhead.

Evidence: [full production report](../../runs/profiling/adaptive-allocation-gpu/film256-production/report.json),
[native reasons](../../runs/profiling/adaptive-allocation-gpu/film256-production/native-reasons.json),
[saved comparison](../../runs/profiling/adaptive-allocation-gpu/film256-lean-hotpath/report.md).

## Setup, cleanup and uncertainty

`diagnostics.measure_training` is the single reusable direct checkpoint-churn
command; it imports only maintained infrastructure and requires explicit paths.
`diagnostics.replay_costs` supplies the separate executable four-capture preparation
workflow. Its input/setup and capture-accounting contracts have CPU coverage;
the new end-to-end calibration CLI has not received a separate GPU run. It uses
independent selected input leaves unless real borrowed bindings are supplied,
so its staging scope can differ from a resident borrowed-buffer anchor.

The accepted timing artifact was copied with strict compatibility metadata,
verified against recorded configuration/checkpoint identity; timing fields were
not remeasured or changed. Historical SDP defaults were reconstructed from the
installed defaults because the old harness had no overrides. Original raw files
are preserved. Memory forecasts remain empirical: unseen workspaces, fragmentation
and backend changes can still cause real OOM. No universal safety, optimality or
learning/convergence claim follows from this single fixed-weight stream.
No full training or broader benchmark sweep was part of this verification.
