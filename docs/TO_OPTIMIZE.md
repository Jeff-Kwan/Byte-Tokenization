# Optimizations to revisit

- **Multiscale training step:** investigate the slow fast-training implementation of `[1,1,2]+[1,1]` before resuming or launching another full run. The PG19 B8/L32768/G5/T4 run was stopped on request after its latest logged step 1,900 of 83,818. Recent speed was 1.91–2.54 seconds/step, implying roughly 44–58 hours remaining, compared with approximately 0.04–0.06 seconds/step for the completed two-scale hierarchy runs.
- Profile CPU dispatch, synchronization, dynamic shapes/compilation, pooling, and nested decoding. Inspect why middle-stage replay recorded zero hits and zero retained shapes, while coarse-stage replay had only 13 hits across 3,800 calls at step 1,900. The specialized two-scale selected/reward/layout/result replay helpers are disabled for multiscale; assess safe bounded replay coverage for its actual computation.
- Audit route packing and deduplication: middle encoder work currently runs for all routes before deduplication; complete routes are deduplicated only after the final gate. Only the first byte encoder is shared. Preserve gradients through the first pooling and route-dependent middle encoder for the second gate RL objective; reward-only computation after the final gate can run without gradients.
- Preserve B8, 32k context and G5. Verify gradient and optimizer behavior, report reward-rounding effects separately, and repeat warmed 100%-emission memory checks after execution changes. Do not resume training automatically.

Run artifacts: `runs/pg19-t8/hier-1-1-2-post1-1-g5-t4-2epoch/`. Latest saved checkpoint may precede the last logged step; inspect it before any explicitly requested resume. The other four queued models completed successfully.

## Remaining two-scale work

- Local native RMSNorm/MLP compilation is integrated and enabled by default.
  Retained reward replay remains the scheduler default. Current measurements,
  numerical controls and the reference switches are in OPTIMIZATIONS.md.
- Investigate additional residual/activation/copy fusion and packing efficiency.
  The random-init2000-step profiles were predominantly GPU work; CPU event waits
  include queued GPU execution and are not independent removable overhead.
- Keep coverage scoring experimental. Improve regime-duration/recurrence
  estimates and replacement-cost accounting before adoption. The256-call
  scorer with an empirical replay/eager ratio still lost to retained scheduling
  in the noisy test ending at30%. Do not reintroduce lifetime capture caps.
- Whole-block compilation would require keeping shape-dependent attention
  preparation outside the compiled tensor region and preserving replay buffer
  ownership. Local arithmetic regions currently reuse compiled graphs across
  tested batch/sequence changes; new widths/dtypes may require compilation.
