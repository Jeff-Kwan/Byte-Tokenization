# Remaining execution work

Implemented replay/residency contracts and measurements are maintained in
[execution/README.md](../execution/README.md). Completed plans and obsolete
stage-only implementation instructions have been removed.

- **CUDA error700:** the128D fault remains unlocalized. Known bugs are repaired;
  restored checkpoint replay and isolated dense reward memcheck passed without
  reproducing the historical cache/timing state. Preserve requested phase fences,
  per-window lengths and failed-run evidence. Do not equate the separate emission
  penalty correction with a CUDA fix or start extra sweeps/full runs without a request.
- **Three-scale full-size performance:** profile the current per-level/nested
  pipeline before another full run. Verify intermediate gate gradients through
  pooling/encoding, original prefix multiplicities, empty tiers, adaptation and
  actual selected/reward replay coverage. Old stage-only timings do not describe it.
- **Residency coverage:** extend existing20%→2%→30% and warmed60% controls to the
  expanded-width and full-size three-scale workloads when requested. A previous
  passing preflight is not a long-run memory proof. Measure calibration/capture
  overhead and paired throughput; conservative forecasts still reduce coverage.
- **Device work:** investigate remaining reward byte-decoder work, routing/gather
  traffic and residual/activation copies after the architecture settles. Preserve
  B/context/G, native references, producer ownership and own-gradient optimizer
  checks. Do not infer savings by adding overlapping profiler categories.
- **Optional extraction:** generic pinned metadata enqueue/read ownership and
  layout restoration helpers could be separated while keeping sampling,
  equivalence and RL credit assignment in model code. Reuse existing telemetry;
  avoid hot-path synchronization or more frequent logging.

Before requested large hierarchy runs, warm full forward/backward/optimizer steps
near60% emission at the exact configuration. Capacity OOMs are advisory; actual
training errors propagate. No automatic resume, smaller B/G, permanent capture
cap, hardware-fraction ceiling or disabled optimization is authorized by this list.
