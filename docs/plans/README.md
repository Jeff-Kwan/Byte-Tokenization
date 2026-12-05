# Plans

Implementation, investigation and experiment plans.

| Document | Scope |
| --- | --- |
| [PG19_LATENT_TARGET_QUEUE.md](PG19_LATENT_TARGET_QUEUE.md) | Prepared four-run 256D bilinear next-state/residual latent comparison |
| [NATIVE_OPTIMIZATIONS.md](NATIVE_OPTIMIZATIONS.md) | Integrated compiler and downstream execution optimization specification |
| [NATIVE_EXECUTION_CLEANUP.md](NATIVE_EXECUTION_CLEANUP.md) | Native hierarchy execution and retained fixed-region replay cleanup |
| [PG19_G2_NEXT_QUEUE.md](PG19_G2_NEXT_QUEUE.md) | Completed G2 confidence, expansion and depth experiment specification |

## Historical variable-replay investigations

These concern retired execution support. Preserve them as investigation history;
current runtime use is documented in [model/runtime](../../model/runtime/README.md).

- [Shared downstream providers](REUSE_NTP_GRAPH_FOR_REWARDS.md)
- [Economic replay allocation](ADAPTIVE_REPLAY_ALLOCATION.md)
- [Co-modulation runtime investigation](CO_MODULATION_TRAINING_SLOWDOWN.md)

Findings and completion records belong in [reports/](../reports/README.md).
