# Documentation

The `/docs` root is user-facing. Only documents explicitly designated by the user
belong directly here. Do not automatically add plans, reports or other documents
to the root.

| Location | Purpose |
| --- | --- |
| `/docs/` | User-designated documents |
| `/docs/plans/` | Implementation, investigation and experiment plans |
| `/docs/reports/` | Investigation write-ups, experiment results and interpretation |

Reports may summarize and link to generated evidence. Raw logs, checkpoints,
probe caches and other run artifacts remain under ignored `runs/`.

Directory usage and code inventories belong in the corresponding directory README.

Start with `model/README.md` for model organization, `cuda_runtime/README.md` for
execution contracts, and the `analysis/`, `profiling/`, `diagnostics/` and
`experiments/` READMEs for callable workflows.
