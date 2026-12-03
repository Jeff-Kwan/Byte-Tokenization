# Documentation

The `/docs` root is user-facing. Only documents explicitly designated by the user
belong directly here. Do not automatically add plans, reports or other documents
to the root.

| Location | Purpose |
| --- | --- |
| `/docs/` | User-designated documents |
| [`plans/`](plans/README.md) | Implementation, investigation and experiment plans |
| [`reports/`](reports/README.md) | Investigation write-ups, experiment results and interpretation |

Reports may summarize and link to generated evidence. Raw logs, checkpoints,
probe caches and other run artifacts remain under ignored `runs/`.

Directory purpose, navigation, code inventories and usage belong in the
corresponding directory README. Put measured performance, validation outcomes
and investigation findings in `reports/`, not in READMEs.

Start with `model/README.md` for model organization, `cuda_runtime/README.md` for
execution contracts, and the `analysis/`, `profiling/`, `diagnostics/` and
`experiments/` READMEs for callable workflows.

Temporary scripts and checks belong in [`tmp/`](../tmp/README.md), not in documentation directories. Keep maintained plans and reports in their respective subdirectories.
