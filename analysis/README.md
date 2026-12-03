# Analysis and probes

Research analysis and model-probing code belongs here. Keep one callable script
per analysis, reusable across layer counts, widths and fusion strategies. Extend
the existing probe rather than adding overlapping scripts for individual runs.

Training orchestration belongs in `experiments/`, runtime measurements in
[`profiling/`](../profiling/README.md), and execution/load investigations in
[`diagnostics/`](../diagnostics/README.md). These probes run only when called
directly; importing them does not launch inference.

## Inventory

| Module | Analysis |
| --- | --- |
| [analyze_patch_age.py](analyze_patch_age.py) | Per-byte NLL at integer byte distances after emission, distances before the next emission, and fractional patch age. Includes paired early/late patch comparisons and window-bootstrap uncertainty. |
| [analyze_emissions.py](analyze_emissions.py) | Boundary placement: character/whitespace and word statistics, patch lengths, cross-model boundary overlap and rendered examples. |
| [generate.py](generate.py) | Top-k checkpoint generation after a random validation passage. |
| [probe_data.py](probe_data.py) | Shared argument parsing, checkpoint inference and immutable cache I/O; helper module, not an analysis command. |
| `__init__.py` | Package marker; no analysis runs on import. |

The two analysis scripts expose a `summarize` function for array-based use. They share
checkpoint loading, validation-window selection, deterministic inference and cache
provenance through `analysis.probe_data.probe_parser` / `probe_data`.

## Run

From the repository root, collect matched validation windows from one or more run
directories containing `config.json` and `weights.pt`:

```bash
.venv/bin/python -m analysis.analyze_patch_age --runs runs/model-a runs/model-b --windows 32 --output runs/patch-age-analysis
```

Reuse the resulting cache for emission analysis without another inference pass:

```bash
.venv/bin/python -m analysis.analyze_emissions --cache runs/patch-age-analysis/cache --output runs/emission-analysis
```

Either script can collect or reuse a cache. Collection defaults to 32 validation
windows, seed 1234 and emission threshold 0.5. Optional `--checkpoints`,
`--model-keys` and `--labels` select checkpoints and display names. Use `--help`
for analysis-specific binning and example settings.

Fresh collection uses the saved model configuration and production inference
path. Cached analysis uses saved byte costs and boundaries and needs no GPU
inference. Cached window selection and threshold cannot be changed; collect a new
cache for those changes. The manifest records model and data provenance.

## Outputs and interpretation

Patch-age analysis writes `REPORT.md`, plots and tabular/JSON results. Emission
analysis writes `BOUNDARIES.md`, statistics, plots and boundary examples. Collection
also saves the shared arrays and `probe-manifest.json` under `cache/`. Keep these
artifacts in ignored `runs/`, outside Git.

Patch age is relative to emission boundaries, not absolute window position. Byte
NLL at position j predicts that byte from j−1; emission at j first affects the
prediction at j+1. Edge/censored patches and bin definitions are documented in the
generated report. Different models choose different patches, so age-conditioned
NLL comparisons alone do not establish a causal fusion effect. Emission statistics
describe thresholded decisions, not gate confidence; word categories are ASCII
based. Empty statistics are reported as null.

## Generation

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

Use [`tmp/`](../tmp/README.md) for one-off exploratory scripts. Keep reusable probes here and generated analysis artifacts in `runs/`.
