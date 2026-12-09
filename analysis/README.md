# Analysis and probes

Reusable checkpoint analyses. Keep one script per analysis.

| Module | Analysis |
| --- | --- |
| [analyze_patch_age.py](analyze_patch_age.py) | Per-byte NLL at integer byte distances after emission, distances before the next emission, and fractional patch age. Includes paired early/late patch comparisons and window-bootstrap uncertainty. |
| [analyze_emissions.py](analyze_emissions.py) | Boundary placement, gate confidence/entropy, character/word statistics, patch lengths, boundary overlap and examples. |
| [generate.py](generate.py) | Top-k checkpoint generation after a random validation passage. |
| [probe_data.py](probe_data.py) | Shared argument parsing, checkpoint inference and immutable cache I/O; helper module, not an analysis command. |
| `__init__.py` | Package marker; no analysis runs on import. |

## Usage

```bash
.venv/bin/python -m analysis.analyze_patch_age --runs runs/model-a runs/model-b \
  --windows 32 --output runs/patch-age
.venv/bin/python -m analysis.analyze_emissions --cache runs/patch-age/cache \
  --output runs/emissions
.venv/bin/python -m analysis.generate --run runs/model-a \
  --new-bytes 256 --output runs/generation
```

Both analysis scripts can collect or reuse the shared inference cache and expose
`summarize()` for arrays. Models and dimensions come from saved configurations.
Use `--level 0` for byte decisions or `--level 1` for middle decisions. Upper
boundaries are mapped to raw-byte timestamps; confidence excludes unavailable
decisions. A cache records one immutable level. Use `--help` for checkpoint
selection, binning and example options.

Save generated reports, plots and caches in `runs/`.
[Definitions, interpretation and generation details](../docs/reports/IMPLEMENTATION_REFERENCE.md#analysis-definitions-and-generation)
