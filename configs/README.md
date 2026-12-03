# Configurations

Saved input presets, not run results. Load training settings through
`experiments.tools.config`; a run's saved configuration is authoritative.

| Files | Purpose |
| --- | --- |
| `pg19-baseline-128d.json`, `pg19-baseline-256d.json` | Constant-width global-middle baselines |
| `pg19-baseline-128-256-128.json` | Channel-expansion baseline |
| `pg19-baseline-128d-2swa.json` | Two-layer fine-only baseline ablation |
| `pg19-hierarchy-128d.json`, `pg19-hierarchy-256d.json` | Constant-width hierarchy presets |
| `pg19-hierarchy-128-256-128.json` | Channel-expansion hierarchy |
| `pg19-hierarchy-128d-p01.json` | 128D hierarchy with emission penalty lambda 0.1 |
| `pg19-128d-fusion-film.json` | FiLM fusion comparison preset |
| `pg19-128d-fusion-co-modulation.json` | Co-modulation fusion comparison preset |
| `pg19-128d-fusion-flex.json` | Flex fusion comparison preset |
| `pg19-128d-fusion-film-confidence.json` | FiLM with confidence penalty |
| `hg38-hyenadna.json` | Pinned upstream hg38 source/data provenance and preparation settings |

Presets reproduce named settings rather than defining every future experiment's
defaults. Keep datasets, checkpoints and generated reports outside this directory.

Older saved width/mixer/per-scale aliases are translated once at load into
canonical two-scale settings. Presets and new run configs use the canonical fields;
there is one adaptive replay policy rather than a selectable historical policy.

Put disposable configuration drafts and conversion scripts in [`tmp/`](../tmp/README.md); only maintained presets belong here.
