# Configurations

Saved input presets. Load with `experiments.tools.config.load_config`; a run's
saved `config.json` contains its resolved settings.
Hierarchy training defaults to G2 with route deduplication off; baselines use G1.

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
| `pg19-comparison-256d-*.json`, `pg19-comparison-128-256-128-*.json` | Ten-run baseline/fusion comparison presets |
| `hg38-hyenadna.json` | Pinned upstream hg38 source/data provenance and preparation settings |

[Training and queue usage](../experiments/README.md) ·
[Replay-cost preparation](../diagnostics/README.md)

Keep configuration drafts in `tmp/`, datasets in `data/`, and run artifacts in `runs/`.
