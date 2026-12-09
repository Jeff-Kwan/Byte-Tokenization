# Configurations

Saved input presets. Load with `experiments.tools.config.load_config`; a run's
saved `config.json` contains its resolved settings.
Hierarchy training uses compiled native variable regions with fixed-region replay,
defaults to G2 and executes every sampled route; baselines use G1.

| Files | Purpose |
| --- | --- |
| `pg19-baseline-128d.json`, `pg19-baseline-256d.json` | Constant-width global-middle baselines |
| `pg19-baseline-128-256-128.json` | Channel-expansion baseline |
| `pg19-baseline-128d-2swa.json` | Two-layer fine-only baseline ablation |
| `pg19-hierarchy-128d.json`, `pg19-hierarchy-256d.json` | Constant-width hierarchy presets |
| `pg19-hierarchy-128-256-128.json` | Channel-expansion hierarchy |
| `pg19-hierarchy-3scale-256d.json` | Three-scale 256D baseline settings for the staged single-seed study |
| `pg19-hierarchy-128d-p01.json` | 128D hierarchy with emission penalty lambda 0.1 |
| `pg19-128d-fusion-film.json` | FiLM fusion comparison preset |
| `pg19-128d-fusion-co-modulation.json` | Co-modulation fusion comparison preset |
| `pg19-128d-fusion-flex.json` | Flex fusion comparison preset |
| `pg19-128d-fusion-film-confidence.json` | FiLM with confidence penalty |
| `pg19-comparison-256d-*.json`, `pg19-comparison-128-256-128-*.json` | Comparison variants; queues reuse the shared baseline presets above |
| `pg19-256d-bilinear-confidence.json` | 256D bilinear with confidence penalty 0.1 |
| `pg19-256d-bilinear-2-4-post2.json` | 256D bilinear [2,4]+[2] |
| `pg19-baseline-256d-8.json` | Eight-layer 256D baseline with four global middle layers |

[Training and queue usage](../experiments/README.md) ·
[Runtime usage](../model/runtime/README.md)

Keep configuration drafts in `tmp/`, datasets in `data/`, and run artifacts in `runs/`.
