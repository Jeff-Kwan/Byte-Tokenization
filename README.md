# Byte Tokenization

This repository studies byte-level language modelling with a hierarchical sliding-window attention (SWA) model: a fine causal attention stack reads every byte, a learned emission gate samples where to close intervals, pooled intervals feed a coarse stack, and a FiLM fusion injects coarse context back into the fine state for next-byte prediction. GDN, convolutional and hybrid models are retired; their code, tests, scripts and historical documentation live under [`archive/`](archive/README.md).

## Layout

- `model/` — [attention_hierarchy.py](model/attention_hierarchy.py) (hierarchy, blocks, fusion), [local_attention.py](model/local_attention.py) (ALiBi FlexAttention), [routed.py](model/routed.py) (REINFORCE routing), [pooling.py](model/pooling.py), [emission.py](model/emission.py), [scale_integration.py](model/scale_integration.py), [interval_attention.py](model/interval_attention.py).
- `experiments/` — [experiment.py](experiments/experiment.py) (train/evaluate), [backbone_graph.py](experiments/backbone_graph.py) (attention stage replay), [microbatch.py](experiments/microbatch.py), profiling entry points and launcher scripts.
- `docs/` — [METHOD.md](docs/METHOD.md), [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md), [PROBES.md](docs/PROBES.md).
- `tests/` — active tests. Retired tests are in `archive/tests/` and are not collected.
- `data/` and `runs/` are excluded from Git.

## Environment

Use the project environment, which inherits the image's CUDA PyTorch build:

```bash
/venv/main/bin/python -m venv --without-pip --system-site-packages .venv
uv pip install --python .venv/bin/python transformers==5.6.2
```

`/venv/main` alone is not sufficient: the vendored layers need transformers 5.x. Run commands from the repository root with `.venv/bin/python`.

## Data

- WikiText-103 byte streams and parquet shards under `data/wikitext-103/`; `train.bin`, `validation.bin`, `test.bin`.
- PG19 byte streams and per-split book offsets under `data/pg19/bytes/`; training uses `--within-book --drop-book-tails`.

Both directories are excluded from Git.

## Model

`AttentionHierarchy` supports one scale (a plain byte model) or two scales (fine plus coarse). Defaults: width 64, two heads of 32 dimensions, ALiBi window 128, MLP ratio 4, pre-norm blocks, MLP emission gate, projected residual channel-attention pooling, FiLM fusion, and a bias-free linear byte readout. `--post-fine-layers N` adds N byte-resolution blocks after fusion, so fine compute can sit on both sides of the coarse stage. Routing uses a leave-one-out REINFORCE surrogate over future byte costs; the canonical setting is sign-aware efficiency modulation at temperature 8. For inference, `forward(tokens, 1, threshold=0.5)` emits deterministically where the gate probability reaches the threshold (a single route, without sampling or the routing loss); on a saturated gate this equals sampled decoding. [docs/METHOD.md](docs/METHOD.md) gives the equations.

## Training

```bash
.venv/bin/python -m experiments.experiment train --architecture attention --layers-per-scale 1 1 ...
.venv/bin/python -m experiments.experiment evaluate --output runs/example
```

`train` writes `config.json`, `heldout.pt`, `training.jsonl`, a rolling `weights.pt` every `--checkpoint-every` updates, and a final `evaluation.json`. `evaluate` replays the full validation split from `weights.pt`.

### Attention presets

- **WikiText**: `bash experiments/train-attention-wikitext.sh [output]` trains baseline `[2]` and hierarchy `[1,1]` on 2,048-byte windows, batch 32, eight trajectories, constant LR 1e-3, FiLM, sign-aware efficiency modulation at T=8, initial emission 0.5, discount 0.95, full validation, and stage replay. `MODEL_LAYOUT`, `SCALE_INTEGRATION`, `EFFICIENCY_NORMALIZATION`, `LR`, and `DRY_RUN` are supported.
- **PG19**: `bash experiments/train-attention-pg19.sh [output]` trains `[2]` and `[1,1]` on within-book 32,768-byte windows, batch 8, eight trajectories, initial emission 0.25, discount 0.999, sign-aware efficiency modulation at T=8, two epochs with cosine decay from LR 1e-3, full batch with stage replay, and full validation.
- **PG19 doubled depths**: `bash experiments/train-attention-pg19-deep.sh [output]` is the same configuration with baseline `[4]` and hierarchy `[2,2]`.
- **PG19 five-model queue**: `bash experiments/train-attention-pg19-queue.sh [root]` runs the two-epoch comparison under `runs/pg19-2ep/`:

| Label | Model | Learning rates |
|---|---|---|
| `baseline-4` | baseline `[4]` | uniform |
| `hier-2-2-uniform` | hierarchy `[2,2]` | uniform |
| `hier-2-2-tokenizer050` | hierarchy `[2,2]` | tokenizer group 0.5×, gate 1× |
| `hier-2-2-gate010` | hierarchy `[2,2]` | gate 0.1× |
| `hier-1-2-post1-uniform` | hierarchy `[1,2]`, one block after fusion | uniform |

  `MODELS="label ..."` selects a subset and `DRY_RUN=1` prints the commands. The PG19 presets use the same data, seed, and schedule.

### Learning-rate groups

`--gate-lr-multiplier` (default 0.1) trains emission-gate parameters at a fraction of the model rate. `--tokenizer-lr-multiplier M` instead slows the whole tokenizer group — fine embedding, fine stage, gate, pooling with its normalization, and fusion — to `M` times the coarse stage and readout rate; it includes the gate, so the gate multiplier must be 1. Uniform training is `--gate-lr-multiplier 1` without a tokenizer multiplier. Both are recorded in `config.json` and the training log (`gate_lr`, `tokenizer_lr`).

### Microbatching

`--microbatch-size N` splits a training batch into N-window chunks that keep all trajectories together and take one optimizer step per batch. Losses are weighted by chunk fraction, and accumulated gradients are cloned before the next chunk because replay buffers can overwrite gradient views. The default is the full batch; measured PG19 profiles found no speed benefit from microbatching and enough VRAM for full-batch training, including 100 % emission.

## Profiling

- `python -m experiments.profile_attention_replay --dataset pg19 --layout hierarchy --replay` measures full optimizer steps with and without stage replay.
- `bash experiments/profile-attention-pg19.sh` measures baseline and hierarchy at PG19 shapes across microbatches, sampled versus 100 % emission, and replay on/off, reporting time, VRAM, and explicit OOM. Results go to `runs/profile-attention-pg19/`.
- `python -m experiments.profile_attention_pg19 --help` exposes a single configuration.
- `python -m experiments.probe_emission_policy --run RUN` reports gate-probability confidence and compares learned, rate-matched random, threshold-0.5, all-emit and all-off policies.
- `python -m experiments.profile_attention_inference --baseline RUN --hierarchy RUN` measures prefill throughput and autoregressive generation (naive and 128-byte-bucketed), including bytes/s per model.
- `python -m experiments.analyze_emissions --run RUN` samples validation routes and reports where boundaries land — word ends/starts, inside words, after whitespace/punctuation — against a rate-matched chance control, plus patch-length statistics and a marked passage; it writes `emission-placement.json` under the run.

Measured execution choices and tradeoffs are in [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md).

## Tests

```bash
.venv/bin/python -m pytest            # fast tests, excludes compilation-heavy ones
.venv/bin/python -m pytest -m compile # FlexAttention/CUDA-graph compilation tests
```

Compiled attention tests are marked `compile` and excluded by default. `tests/conftest.py` raises dynamo's compile budget for the suite only; archived tests are not collected (`testpaths` in `pytest.ini`).

## Archive

[archive/README.md](archive/README.md) describes the retired GDN, convolutional and hybrid models, their tests and launchers, and the pre-retirement trainer. Historical documentation is under `archive/docs/`.
