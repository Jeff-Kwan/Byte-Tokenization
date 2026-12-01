# Byte Tokenization

This repository studies byte-level language modelling with a hierarchical sliding-window attention (SWA) model: a fine causal attention stack reads every byte, a learned emission gate samples where to close intervals, pooled intervals feed a coarse stack, and a selectable fusion injects coarse context back into the fine state for next-byte prediction. GDN, convolutional and hybrid models are retired; their code, tests, scripts and historical documentation live under [`archive/`](archive/README.md).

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
- hg38 FASTA, BED splits, pinned HyenaDNA source and preparation manifest under `data/hg38/`. Run `bash experiments/prepare-hg38.sh`; see [the hg38 reproduction protocol](docs/HG38_DATA_PLAN.md) for verification and loader access.

All data directories are excluded from Git.

## Model

`AttentionHierarchy` supports one scale (a plain byte model) or two scales (fine plus coarse). Defaults: width 64, two heads of 32 dimensions, ALiBi window 128, MLP ratio 4, pre-norm blocks, MLP emission gate, projected residual channel-attention pooling, FiLM fusion, and a bias-free linear byte readout. `--post-fine-layers N` adds N byte-resolution blocks after fusion, so fine compute can sit on both sides of the coarse stage. Routing supports group-relative REINFORCE and Monte Carlo action-value regression over future byte costs. Historical presets use efficiency modulation; the current PG19 protocol uses predictive REINFORCE with an explicit emission penalty. For inference, `forward(tokens, 1, threshold=0.5)` emits deterministically where the gate probability reaches the threshold (a single route, without sampling or the routing loss); on a saturated gate this equals sampled decoding. [docs/METHOD.md](docs/METHOD.md) gives the equations.

## Training

```bash
.venv/bin/python -m experiments.experiment train --architecture attention --layers-per-scale 1 1 ...
.venv/bin/python -m experiments.experiment evaluate --output runs/example
```

`train` writes `config.json`, `heldout.pt`, `training.jsonl`, a rolling `weights.pt` every `--checkpoint-every` updates, and a final `evaluation.json`. `evaluate` replays the full validation split from `weights.pt`.

### Current PG19 protocol

See [PG19_PROTOCOL.md](docs/PG19_PROTOCOL.md) for the B16 × 16,384 protocol,
[HG38_DATA_PLAN.md](docs/HG38_DATA_PLAN.md) for the separate data-preparation workflow,
and [METHOD.md](docs/METHOD.md) for objectives and fusion variants.

- `bash experiments/train-pg19-mixed-width-1epoch.sh [output]`: four-layer baseline, widths32/64/64/32, two heads, window512, complete-step CUDA replay.
- `bash experiments/train-pg19-hierarchy-attnonly-1epoch.sh [output]`: `[1,2]+[1]` hierarchy, widths32/64/32, attention-only pooling, concat fusion, stochastic single-route NTP and independent G5 REINFORCE, discount0.999, `0.5*mean(p)^2`, no confidence penalty or efficiency modulation.
- `bash experiments/train-pg19-hierarchy-film-1epoch.sh [output]`: the same hierarchy with normalized `1+scale` FiLM fusion.
- `bash experiments/run-pg19-pilots-2k.sh`: baseline, concat, FiLM and two-head FlexAttention fusion pilots;2,000 updates at constant LR1e-3. This command launches training.

One-epoch launchers use cosine LR1e-3→1e-4, AdamW decay0.1 and seed5678.
Logging is every200 steps plus first/final; rolling checkpoints every1,000 plus
first/final. Retained diagnostic snapshots are opt-in. `DRY_RUN=1` prints individual
launcher commands. Exact configurations live in `configs/`.

Historical WikiText and two-epoch PG19 launchers remain available for reproduction;
their settings differ from the current protocol. Before a new large hierarchy
configuration, run warmed full-emission forward/backward/optimizer capacity checks
at the requested batch and group size; see [the readiness checks](docs/PG19_HIERARCHY_READINESS.md).

### Learning-rate groups

`--gate-lr-multiplier` (default 0.1) trains emission-gate parameters at a fraction of the model rate. `--tokenizer-lr-multiplier M` instead slows the whole tokenizer group — fine embedding, fine stage, gate, pooling with its normalization, and fusion — to `M` times the coarse stage and readout rate; it includes the gate, so the gate multiplier must be 1. Uniform training is `--gate-lr-multiplier 1` without a tokenizer multiplier. Both are recorded in `config.json` and the training log (`gate_lr`, `tokenizer_lr`).

### Route deduplication

`--deduplicate-routes` executes each unique sampled boundary mask once per window. All requested trajectories are still sampled; costs are gathered back to the original group for the unchanged objective. This is optional and disabled by default. Current fast PG19 launchers enable it. Older PG19 controls intentionally kept it disabled for comparability: bf16 accumulation changes can alter optimizer updates. See [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for measured tradeoffs.

### Microbatching

`--microbatch-size N` splits a training batch into N-window chunks that keep all trajectories together and take one optimizer step per batch. Losses are weighted by chunk fraction, and accumulated gradients are cloned before the next chunk because replay buffers can overwrite gradient views. The default is the full batch; measured PG19 profiles found no speed benefit from microbatching and enough VRAM for full-batch training, including 100 % emission.

### Execution options

`--pinned-input --log-every 200 --log-details-every 0` uses two reusable asynchronous input buffers and sparse scalar logging. Validation keeps its full diagnostics. Training histograms are optional with `--log-details-every N`; enabled histograms count all original trajectories, including duplicates. These options preserve the batch, trajectory count, optimizer, and checkpoint retention.

For a deterministic single-scale model, `--cuda-graph-forward` captures the complete loss forward/backward. For the one-route-NTP hierarchy, `--optimize-routes --cuda-graph-selected` consolidates route metadata, removes identity gathers, and captures deterministic regions around the sampled policy; it requires backbone replay and `--single-route-ntp`. Sampling remains outside capture. Replay caches have bounded resident memory and support demand-based admission and safe eviction. The current bucket policy requires4 requests in32 calls with a64-call capture cooldown; see [REPLAY_POLICY.md](docs/REPLAY_POLICY.md). See [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) for verification, measured costs, and replay limitations.

The routing baseline now subtracts route-zero costs before group centering, making identical rewards exactly zero. Earlier training used a direct group mean that could introduce small artificial routing gradients. Historical weights and their measured PPL remain valid; the effect of the rounding bug on their training trajectories is unknown. Both current reference and optimized execution use the corrected baseline.

## Profiling

- `python -m experiments.profile_attention_replay --dataset pg19 --layout hierarchy --replay` measures full optimizer steps with and without stage replay.
- `bash experiments/profile-attention-pg19.sh` measures baseline and hierarchy at PG19 shapes across microbatches, sampled versus 100 % emission, and replay on/off, reporting time, VRAM, and explicit OOM. The Python profiler accepts `--post-fine-layers 1 --post-replay` to include decoder replay; `--no-post-replay` retains the original decoder path for comparison. Results go to `runs/profile-attention-pg19/`.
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

### PG19 diagnostic with one-route byte gradients

`bash experiments/train-attention-pg19-fast-diagnostic.sh` reruns the completed PG19 `[2,2]` T8 configuration with `--single-route-ntp --deduplicate-routes --cuda-graph-reward --cuda-graph-routing`. It keeps B8/L32768/G8, two epochs, cosine LR 1e-3, gate LR 1×, projected mean-plus-attention pooling, and stage replay. Slot zero supplies byte gradients; all eight sampled trajectories supply routing advantages. Training logs include full-group NLL, selected-route NTP NLL, executed routes/window, and elapsed seconds.

This requested diagnostic retains `weights-step-N.pt` at 500, 1000, 2000, 3000, 4000, and every 5000 steps, alongside the rolling `weights.pt`. Retention is opt-in through `--retain-checkpoint-steps` and `--retain-checkpoint-every`; other presets retain their existing checkpoint behavior. Snapshots contain model weights for behavior probes.

`python -m experiments.probe_byte_gradient_variance --run RUN --initialization --output REPORT` measures byte-gradient spread on training windows at initialization. Omit `--initialization` to load the run's final weights. `python -m experiments.profile_attention_pg19 --layout hierarchy --unique-routes K --deduplicate-routes --single-route-ntp --replay` measures the split on fixed synthetic masks.

The PG19 fast diagnostic also buckets coarse lengths at 4,096 and reward rows at powers of two, retains at most 16 reward replay shapes within a 16 GiB pool budget, delays coarse replay admission for 256 calls, and sets one CPU worker after seeded initialization. These execution controls address the shape variation and input overhead observed in stopped pilots. Cache demand, captures, evictions, memory, and graph reuse appear in training logs. The default output is `runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic`.
