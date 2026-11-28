# Byte Tokenization

This repository is a starting point for studying byte tokenization with Gated DeltaNet sequence layers.

Local model code lives in `model/`, training and profiling scripts in `experiments/`, and tests in `tests/`. Run the commands below from the repository root.

## WikiText-103

The local corpus lives under `data/wikitext-103/` and is excluded from Git. The `parquet/raw-v1/` directory contains two training shards and one shard each for validation and test. The `bytes/` directory contains the corresponding byte streams. Read a slice without loading the full split into RAM with `numpy.memmap("data/wikitext-103/bytes/train.bin", dtype="uint8", mode="r")[:1024]`.

## Upstream Gated DeltaNet

Each entry in `layers_per_scale` gives the number of upstream `GatedDeltaNetModel` blocks at one scale, starting with bytes. Every block includes the gated delta mixer, SwiGLU MLP, and their residual connections. A list of length $L$ creates $L-1$ emission gates. With one entry, the upstream backbone’s final RMSNorm feeds the bias-free byte projection directly. [Pinned upstream source](https://github.com/fla-org/flash-linear-attention/blob/413ad2c655ece57b94bc9ddc51fdbd43cf09d984/fla/models/gated_deltanet/modeling_gated_deltanet.py)

On this instance, use a project environment that inherits the CUDA PyTorch installation.

```bash
/venv/main/bin/python -m venv --without-pip --system-site-packages .venv
uv pip install --python .venv/bin/python transformers==5.6.2
source .venv/bin/activate
```

The model uses a 256-entry byte vocabulary. Each output predicts the next byte. To count every validation byte using independent windows, the evaluation charges the baseline a uniform first-byte prior of $\log 256$ nats per window. The same convention applies to its training loss. No byte is reserved as a start token.

## Hierarchical byte prediction

Construct a model with `HierarchicalModel([4, 2, 1], dim=128, head_dim=32)` from `model.hierarchy`. This gives four byte-level blocks, two blocks on emitted byte summaries, and one block on summaries emitted by the middle scale. The learned gates start with emission probability 0.2 per eligible input. [Method and objective](docs/METHOD.md)

Select `--emission-gate mlp` for RMSNorm, a width-preserving linear layer, SiLU, and a scalar projection followed by sigmoid. The default gate uses a single linear projection followed by sigmoid.

Each gate defaults to mean pooling. Select `--pooling channel-attention` for a separate pair of bias-free attention and value projections per gate. Each output channel weights the tokens in its interval using its own softmax. To try another method, pass `pooling_factory=MyPool` to the model constructor. The factory receives the state width. Its module takes native states and interval offsets and returns one vector per completed interval. The hierarchy applies RMSNorm to the result.

### One training update

1. Draw a batch of byte windows. Run the fine GDN backbone once per window on the observed byte embeddings. Its causal output after byte $t$ is $h_t^0$, including the backbone’s final RMSNorm. All sampled routes for that window share these fine states.
2. At each scale below the top, sample a Bernoulli boundary after each arriving native token, with probability $\sigma(w^\top h_i+b)$. Sample independently for each route, conditional on its states. A boundary closes the interval through the current token. Pool **all** native states since the previous boundary and RMS-normalize the resulting vector. An unfinished suffix emits nothing.
3. Feed the actual emitted vectors to the next causal GDN stack in order. After observing each emitted vector, a linear layer on the new coarse state forecasts the next one. Repeat the emission procedure if another scale follows. An upper decision is eligible only where its input scale received a token.
4. After byte $t$, concatenate the normalized fine state and the separately RMS-normalized latest forecast from each coarse scale. A bias-free linear projection gives 256 logits for byte $t+1$. A coarse scale contributes zeros until its first emission. All features are zero before the first byte.
5. Compute byte cross-entropy averaged over windows, routes, and bytes. At each coarse scale, compare the forecast made **at the preceding arrival** with the detached actual emitted vector using mean absolute error by default. Select `--coarse-objective cosine` to use one minus cosine similarity across channels for each pair. Average over dimensions and adjacent token pairs per route (zero for fewer than two emissions), average over windows and routes, then sum over coarse scales.
6. For each eligible gate decision at raw byte $t$ on route $g$, sum that route’s future byte cross-entropies with weights $1,\gamma,\gamma^2,\ldots$ starting at byte $t+1$ and divide by the window length. Subtract the mean corresponding suffix cost of the other routes on the same window. Add the separate token-count advantage, the route’s emitted count minus its peer mean for this gate, divided by window length times initial emission probability and weighted by 0.01. This term also applies to the final decision. Detach the combined advantage and multiply by the log probability of the sampled action (emit or continue). Sum over decisions and gates, averaging over windows and routes. This is the routing surrogate minimized by the optimizer.
7. Backpropagate the weighted sum of byte, coarse, and routing losses; take one AdamW step per model on the shared batch. With one scale, use one trajectory and compute only the weighted byte loss. A short final window is scored at its actual length and weighted as one window in its batch.

Use `--readout-pooling channel-attention` to pool normalized readout features across scales at each byte before projecting to logits. The default is concatenation.

### Running experiments

Specify each model with a separate list. For example, to compare a seven-block vanilla model with the three-scale model on the same batches:

```bash
python -m experiments.experiment train --layers-per-scale 7 --layers-per-scale 4 2 1 \
  --width 128 --head-dim 32 --output runs/seven-block-comparison
python -m experiments.experiment evaluate --output runs/seven-block-comparison
```

Set $\gamma$ with `--routing-decay` (range 0 to 1, default 1.0). It applies on the raw byte clock at every gate.

Use `--lambda-byte`, `--lambda-coarse`, and `--lambda-route` to weight the byte NTP, coarse forecast, and routing objectives respectively. The respective defaults are 1, 0, and 1. The unweighted coarse forecast error is still reported. Perplexity uses the unweighted byte NTP loss. With one scale, byte NTP is the only loss computed.

### Profiling

[Training optimizations and measured tradeoffs](docs/OPTIMIZATIONS.md)

`python -m experiments.profile_hierarchy --layers-per-scale 4 2 1` measures the forward and backward passes. `python -m experiments.profile_stacked --layers-per-scale 4 2 1` measures an optimizer step at batch size eight.

For the GDN hierarchy, standard training compiles the byte projection and cross-entropy and uses CUDA graph replay for the GDN forward and backward passes on full batches. The byte backbone has a fixed shape. Each coarse scale captures a padded sequence length the second time it appears within 32 calls. The default cache holds two lengths per scale, with a separate GPU memory pool for each. After the cache fills, a recurring length can replace one unused for the past 32 calls. Other lengths run eagerly. Gate sampling and pooling run on every batch. Partial batches and validation use the ordinary backbones.

Use `--coarse-graph-cache 1` to limit VRAM or `--coarse-graph-cache 0` to keep just byte-backbone replay. `--no-cuda-graph-backbone` disables replay at all scales by default. `--no-compile` independently disables readout compilation.

To compare compiler settings with the step profiler, pass `--compile objective` or `--compile full`. The latter wraps the entire model. `--no-fullgraph` permits graph breaks (the default). `--dynamic` forces dynamic shapes. For the whole-model comparison, `--eager-emission` explicitly excludes the gate, interval pooling, and packing from compilation.

### Full WikiText run

`experiments/train-full.sh` trains one six-layer vanilla baseline and both six-layer hierarchies (3–3 and 2–2–2) for two shuffled passes over the training stream, with eight independent windows per optimizer update and eight routes per window for the hierarchy. Windows are nonoverlapping within each epoch. The final short window participates in its batch. AdamW's learning rate decays from 0.0003 to zero along one cosine curve across both epochs.

The full run evaluates every validation byte after each epoch, including the short final window. Perplexity is computed from total negative log likelihood divided by total bytes. The first epoch's report is saved as `evaluation-epoch-1.json` and the final report as `evaluation.json`. Use `experiments/validate-full.sh` to repeat evaluation from the full run's final weights. All three models receive the same batch tensor before their separate optimizer updates. All use width 128 and four heads. Both scripts default to `runs/wikitext-gdn-block-full` and accept an alternative full-run directory as their first argument.

### Byte-resolution skip readouts

`experiments/train-residual-controls.sh` runs the two requested skip readouts on the six-layer upstream byte backbone, tapping layers 2/4/6 and 3/6 respectively. Each tap receives a separate RMSNorm, using the backbone’s final RMSNorm for layer 6. A linear head projects the concatenated taps to byte logits. The vanilla model is already included in the full comparison.

### Causal convolutional models

Use `--architecture conv --width 64 --kernel-size 5 --layers-per-scale 6 --layers-per-scale 2 2 2` with the training command to compare the six-block byte baseline and six-block U-Net. For convolutions the list specifies stage depths in execution order. Each entry before the middle ends in emission and pooling. The middle is the bottleneck, and each subsequent stage starts with causal upsampling and skip fusion. For example, `1 2 3 2 1` has two gates. Convolutional hierarchies default to the MLP gate and channel-wise attention pooling, both selectable with the existing flags.

Run `experiments/train-conv-wikitext.sh` to train both convolutional models on identical shuffled WikiText-103 windows for one epoch and evaluate the entire validation split. This preset uses 2,048-byte windows, batch size 32, and eight U-Net trajectories per window. The baseline compiles as one graph on full training batches. The U-Net uses stage replay and a compiled readout. The script accepts an optional output directory.

Learned hierarchies default to the separate token-cost advantage with `--lambda-count-advantage 0.01`. Set the weight to zero for prediction-only routing. Selecting the older broadcast penalty (`--token-count-penalty`) or a positive direct probability penalty (`--lambda-emit`) disables the default count advantage unless its weight is also explicit.

For the convolutional U-Net and hybrid model, `--count-modulated-advantage` replaces token penalties with positive reward-advantage modulation. Both reward and sampled emission counts use `--routing-decay`; a positive reward advantage is multiplied by `(LOO discounted count + 1) / (own discounted count + 1)`. Negative advantages are unchanged. Counts include the current emission and are not divided by the horizon. The policy loss retains its existing sequence-length averaging. This option disables the default additive count advantage and rejects explicitly combined emission penalties. See [the equations](docs/METHOD.md#count-modulated-positive-reward-advantage-convolutional-u-net-and-hybrid-option).

Add `--count-horizon-prior` to `--count-modulated-advantage` for the multiplier `(LOO count + 1 + p_init*H) / (own count + 1 + p_init*H)`, using the same discount for counts and the remaining horizon.

The hybrid model uses `--architecture hybrid`. Its default layouts are `4` and `0 4` GDN blocks per scale, both between two kernel-5 causal conv blocks at width 64 with two GDN heads. Each scale contributes once to the normalized concat merge. Gate defaults are projected residual attention pooling, initial probability 0.25, prediction discount 0.999, and token-cost advantage weight 0.01. Pass `--layers-per-scale` to select individual layouts. Hybrid training defaults to `--coarse-graph-cache 0` and packed coarse execution: valid tokens are processed together with upstream sequence-boundary resets, while byte-resolution GDN and convolution stages retain replay. `--no-pack-coarse` restores the padded coarse path. Explicit coarse replay selects the padded path unless packing is also explicitly requested, which is rejected. Readout compilation is independent.

Run `experiments/train-hybrid-pg19.sh` for the two-epoch PG19 comparison. It runs five separate processes sequentially: baseline `[2]` once, then `[0,2]` with prediction-only routing, horizon-prior efficiency modulation, original efficiency modulation, and direct mean-probability penalty `--lambda-emit 0.001`. The additive count-advantage weight is explicitly zero throughout; modulation uses leave-one-out count means. Each hierarchy starts from the same seed-1234 weights and sees identical shuffled batches. Trajectory sampling uses seed 1236 and validation uses seed 1237.

The preset uses width 64, two GDN heads, kernel-5 convolutional stem/decoder, projected residual attention pooling, initial emission probability 0.25, routing discount 0.999, and gate LR multiplier 0.1. It trains eight 32,768-byte windows together, with eight trajectories per hierarchy window. Each window belongs to one book. Short training book tails and the final incomplete batch are dropped, giving 41,909 updates per epoch and 83,818 per run. One cosine schedule spans both epochs at peak LR 0.0003. Full validation after each epoch includes every validation byte, including book tails. Only the latest checkpoint is retained and refreshed every 250 updates.

Byte-stage replay and compiled readout/loss are enabled; coarse GDN replay is disabled. Coarse packing aligns the total token count with one separate dummy sequence, instead of extending every route to the longest one. Mean pooling uses route-separated gather gradients; CUDA interval attention uses fused forward/backward reductions with the same channel-wise softmax equations. Each variant saves its config, console log, checkpoints and evaluation under `runs/pg19-hybrid-2layer-32k-2epoch/<variant>`. An optional first argument overrides the output root. `DRY_RUN=1 experiments/train-hybrid-pg19.sh` prints all five commands without running them or creating run directories.

`--routing-diagnostics` enables the initial validation pass and additional routing-control evaluations. Ordinary validation scores the learned model once per window.

Training writes all models’ weights to one rolling `weights.pt` after the first update, every 250 updates, and at the final update. Set `--checkpoint-every N` to change the interval. The trainer atomically replaces the file and logs the saved step. The evaluation command can load it while training is running or after an interruption.

`experiments/train-hybrid-pg19-20k.sh` runs [2] followed by [0,2] for 20,000 optimizer steps each using the same full within-book windows, seed, batch size, and trajectory count as the full-epoch preset.

Use `--gate-lr-multiplier 0.1` to train all emission-gate parameters at one tenth of the model learning rate throughout cosine decay. The default is 0.1 for GDN, convolutional and hybrid models, including optimizer-step profiling; pass `--gate-lr-multiplier 1` to restore equal learning rates. The multiplier is saved in `config.json`. Pooling, backbone and output parameters retain the main learning rate. Training logs include both rates.

### Explicit window microbatching

`--microbatch-size 4 --batch-size 8` processes two groups of four windows per optimizer update. Each window retains all configured trajectories; routing baselines never mix windows. Each chunk's loss is weighted by its fraction of the optimizer batch, and AdamW steps once after all chunks. Byte-stage replay uses the configured microbatch shape, while short remainder chunks use eager backbones. Accumulated gradients are copied into independent storage before the next chunk because CUDA replay can overwrite returned gradient buffers. Default execution remains the entire batch; no automatic memory fallback is used. The previous `--route-microbatch` path has been removed. Microbatching a direct mean-probability penalty with multiple gates is currently rejected because its variable eligibility denominator needs different aggregation; all prepared `[0,2]` runs have one gate.
