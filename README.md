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

Each gate defaults to mean pooling. Select `--pooling channel-attention` for a separate pair of bias-free attention and value projections per gate. Each output channel weights the tokens in its interval using its own softmax. To try another method, pass `pooling_factory=MyPool` to the model constructor. The factory receives the state width. Its module takes native states and interval offsets and returns one vector per completed interval. The hierarchy applies RMSNorm to the result.

### One training update

1. Draw a batch of byte windows. Run the fine GDN backbone once per window on the observed byte embeddings. Its causal output after byte $t$ is $h_t^0$, including the backbone’s final RMSNorm. All sampled routes for that window share these fine states.
2. At each scale below the top, sample a Bernoulli boundary after each arriving native token, with probability $\sigma(w^\top h_i+b)$. Sample independently for each route, conditional on its states. A boundary closes the interval through the current token. Pool **all** native states since the previous boundary and RMS-normalize the resulting vector. An unfinished suffix emits nothing.
3. Feed the actual emitted vectors to the next causal GDN stack in order. After observing each emitted vector, a linear layer on the new coarse state forecasts the next one. Repeat the emission procedure if another scale follows. An upper decision is eligible only where its input scale received a token.
4. After byte $t$, concatenate the normalized fine state and the separately RMS-normalized latest forecast from each coarse scale. A bias-free linear projection gives 256 logits for byte $t+1$. A coarse scale contributes zeros until its first emission. All features are zero before the first byte.
5. Compute byte cross-entropy averaged over windows, routes, and bytes. At each coarse scale, compare the forecast made **at the preceding arrival** with the detached actual emitted vector using mean absolute error by default. Select `--coarse-objective cosine` to use one minus cosine similarity across channels for each pair. Average over dimensions and adjacent token pairs per route (zero for fewer than two emissions), average over windows and routes, then sum over coarse scales.
6. For each eligible gate decision at raw byte $t$ on route $g$, sum that route’s future byte cross-entropies with weights $1,\gamma,\gamma^2,\ldots$ starting at byte $t+1$ and divide by the window length. Subtract the mean corresponding suffix cost of the other routes on the same window. Detach this difference and multiply by the log probability of the sampled action (emit or continue). Sum over decisions and gates, averaging over windows and routes. This is the routing surrogate minimized by the optimizer.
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

Use `--lambda-byte`, `--lambda-coarse`, and `--lambda-route` to weight the byte NTP, coarse forecast, and routing objectives respectively. Each defaults to 1. Perplexity uses the unweighted byte NTP loss. With one scale, byte NTP is the only loss computed.

### Profiling

[Training optimizations and measured tradeoffs](docs/OPTIMIZATIONS.md)

`python -m experiments.profile_hierarchy --layers-per-scale 4 2 1` measures the forward and backward passes. `python -m experiments.profile_stacked --layers-per-scale 4 2 1` measures an optimizer step at batch size eight.

Standard training compiles the byte projection and cross-entropy and uses CUDA graph replay for the GDN forward and backward passes on full batches. The byte backbone has a fixed shape. Each coarse scale captures a padded sequence length the second time it appears within 32 calls. The default cache holds two lengths per scale, with a separate GPU memory pool for each. After the cache fills, a recurring length can replace one unused for the past 32 calls. Other lengths run eagerly. Gate sampling and pooling run on every batch. Partial batches and validation use the ordinary backbones.

Use `--coarse-graph-cache 1` to limit VRAM or `--coarse-graph-cache 0` to keep just byte-backbone replay. `--no-cuda-graph-backbone` disables replay at all scales by default. `--no-compile` independently disables readout compilation.

To compare compiler settings with the step profiler, pass `--compile objective` or `--compile full`. The latter wraps the entire model. `--no-fullgraph` permits graph breaks (the default). `--dynamic` forces dynamic shapes. For the whole-model comparison, `--eager-emission` explicitly excludes the gate, interval pooling, and packing from compilation.

### Full WikiText run

`experiments/train-full.sh` trains one six-layer vanilla baseline and both six-layer hierarchies (3–3 and 2–2–2) for two shuffled passes over the training stream, with eight independent windows per optimizer update and eight routes per window for the hierarchy. Windows are nonoverlapping within each epoch. The final short window participates in its batch. AdamW's learning rate decays from 0.0003 to zero along one cosine curve across both epochs.

The full run evaluates every validation byte after each epoch, including the short final window. Perplexity is computed from total negative log likelihood divided by total bytes. The first epoch's report is saved as `evaluation-epoch-1.json` and the final report as `evaluation.json`. Use `experiments/validate-full.sh` to repeat evaluation from the full run's final weights. All three models receive the same batch tensor before their separate optimizer updates. All use width 128 and four heads. Both scripts default to `runs/wikitext-gdn-block-full` and accept an alternative full-run directory as their first argument.

### Byte-resolution skip readouts

`experiments/train-residual-controls.sh` runs the two requested skip readouts on the six-layer upstream byte backbone, tapping layers 2/4/6 and 3/6 respectively. Each tap receives a separate RMSNorm, using the backbone’s final RMSNorm for layer 6. A linear head projects the concatenated taps to byte logits. The vanilla model is already included in the full comparison.
