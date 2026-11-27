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

Each gate uses its own `MeanPool` from `model/pooling.py`. To try another method, pass `pooling_factory=MyPool` to the model constructor. The factory receives the state width. Its module takes native states and interval offsets and returns one vector per completed interval. The hierarchy applies RMSNorm to the result.

### Running experiments

Specify each model with a separate list. For example, to compare a seven-block vanilla model with the three-scale model on the same batches:

```bash
python -m experiments.experiment train --layers-per-scale 7 --layers-per-scale 4 2 1 \
  --width 128 --head-dim 32 --output runs/seven-block-comparison
python -m experiments.experiment evaluate --output runs/seven-block-comparison
```

Use `--lambda-byte`, `--lambda-coarse`, and `--lambda-route` to weight the byte NTP, coarse forecast, and routing objectives respectively. Each defaults to 1. Perplexity uses the unweighted byte NTP loss. With one scale, byte NTP is the only loss computed.

### Profiling

`python -m experiments.profile_hierarchy --layers-per-scale 4 2 1` measures the forward and backward passes. `python -m experiments.profile_stacked --layers-per-scale 4 2 1` measures an optimizer step at batch size eight.

### Full WikiText run

`experiments/train-full.sh` trains one six-layer vanilla baseline and both six-layer hierarchies (3–3 and 2–2–2) for two shuffled passes over the training stream, with eight independent windows per optimizer update and eight routes per window for the hierarchy. Windows are nonoverlapping within each epoch. The final short window participates in its batch. AdamW's learning rate decays from 0.0003 to zero along one cosine curve across both epochs.

The full run evaluates every validation byte after each epoch, including the short final window. Perplexity is computed from total negative log likelihood divided by total bytes. The first epoch's report is saved as `evaluation-epoch-1.json` and the final report as `evaluation.json`. Use `experiments/validate-full.sh` to repeat evaluation from the full run's final weights. All three models receive the same batch tensor before their separate optimizer updates. All use width 128 and four heads. Both scripts default to `runs/wikitext-gdn-block-full` and accept an alternative full-run directory as their first argument.

### Byte-resolution skip readouts

`experiments/train-residual-controls.sh` runs the two requested skip readouts on the six-layer upstream byte backbone, tapping layers 2/4/6 and 3/6 respectively. Each tap receives a separate RMSNorm, using the backbone’s final RMSNorm for layer 6. A linear head projects the concatenated taps to byte logits. The vanilla model is already included in the full comparison.
