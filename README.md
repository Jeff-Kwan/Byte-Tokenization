# Byte Tokenization

This repository is a starting point for studying byte tokenization with Gated DeltaNet sequence layers.

Local model code lives in `model/`, training and profiling scripts in `experiments/`, and tests in `tests/`. Run the commands below from the repository root.

## WikiText-103

The local corpus lives under `data/wikitext-103/` and is excluded from Git. The `parquet/raw-v1/` directory contains two training shards and one shard each for validation and test. The `bytes/` directory contains the corresponding byte streams. Read a slice without loading the full split into RAM with `numpy.memmap("data/wikitext-103/bytes/train.bin", dtype="uint8", mode="r")[:1024]`.

## Upstream Gated DeltaNet

The vanilla byte baseline instantiates Flash Linear Attention’s `GatedDeltaNetForCausalLM` directly. Every hierarchy scale instantiates its `GatedDeltaNetModel` backbone. Both use the upstream block, with a residual connection around the gated delta mixer and another around the SwiGLU MLP. The hierarchy supplies the boundary policy, pooled inputs, forecasts, and multi-scale readout. [Pinned upstream source](https://github.com/fla-org/flash-linear-attention/blob/413ad2c655ece57b94bc9ddc51fdbd43cf09d984/fla/models/gated_deltanet/modeling_gated_deltanet.py)

On this instance, use a project environment that inherits the CUDA PyTorch installation.

```bash
/venv/main/bin/python -m venv --without-pip --system-site-packages .venv
uv pip install --python .venv/bin/python transformers==5.6.2
source .venv/bin/activate
```

The model uses a 256-entry byte vocabulary. Each output predicts the next byte. To count every validation byte using independent windows, the evaluation charges the baseline a uniform first-byte prior of $\log 256$ nats per window. The same convention applies to its training loss. No byte is reserved as a start token.

## Hierarchical byte prediction

The baseline stacks three Gated DeltaNet layers at byte resolution. The proposed hierarchy uses one byte-level layer and two coarse layers that update on learned boundaries. The [live method summary](docs/METHOD.md) describes the causal rollout, objectives, and parallel execution.

### Running the comparison

Use the PyTorch environment above. Train the byte baseline first and evaluate its saved weights with the following commands.

```bash
python -m experiments.experiment train --model baseline --output runs/wikitext-baseline
python -m experiments.experiment evaluate --output runs/wikitext-baseline
```

The defaults are 1,000 AdamW steps, one 8,192-byte window per step, eight routes per window, and 64-dimensional embeddings. Each GDN has two heads with 32-dimensional keys. The vendor's default value expansion of two gives each head a 32×64 recurrent memory. The hierarchy shares the fine sequence across trajectories, applies RMSNorm to each completed interval mean, and teacher-forces the coarse stack on those tokens.

To compare both models on matching windows, use `--model both` and a new output directory. For a short functional comparison, also pass `--length 64 --steps 3 --eval-windows 2` to `train` and use a fresh output directory. The default evaluation uses four seeded validation windows. In a joint run, `training.jsonl` records training perplexity, coarse L1, emission statistics, and completed-token lengths. `evaluation.json` compares both models and reports three controls for the trained hierarchy using replayed initialization boundaries, randomly shuffled boundaries with matched emission counts, and zeroed coarse predictions at the learned boundaries. It also shows example segmentations and coarse L1 before and after training on the same replayed routes.

### Hierarchy runtime

Run `python -m experiments.profile_hierarchy` to time the model at fixed weights. It uses BF16 on CUDA, one full-length warmup, and five different WikiText windows with freshly sampled boundaries.

### Full WikiText run

`experiments/train-full.sh` trains one six-layer vanilla baseline and both six-layer hierarchies (3–3 and 2–2–2) for two shuffled passes over the training stream, with eight independent windows per optimizer update and eight routes per window for the hierarchy. Windows are nonoverlapping within each epoch. The final short window participates in its batch. AdamW's learning rate decays from 0.0003 to zero along one cosine curve across both epochs.

The full run evaluates every validation byte after each epoch, including the short final window. Perplexity is computed from total negative log likelihood divided by total bytes. The first epoch's report is saved as `evaluation-epoch-1.json` and the final report as `evaluation.json`. Use `experiments/validate-full.sh` to repeat evaluation from the full run's final weights. All three models receive the same batch tensor before their separate optimizer updates. All use width 128 and four heads. Both scripts default to `runs/wikitext-gdn-block-full` and accept an alternative full-run directory as their first argument.

For a six-layer matched comparison, select `--model both --hierarchy-layout 3-3` or `--model both --hierarchy-layout 2-2-2`. Both layouts default to width 128, four heads, and a six-layer vanilla baseline. Run `python -m experiments.profile_stacked 3-3` or `python -m experiments.profile_stacked 2-2-2` to measure the corresponding hierarchy at batch size eight with AdamW.

### Byte-resolution skip readouts

`experiments/train-residual-controls.sh` runs the two requested skip readouts on the six-layer upstream byte backbone, tapping layers 2/4/6 and 3/6 respectively. Each tap receives a separate RMSNorm, using the backbone’s final RMSNorm for layer 6. A linear head projects the concatenated taps to byte logits. The vanilla model is already included in the full comparison.
