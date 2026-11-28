# Byte Tokenization

This repository studies byte tokenization with a sliding-window attention (SWA) hierarchy. GDN, convolutional and hybrid models are retired and archived under `archive/` (see [archive/README.md](archive/README.md)); sections below that describe them are historical.

Local model code lives in `model/`, training and profiling scripts in `experiments/`, and tests in `tests/`. Run the commands below from the repository root.

[Model probe catalog](docs/PROBES.md): boundary behavior, routing incentives, initialization checks, paired interventions, and runtime diagnostics.

## WikiText-103

The local corpus lives under `data/wikitext-103/` and is excluded from Git. The `parquet/raw-v1/` directory contains two training shards and one shard each for validation and test. The `bytes/` directory contains the corresponding byte streams. Read a slice without loading the full split into RAM with `numpy.memmap("data/wikitext-103/bytes/train.bin", dtype="uint8", mode="r")[:1024]`.

## Upstream Gated DeltaNet (archived)

Each entry in `layers_per_scale` gives the number of upstream `GatedDeltaNetModel` blocks at one scale, starting with bytes. Every block includes the gated delta mixer, SwiGLU MLP, and their residual connections. A list of length $L$ creates $L-1$ emission gates. With one entry, the upstream backbone’s final RMSNorm feeds the bias-free byte projection directly. [Pinned upstream source](https://github.com/fla-org/flash-linear-attention/blob/413ad2c655ece57b94bc9ddc51fdbd43cf09d984/fla/models/gated_deltanet/modeling_gated_deltanet.py)

On this instance, use a project environment that inherits the CUDA PyTorch installation.

```bash
/venv/main/bin/python -m venv --without-pip --system-site-packages .venv
uv pip install --python .venv/bin/python transformers==5.6.2
source .venv/bin/activate
```

The model uses a 256-entry byte vocabulary. Each output predicts the next byte. To count every validation byte using independent windows, the evaluation charges the baseline a uniform first-byte prior of $\log 256$ nats per window. The same convention applies to its training loss. No byte is reserved as a start token.

## Hierarchical byte prediction (archived)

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

`python -m experiments.profile_hierarchy --layers-per-scale 4 2 1` and `python -m experiments.profile_stacked --layers-per-scale 4 2 1` are archived. The active SWA profilers are `python -m experiments.profile_attention_replay` and `python -m experiments.profile_attention_pg19` (see the PG19 section).

For the GDN hierarchy, standard training compiles the byte projection and cross-entropy and uses CUDA graph replay for the GDN forward and backward passes on full batches. The byte backbone has a fixed shape. Each coarse scale captures a padded sequence length the second time it appears within 32 calls. The default cache holds two lengths per scale, with a separate GPU memory pool for each. After the cache fills, a recurring length can replace one unused for the past 32 calls. Other lengths run eagerly. Gate sampling and pooling run on every batch. Partial batches and validation use the ordinary backbones.

Use `--coarse-graph-cache 1` to limit VRAM or `--coarse-graph-cache 0` to keep just byte-backbone replay. `--no-cuda-graph-backbone` disables replay at all scales by default. `--no-compile` independently disables readout compilation.

To compare compiler settings with the step profiler, pass `--compile objective` or `--compile full`. The latter wraps the entire model. `--no-fullgraph` permits graph breaks (the default). `--dynamic` forces dynamic shapes. For the whole-model comparison, `--eager-emission` explicitly excludes the gate, interval pooling, and packing from compilation.

### Full WikiText run (archived)

`experiments/train-full.sh` trains one six-layer vanilla baseline and both six-layer hierarchies (3–3 and 2–2–2) for two shuffled passes over the training stream, with eight independent windows per optimizer update and eight routes per window for the hierarchy. Windows are nonoverlapping within each epoch. The final short window participates in its batch. AdamW's learning rate decays from 0.0003 to zero along one cosine curve across both epochs.

The full run evaluates every validation byte after each epoch, including the short final window. Perplexity is computed from total negative log likelihood divided by total bytes. The first epoch's report is saved as `evaluation-epoch-1.json` and the final report as `evaluation.json`. Use `experiments/validate-full.sh` to repeat evaluation from the full run's final weights. All three models receive the same batch tensor before their separate optimizer updates. All use width 128 and four heads. Both scripts default to `runs/wikitext-gdn-block-full` and accept an alternative full-run directory as their first argument.

### Byte-resolution skip readouts (archived)

`experiments/train-residual-controls.sh` runs the two requested skip readouts on the six-layer upstream byte backbone, tapping layers 2/4/6 and 3/6 respectively. Each tap receives a separate RMSNorm, using the backbone’s final RMSNorm for layer 6. A linear head projects the concatenated taps to byte logits. The vanilla model is already included in the full comparison.

### Causal convolutional models (archived)

Use `--architecture conv --width 64 --kernel-size 5 --layers-per-scale 6 --layers-per-scale 2 2 2` with the training command to compare the six-block byte baseline and six-block U-Net. For convolutions the list specifies stage depths in execution order. Each entry before the middle ends in emission and pooling. The middle is the bottleneck, and each subsequent stage starts with causal upsampling and skip fusion. For example, `1 2 3 2 1` has two gates. Convolutional hierarchies default to the MLP gate and channel-wise attention pooling, both selectable with the existing flags.

Run `experiments/train-conv-wikitext.sh` to train both convolutional models on identical shuffled WikiText-103 windows for one epoch and evaluate the entire validation split. This preset uses 2,048-byte windows, batch size 32, and eight U-Net trajectories per window. The baseline compiles as one graph on full training batches. The U-Net uses stage replay and a compiled readout. The script accepts an optional output directory.

Learned hierarchies default to the separate token-cost advantage with `--lambda-count-advantage 0.01`. Set the weight to zero for prediction-only routing. Selecting the older broadcast penalty (`--token-count-penalty`) or a positive direct probability penalty (`--lambda-emit`) disables the default count advantage unless its weight is also explicit.

For the convolutional U-Net and hybrid model, `--count-modulated-advantage` replaces token penalties with positive reward-advantage modulation. Both reward and sampled emission counts use `--routing-decay`; a positive reward advantage is multiplied by `(LOO discounted count + 1) / (own discounted count + 1)`. Negative advantages are unchanged. Counts include the current emission and are not divided by the horizon. The policy loss retains its existing sequence-length averaging. This option disables the default additive count advantage and rejects explicitly combined emission penalties. See [the equations](docs/METHOD.md#count-modulated-positive-reward-advantage-convolutional-u-net-and-hybrid-option).

Add `--count-horizon-prior` to `--count-modulated-advantage` for the multiplier `(LOO count + 1 + p_init*H) / (own count + 1 + p_init*H)`, using the same discount for counts and the remaining horizon.

Use `--count-standardized-advantage --efficiency-temperature 8` for variance-standardized efficiency modulation instead of either count ratio. It computes discounted Bernoulli variance from detached current gate probabilities, forms the LOO count-saving Z score, then uses `K * softmax(Z / temperature)` only over the K eligible trajectories with positive reward advantage at each byte. Negative advantages stay unchanged; positive-subset multipliers average to one (their advantage-weighted sum is not generally preserved). Variance uses the squared discount; zero variance gives a neutral Z score, and a singleton positive subset gets multiplier one. The option disables additive token penalties and cannot be combined with ratio modulation. See [the equations](docs/METHOD.md#variance-standardized-efficiency-modulation).

`bash experiments/train-conv-efficiency-wikitext.sh` runs the comparable one-epoch WikiText trial: convolutional U-Net `[2,2,2]`, width 64, kernel 5, projected residual attention pooling, context 2048, batch 32, eight trajectories, initial emission 0.5, routing decay 0.95, mass redistribution at temperature 4, cosine LR 3e-4, gate LR multiplier 0.1, compiled readout/loss, stage replay, seed 1234, full validation, and rolling checkpoints every 250 updates. An optional first argument selects the output directory.

Use `--efficiency-normalization mass` with standardized modulation to preserve the sum of positive advantages: the new positives are `sum(A_positive) * softmax(log(A_positive) + Z / temperature)`. Negative advantages are unchanged. The default `mean` preserves mean multiplier one. Run `EFFICIENCY_NORMALIZATION=mass bash experiments/train-conv-efficiency-wikitext.sh` for the same WikiText configuration with mass redistribution; its default output directory adds `-mass`. Set `EFFICIENCY_TEMPERATURE=4` to change the temperature; the default output directory includes the selected temperature.

Scale integration lives in `model/scale_integration.py`. For convolutional U-Nets, `--scale-integration film` replaces the normalized concat projection with `(1 + delta_scale(coarse)) * RMSNorm(fine) + shift(coarse)`. The coarse state is separately RMS-normalized, and a bias-free linear layer produces both modulation vectors at patch resolution. Missing coarse context is neutral. `SCALE_INTEGRATION=film bash experiments/train-conv-efficiency-wikitext.sh` launches the canonical mass-redistribution, temperature-4 trial; concat remains selectable for comparison. The preset now defaults to `EFFICIENCY_NORMALIZATION=mass` and `EFFICIENCY_TEMPERATURE=4`; set these explicitly to reproduce other variants. Legacy saved configurations retain their original normalization and integration when reloaded.

The hybrid model uses `--architecture hybrid`. Its default layouts are `4` and `0 4` GDN blocks per scale, both between two kernel-5 causal conv blocks at width 64 with two GDN heads. Each scale contributes once to the normalized concat merge. Gate defaults are projected residual attention pooling, initial probability 0.25, prediction discount 0.999, and token-cost advantage weight 0.01. Pass `--layers-per-scale` to select individual layouts. Hybrid training defaults to `--coarse-graph-cache 0` and packed coarse execution: valid tokens are processed together with upstream sequence-boundary resets, while byte-resolution GDN and convolution stages retain replay. `--no-pack-coarse` restores the padded coarse path. Explicit coarse replay selects the padded path unless packing is also explicitly requested, which is rejected. Readout compilation is independent.

Run `experiments/train-hybrid-pg19.sh` for the one-epoch PG19 comparison: baseline `[2]`, then `[0,2]` with horizon-prior efficiency modulation. Both use constant model LR 3e-4, gate LR multiplier 0.1, seed 1234, full validation, and a rolling checkpoint every 250 steps. The hierarchy uses microbatch size 4 with effective batch 8 and eight trajectories per window; the baseline uses batch 8 directly.

The preset uses width 64, two GDN heads, kernel-5 stem/decoder, projected residual attention pooling, initial emission probability 0.25 and routing discount 0.999. Contexts contain 32,768 bytes from one book; training drops incomplete book tails and batches, giving 41,909 updates per epoch. Byte-stage replay, compiled readout and packed coarse execution are enabled. Runs execute sequentially under `runs/pg19-hybrid-2layer-32k-1epoch-constant`; an optional first argument overrides this root. `DRY_RUN=1` prints the commands without launching.

`bash experiments/train-hybrid-pg19-mass.sh` runs the hybrid `[0,2]` alone for one PG19 epoch with constant LR 3e-4, gate LR multiplier 0.1, standardized efficiency **mass** normalization at temperature 4, initial emission 0.25, and routing discount 0.999. It retains width 64, two GDN heads, projected residual attention pooling, 32,768-byte within-book windows, batch 8 with explicit microbatch 4, eight trajectories, compiled readout, byte-stage replay, packed coarse execution, seed 1234, and full validation. Incomplete training book tails are discarded.

`--routing-diagnostics` enables the initial validation pass and additional routing-control evaluations. Ordinary validation scores the learned model once per window.

Training writes all models’ weights to one rolling `weights.pt` after the first update, every 250 updates, and at the final update. Set `--checkpoint-every N` to change the interval. The trainer atomically replaces the file and logs the saved step. The evaluation command can load it while training is running or after an interruption.

`experiments/train-hybrid-pg19-20k.sh` runs [2] followed by [0,2] for 20,000 optimizer steps each using the same full within-book windows, seed, batch size, and trajectory count as the full-epoch preset.

Use `--gate-lr-multiplier 0.1` to train all emission-gate parameters at one tenth of the model learning rate throughout cosine decay. The default is 0.1 for GDN, convolutional and hybrid models, including optimizer-step profiling; pass `--gate-lr-multiplier 1` to restore equal learning rates. The multiplier is saved in `config.json`. Pooling, backbone and output parameters retain the main learning rate. Training logs include both rates.

Use `--tokenizer-lr-multiplier 0.25` to lower the whole fine tokenizer instead: the fine embedding, first stage, emission gate, interval pooling, its normalization and the scale fusion train at a quarter of the coarse stage and readout rate. The tokenizer group includes the gate, so the option requires `--gate-lr-multiplier 1`. The multiplier is saved in `config.json` and training logs add `tokenizer_lr`. See [the learning-rate groups](docs/OPTIMIZATIONS.md#tokenizer-learning-rate-group).

### Explicit window microbatching

`--microbatch-size 4 --batch-size 8` processes two groups of four windows per optimizer update. Each window retains all configured trajectories; routing baselines never mix windows. Each chunk's loss is weighted by its fraction of the optimizer batch, and AdamW steps once after all chunks. Byte-stage replay uses the configured microbatch shape, while short remainder chunks use eager backbones. Accumulated gradients are copied into independent storage before the next chunk because CUDA replay can overwrite returned gradient buffers. Default execution remains the entire batch; no automatic memory fallback is used. The previous `--route-microbatch` path has been removed. Microbatching a direct mean-probability penalty with multiple gates is currently rejected because its variable eligibility denominator needs different aggregation; all prepared `[0,2]` runs have one gate.

### Sequence primitive benchmarks (archived)

`python -m experiments.profile_primitives` compares kernel-5 dense causal convolution, the existing depthwise conv block (native and compiled), sliding-window local attention at 32/64/128 tokens, and the actual vendored GDN mixer. Width is 64; attention and GDN use two heads. It measures forward/backward with BF16 activations at batch 32 × 2,048 and batch 8 × 32,768, with ordinary dispatch and whole-operation CUDA graph replay in separate processes. Results include allocated and reserved memory; graph pools must be included when assessing VRAM. Compilation/warm-up is separate. These are primitive measurements, not alternative full GDN models: no optimizer, embedding or language-model head is benchmarked. `model/local_attention.py` includes QKV/output projections and a causal FlexAttention mask, without an MLP or residual. Its optional position_encoding selects none (default), rope (full-head adjacent-pair rotation, base 10,000), or alibi (standard fixed per-head slopes fused into FlexAttention scores). RoPE rotations are compiled and sine/cosine tables are cached by length/device. Attention outputs and gradients are checked against a dense masked reference in `tests/test_local_attention.py`.

### Paired emission interventions (archived)

`python -m experiments.diagnose_emission_intervention --run RUN_DIRECTORY` evaluates a frozen hybrid `[0,2]` checkpoint on 32 validation books, with 16 emit/skip pairs per book. Each pair changes exactly one boundary and retains all other sampled decisions. It records next-byte loss differences for 4,096 subsequent bytes, identical-route controls, pre-intervention causal checks, and confidence intervals bootstrapped over books. Outputs are saved under the run’s `emission-interventions/` directory. The diagnostic uses padded causal coarse evaluation to keep paired physical kernel layouts comparable; it does not train or modify the checkpoint.

To compare positional encodings, use --primitive local_w128_none, local_w128_rope, or local_w128_alibi with --batch, --length and --output. These measurements include positional-encoding forward/backward work; cached position tables and mask construction are outside steady-state timing.

Positional-encoding profile (RTX 5090, width 64, two heads, window 128; warmed full forward/backward CUDA replay):

| Encoding | B32 × T2048 ms / reserved MiB | B8 × T32768 ms / reserved MiB |
|---|---:|---:|
| None | 0.206 / 300 | 0.919 / 536 |
| RoPE | 0.223 / 320 | 1.078 / 684 |
| ALiBi | 0.206 / 300 | 0.930 / 536 |

Results: runs/profile-positional. Reserved memory includes allocator/graph pools and can vary across processes. Output and input/parameter gradients match dense references for all encoding modes. This does not measure language-model quality.

Reusable ALiBi attention is available independently of the benchmark:

```python
from model import ALiBiLocalAttention

mixer = ALiBiLocalAttention(dim=64, heads=2, window=128).cuda()
y = mixer(x)  # x and y: [batch, sequence_length, dim]
```

The window includes the current token. Standard fixed ALiBi slopes are fused into compiled FlexAttention scores; QKV and output projections are included. This is a mixer: the calling architecture supplies normalization, residual connections and any feed-forward block. Before CUDA graph capture, call mixer.prepare(length, device) and warm up forward/backward. Existing training architectures are unchanged.

### Two-layer WikiText attention prototype

`model/attention_hierarchy.py` supplies `LocalAttentionBlock` and `AttentionHierarchy`. `--post-fine-layers N` adds N byte-resolution blocks after the fusion, so fine compute can sit on both sides of the coarse stage; `--layers-per-scale 1 2 --post-fine-layers 1` runs one byte block before the emission gate, two coarse blocks, then one more byte block after FiLM fusion.
Use `--architecture attention --layers-per-scale 2` for the baseline, or
`--layers-per-scale 1 1` for emission after the first block and a modular fine/coarse merge after the second. The merge defaults to FiLM; select --scale-integration concat to use norm–concat–project instead. Both shared modules in model/scale_integration.py return embedding width, followed directly by the byte output projection. Each block contains RMSNorm/ALiBi attention/residual, then RMSNorm/MLP/residual. The bias-free SiLU MLP expands 64→256→64 by default; `--mlp-ratio` controls expansion. There is no conv stem, decoder, or extra sequence layer.

WikiText launch script:
`bash experiments/train-attention-wikitext.sh [output-directory]`.
It runs baseline and hierarchy sequentially on the same shuffled WikiText batches: width 64, two 32-dimensional heads, window 128, context 2048, batch 32, eight hierarchy trajectories, one epoch, constant LR 1e-3, gate LR multiplier 0.1, full validation, and a latest-only checkpoint every 250 updates. Hierarchy: FiLM scale integration, projected residual attention pooling, initial emission 0.5, discount 0.95, temperature-4 sign-aware redistribution, no additive emission penalty or coarse prediction loss.

FlexAttention and the byte readout/loss are compiled; sampling and packing remain eager. Both attention presets enable full-stage CUDA graph replay, including the attention and MLP residual branches, with a two-shape coarse cache. Coarse lengths are rounded up to 128-token boundaries; padded suffixes never contribute to the readout. See docs/OPTIMIZATIONS.md for measured execution tradeoffs.

Set SCALE_INTEGRATION=concat when invoking the attention training script to swap the merge; the default is film. Existing conv and GDN configurations retain their defaults.

The attention preset uses constant LR. Set MODEL_LAYOUT=baseline or MODEL_LAYOUT=hierarchy to launch only that model (default both, sequentially).

Sign-aware efficiency redistribution is the canonical attention setting (both presets default to it) and remains selectable for convolutional and hybrid GDN hierarchies with `--count-standardized-advantage --efficiency-normalization sign-mass --efficiency-temperature 4`.
It independently conserves positive and negative reward-advantage masses, rewarding efficient successes more and punishing efficient failures less. The positive-only `mass` and `mean` modes remain selectable with `EFFICIENCY_NORMALIZATION`.
Both attention presets default to constant LR 1e-3 and sign-aware efficiency modulation at temperature 4.

The PG19 counterpart is `bash experiments/train-attention-pg19.sh [output-directory]`.
It uses the same attention architecture and replay defaults, with the existing PG19 data settings: coherent within-book 32,768-byte windows, batch 8, eight hierarchy trajectories, initial emission 0.25, discount 0.999, one epoch at constant LR 1e-3, and full validation. Training discards book tails; validation covers them. The hierarchy retains the explicitly selected window microbatch of four; the baseline uses batch eight directly. Both presets support `MODEL_LAYOUT`, `SCALE_INTEGRATION`, `EFFICIENCY_NORMALIZATION`, and `DRY_RUN=1`. No run is launched by preparing these scripts.

### Doubled-layer PG19 attention presets

`bash experiments/train-attention-pg19-deep.sh [output-directory]` runs the WikiText SWA architecture at PG19 scale with doubled depths: baseline `[4]` and hierarchy `[2,2]` (two fine blocks, emission, two coarse blocks, FiLM merge, then byte logits). It keeps the PG19 preset: within-book 32,768-byte windows, full batch 8, eight hierarchy trajectories (the measured full batch fits 100 % emission and is not slower than microbatching), initial emission 0.25, routing discount 0.999, sign-aware standardized efficiency at temperature 4, gate LR multiplier 0.1, two epochs with cosine decay from LR 1e-3, compiled readout/loss, full-stage replay with a two-shape coarse cache, and full validation. Override `MODEL_LAYOUT`, `LR`, `MICROBATCH`, `EFFICIENCY_NORMALIZATION`, `INIT_EMIT_PROB`, `ROUTING_DECAY`, or `REPLAY`; `DRY_RUN=1` prints the commands.

Run `bash experiments/profile-attention-pg19.sh` before launching. It drives `experiments/profile_attention_pg19.py` in fresh processes at PG19 shapes (32,768 × 8, eight routes): baseline and hierarchy, full batch versus microbatches 4/2/1, sampled versus 100 % emission, with and without replay. Each configuration reports median step time and allocated/reserved VRAM, or an explicit OOM, under `runs/profile-attention-pg19/`; the driver prints a summary table. Measurements use random tokens and therefore describe execution, not data quality.

### Five-model PG19 queue

`bash experiments/train-attention-pg19-queue.sh [output-root]` queues five two-epoch runs on the same PG19 batches under `runs/pg19-2ep/`:

| Label | Model | Learning rates |
|---|---|---|
| `baseline-4` | baseline `[4]` | uniform |
| `hier-2-2-uniform` | hierarchy `[2,2]` | uniform |
| `hier-2-2-tokenizer050` | hierarchy `[2,2]` | tokenizer group 0.5×, gate 1× |
| `hier-2-2-gate010` | hierarchy `[2,2]` | gate 0.1× |
| `hier-1-2-post1-uniform` | hierarchy `[1,2]` + one block after fusion | uniform |

All use cosine decay from 1e-3, sign-aware efficiency modulation at temperature 4, initial emission 0.25, routing discount 0.999, full batch 8 with stage replay, full validation, seed 1234, and a rolling checkpoint every 250 updates. `MODELS="label ..."` selects a subset; `DRY_RUN=1` prints the commands. No run is launched by preparing the queue.
