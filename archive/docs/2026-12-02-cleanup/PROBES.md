> Historical snapshot, archived 2026-12-02. It may describe retired code or deleted run artifacts. Current execution guidance: [execution/README.md](../../../execution/README.md).

# Model probes

The active models are the SWA attention hierarchy; the GDN, convolutional and hybrid probes are archived with their models. Use these diagnostics to separate prediction quality, boundary placement, routing incentives, and execution cost. Most are frozen-checkpoint analyses, not training experiments. Record the checkpoint step, config, split, sampled windows, precision, seed, and actual normalization rule. Keep reports and plots under the relevant `runs/` directory.

## Matched checkpoint timeline

`python -m experiments.analyze_checkpoint_timeline --run RUN` runs the matched-window behavior panel after final validation exists. It reconstructs initialization and reads each retained snapshot plus final weights explicitly, without replacing run artifacts. The current entry point targets the `[2,2]` PG19 MLP-gate configuration. It selects 32 full validation windows from distinct books and uses the same G8 NumPy uniform draws across checkpoints for three seeds, plus threshold, rate-matched random, and count-preserving shuffled masks. It runs only the fine encoder and gate; it does not score PPL or establish causal predictive usefulness.

Outputs under `checkpoint-analysis/timeline/` include the window/seed/checkpoint manifest, raw logits and sampled masks, confidence and lexical-placement summaries, adjacent-checkpoint probability/boundary changes, four contextualized passages, and a plot. Existing output directories are rejected; `--output` selects a separate destination. Whole-mask uniqueness must be interpreted alongside expected pairwise disagreeing bytes. Categories use ASCII word/space definitions, exclude boundaries without a following byte, and retain original trajectory multiplicities. Patch lengths include the last completed interval and exclude the unfinished suffix.

`python -m experiments.analyze_checkpoint_bump --run RUN` localizes the 20k uncertainty bump from those saved logits. It distinguishes UTF-8 byte-internal boundaries, repeated spaces, threshold flips, and transient uncertainty, and measures route-diversity changes under explicit probability-replacement counterfactuals. These replacements do not score PPL. UTF-8 byte locations and complete characters are reported separately; partial byte fragments can render with replacement characters even when the original text is valid UTF-8.

`python -m experiments.checkpoint_study --run RUN --stage STAGE` runs `gradients`, `compatibility`, `cross-gate`, or `interventions`. The cross-gate stage also records routing pressure by lexical/confidence stratum. Gradient comparisons use three matched B8/L32768/G8 training batches and all eight selected-route estimators, plus a separate actual split/replay control. Retained VJPs require disabling AOT donated buffers in this analysis process; this is not a training change. Compatibility and intervention panels use the reduced checkpoint sampling recorded in the run's `checkpoint-analysis/sampling.json`. Stage files support resuming completed checkpoints/cells. Original weights remain untouched.

`python -m experiments.report_checkpoint_study --run RUN` aggregates completed panels and makes plots, paired book-bootstrap intervals, and a report under `checkpoint-analysis/report/`. Counterfactual horizons include prefix, identical-route, coarse-ablation, coarse-index-shift layout, and selected fp32 controls: a bf16 tail beyond the mathematical receptive field is not evidence of semantic memory. Historical optimizer moments are unavailable, and cross-time weight swaps can fail through feature-coordinate mismatch even when boundary policies transfer well.

The optional `execution-controls` stage compares actual split/replay gradients against the stored explicit slot-zero plus shared-RL reference, including separate fine/gate/downstream parameter groups at six checkpoints. Run it before report aggregation. `FINDINGS.md` in the completed study's report directory gives the interpreted findings and caveats; `REPORT.md` and `summary.json` contain the numerical tables and full grouped summaries.

## Gate and patch behavior

| Probe | Measure | Interpretation |
|---|---|---|
| Emission trajectory | Sampled emission fraction and mean probability versus optimizer step | Distinguishes rising/falling rates from a single noisy batch. Compare matched settings on one plot. |
| Marked passage | A contextualized 256–512-byte excerpt with `|` after sampled emissions | Shows concrete boundary behavior. Use identical preceding context and explicit uniform draws across checkpoints; do not threshold probabilities. |
| Gate confidence | Probability quantiles, fractions near 0/1, Bernoulli entropy, and cross-trajectory disagreement | A moderate mean rate can still hide nearly deterministic decisions. Inspect probability distributions, not just the mean. |
| Gate parameters | Output bias and weight norms, together with actual logits | A small scalar bias does not imply weak emission preference: feature-dependent logits may dominate. |
| Patch statistics | Length distribution and byte-weighted composition of patches of length ≥2; compare with the corpus | Distinguishes word/space/punctuation preferences from merely lowering the rate. Declare category rules and handle UTF-8 byte boundaries explicitly. |

## Objective and routing signals

**Loss and gradient decomposition.** On one fixed minibatch and fixed sampled boundaries, measure each active loss term and its gradient norm on the gate, pooling, backbone, and readout separately. Report unweighted terms and their lambda-scaled contributions. Use separate gradient calculations without changing weights. Terms disabled by configuration must not be mistaken for active objectives.

**Efficiency multiplier distribution.** Compute the actual reward advantages and current-probability count variance. Report weight quantiles, mean absolute change, advantage-weighted absolute change, and mass before/after modulation for each reward sign. Count positions with zero, one, or multiple advantages of each sign. Canonical `sign-mass` modulation reweights both signs separately; `mean` and `mass` reweight only positive reward advantages. A global mean near one can hide substantial per-position changes.

**Temperature/normalization sweep.** Hold the checkpoint, losses, and sampled routes fixed; recompute multipliers for each temperature and for `mean`, `mass`, and `sign-mass` normalization. This isolates the shaping rule. It does not predict the emission rate or PPL after retraining. Shared helper: `model.routed.standardized_efficiency_weights`; its advantage input uses the existing **cost** sign convention, so positive reward corresponds to a negative input.

**Gate-bias routing pressure.** For reward advantage A, emission a, and probability p, inspect the ascent signal `A * (a - p)` before and after modulation. Split positive/negative advantages and emit/skip decisions. Positive sums favor increasing the output bias. Negative-advantage skips push upward by `|A|p`; negative-advantage emissions push downward by `|A|(1-p)`. Preserve the trainer's averaging when comparing magnitudes. This is one parameter direction, not the complete AdamW update or a causal attribution to each decision.

**Initialization versus learned checkpoint.** Reconstruct the exact seeded initialization from the saved configuration, then repeat confidence, multiplier, routing-pressure, and intervention probes. This tests whether an incentive predates learning. Compare architectures at initialization and, where checkpoints exist, matched training steps. One seed cannot establish a universal initialization bias.

## Paired causal emission interventions

Choose a decision after byte t. Replay two trajectories differing only at t: force emit versus skip. Keep every other boundary identical, and measure

\[
\Delta\ell(d)=\mathbb E[\ell^{\rm skip}_{t+d}-\ell^{\rm emit}_{t+d}],\qquad d\ge1.
\]

Positive values favor emission. Plot distance-binned effects and cumulative sums, with uncertainty resampled over independent windows or books rather than treating correlated bytes as independent observations. Check that pre-intervention losses match and include identical-route controls to measure numerical noise.

Inspect effects before/after the next shared emission and beyond the second shared emission plus the decoder's local receptive field. The first subsequent shared patch still pools a different interval; persistence immediately after it does not isolate recurrent memory. Persistent differences also need not be beneficial differences. A local benefit supports a freshness/local-processing explanation but does not by itself prove a decoder-capacity bottleneck.

The frozen hybrid entry point (`experiments.diagnose_emission_intervention`) is archived under `archive/experiments/`; it is not wired into the active SWA trainer. The marked-passage helper `boundary_example` remains in `experiments/experiment.py` and is used by `--routing-diagnostics`.

Defaults: 32 books, 16 pairs per book, 4,096-byte follow-up, at least 1,024 preceding bytes. Options: `--windows`, `--pairs`, `--horizon`, `--seed`. Uses padded causal coarse evaluation for comparable paired kernel layouts. Outputs raw paired losses, summary, and figure under `emission-interventions/`. The convolutional FiLM/concat intervention comparison was an ad hoc analysis; this command does not support it yet.

## Representation use and prediction

- **Coarse-context ablation:** compare ordinary predictions with `ablate_coarse=True` while replaying the same boundaries. Tests dependence on coarse information; it does not measure the benefit of learning without it. FiLM ablation gives normalized fine tokens with neutral scale/shift.
- **Boundary-placement controls:** replay initialization routes or shuffled learned routes while preserving counts and nesting. The trainer's `--routing-diagnostics` enables saved initialization routes and held-out controls; it must be enabled when preparing that run. Use these to distinguish placement quality from rate effects.
- **Readout weight inspection:** compare norms of fine/coarse blocks of a concat head. Norms alone do not establish contribution because feature statistics differ. For FiLM, inspect scale/shift outputs and use ablations; there are no equivalent concat blocks.
- **Generation versus ground truth:** continue a held-out prompt with frozen weights and compare the same continuation span to the data. Record sampling settings; an anecdotal continuation is not a perplexity estimate.

## Emission placement

`python -m experiments.analyze_emissions --run RUN_DIRECTORY [--windows N]` samples validation routes and classifies each boundary by the bytes around it: word end (word byte then non-word), word start (non-word then word), inside a word, after whitespace, before whitespace, before a newline, and after punctuation. For each category it reports the observed share of emissions, the share of eligible positions (chance under uniform placement at the same rate), and the lift. It also reports patch-length statistics and a marked passage with `|` boundaries, writing `emission-placement.json` in the run directory. Categories overlap: each observed share uses the number of emitted boundaries with a following byte, not the sum of category counts. The rate uses the same eligible positions; patch statistics include all completed intervals, including those ending at the final byte. Word categories use ASCII letters/digits; punctuation includes other non-whitespace bytes. Empty patch statistics are null. Non-book datasets use full contiguous validation windows. Reports generated before this denominator fix must be regenerated. The chance control matters: at these emission rates most bytes sit inside words by default, so observed shares alone do not show alignment.

## Policy counterfactuals and gate confidence

`python -m experiments.probe_emission_policy --run RUN_DIRECTORY [--windows N]` reports the gate probability distribution (mean, std, quantiles, mass above 0.5/0.9 and below 0.1) and evaluates the same validation windows under: the learned sampled gate, rate-matched random boundaries (each window's mean gate probability at random positions), a deterministic 0.5 threshold, all-emit, and all-off. It writes `emission-policy-probe.json`. Threshold decisions coincide with sampled ones once the gate saturates near 0/1; the random control isolates whether placement matters beyond the emission rate, and the all-off/ablated cases measure reliance on coarse context.

Learned and random masks use a local device generator controlled by `--seed`; learned masks are replayed explicitly through the model. Earlier versions created this generator but sampled from global RNG instead, so their local seed did not independently control masks. Training is unaffected. Leave old reports as historical artifacts; use the corrected sampling for future paired comparisons. See [Matched checkpoint timeline](#matched-checkpoint-timeline) for the reusable checkpoint-study probes and controls.

## Runtime and memory

Measure complete forward/backward/optimizer updates, separating first-use compilation/capture from warm execution. Report context, batch, trajectories, explicitly configured microbatching, precision, compiler/replay settings, emission rate, allocated/reserved VRAM, and whether graph caches are retained. Test 100% emission with warmed replay before large new training configurations. Never silently alter the requested batch configuration.

Active entry points: `experiments/profile_attention_replay.py` and `experiments/profile_attention_pg19.py` (see their `--help`). Archived: `experiments/profile_hierarchy.py`, `experiments/profile_stacked.py`. See [OPTIMIZATIONS.md](OPTIMIZATIONS.md) for established execution choices.

Primitive benchmarks of dense convolution, the depthwise conv block and the vendored GDN mixer are archived with the retired models (`archive/experiments/profile_primitives.py`). The active attention mixer is covered by `tests/test_local_attention.py`, and the PG19 profiles above measure complete attention training steps.

## Existing examples

- `runs/efficiency-monte-carlo/`: iid Bernoulli, sparse-flip, and temperature simulations; no model or prediction rewards.
- WikiText `...zsoftmax-t8-gatelr01/`: full-validation multiplier distributions, normalization comparison, temperature sweeps, and training emission plots.
- PG19 `pg19-hybrid-0-2-32k-1epoch-constant-mass-t4/` (archived hybrid model): routing-pressure snapshot and `emission-interventions/` results.
- WikiText `wikitext-swa-*`: SWA hierarchy checkpoints, emission rates, and marked passages.
- WikiText `...zsoftmax-t4-gatelr01-mass-film/diagnostics/` (archived conv model): exact initializations, gate confidence, routing pressure, and paired FiLM/concat interventions.

Only the commands identified above are reusable probe entry points. Other reports came from temporary analysis code; use their saved metadata and raw measurements when reproducing them. Keep this catalog updated as probes become reusable.

## Mean residual versus attention pooling

`python -m experiments.probe_pooling_contribution --run RUN [--windows 32]` measures the projected mean and eta-weighted channel-attention vectors on valid completed patches, excluding padding and separating single-byte/multi-byte patches. It reports average vector norms, per-patch norm ratios, cosine similarity, and the change in L2-normalized direction when removing the mean. These are descriptive vector statistics, not additive attribution percentages.

The same sampled boundaries are replayed for full pooling, attention-only (mean zeroed), and mean-only (eta zeroed), keeping all normalizations and downstream weights fixed. Saved window losses allow paired comparisons; no independence-based confidence interval is reported. Removing a branch from a coadapted checkpoint does not establish whether a model trained without that branch would improve. Reports and selected window offsets are saved as `pooling-contribution.json` under each run. The entry point currently expects within-book validation offsets and projected residual attention pooling, matching the PG19 checkpoints.

PG19 checkpoint measurements (32 matched full validation windows, seed 1234, G8; `[2,2]` completed versus `[1,2]+[1]` step 36,750): mean/eta-attention norm ratio averaged over multi-byte patches was 4.54% versus 14.92%, with mean/attention cosine 0.524 versus 0.761. Full → no-mean PPL was 4.084 → 4.093 (+0.22%) versus 4.141 → 4.286 (+3.51%). Mean-only PPL was 7.271 versus 13.042. Single-byte checks confirmed cosine ≈1 and norm ratio ≈1/eta; after normalization their mean branch mostly changes scale. These results support a small mean correction in the completed model and a larger learned dependence in the early-stopped model, not a conclusion about training without the mean branch.

## Byte-gradient variation across emission routes

`experiments.probe_byte_gradient_variance` draws three batches of full training windows using seed `run.seed + 100`, samples the configured route group from the frozen gate, and backpropagates byte NTP separately for each original route. No optimizer step occurs. Reports split parameters into fine, coarse, pooling, fusion, readout, and all-parameter vectors. The RMS Euclidean deviation from the eight-route mean is divided by that mean's norm. Cosines, distinct masks/window, per-route losses, a repeat of slot zero as a numerical control, and the difference between the averaged individual gradients and a direct full-group byte backward are also saved. The latter can differ under bf16 reduction and rounding. The measured spread describes segmentation variation at fixed data and weights, excluding variation between data batches. Run with `--initialization` for the original seeded initialization, or omit it to load the run's weights.

For the PG19 `[2,2]` reference, the first three measured batches give overall RMS ratios of 1.000% at initialization and 0.579% after training. Repeated-route controls give 0.048% and 0.550%, respectively. Average route/group-mean cosines are 0.999950 and 0.999983. The trained policy averages 2.04 distinct masks/window over these 24 windows, with some windows retaining all eight. Results are stored in `runs/profile-single-route-ntp/gradient-initial.json` and `gradient-trained.json`.

The completed PG19 fast diagnostic study is recorded under `runs/pg19-t8/hier-2-2-uniform-t8-fast-diagnostic/checkpoint-analysis/`: `report/FINDINGS.md` contains interpreted results, `sampling.json` records checkpoint selection, and `ANALYSIS_PLAN.md` preserves the original investigation protocol.

## Matched-window PG19 gate amplification

`experiments.probe_gate_amplification` compares seeded initialization and saved checkpoints using the same32 validation windows of32768 bytes (timeline manifest), bf16 forward and float32 norm/dot decomposition. It runs only the fine encoder and gate; no policy sampling or fitting. Results: `runs/gate-amplification/comparison.json`, including checkpoint/config hashes.

| Checkpoint | Fine norm | After gate RMSNorm | MLP preactivation norm | SiLU hidden norm | Output weight norm | Mean absolute logit | Confident positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original `[2,2]` |23.40|8.07|19.68|15.57|7.75|74.98|99.9941%|
| Early-stopped `[1,2]+[1]` |15.01|7.64|33.82|25.27|4.00|70.72|99.9994%|
| Fast `[2,2]` |23.35|8.17|22.44|17.61|7.30|72.83|99.9973%|

Confidence means probability below.01 or above.99. Initialization has normalized norm8, SiLU hidden norm about2.48, zero output weights and bias−1.099. Trained output biases stay between−.73 and−.71; absolute mean head dot products are74.52/70.67/72.44, so bias does not explain saturation. Input matrix Frobenius norms grow from4.67 to16.21/13.30/16.49. All three amplify normalized features inside the gate MLP. The post-fusion model has larger hidden activations and smaller final weights; it reaches similar logit magnitude through a different balance. These endpoint measurements do not establish the early trajectory of the original/post-fusion runs or isolate a causal effect of architecture: the post-fusion checkpoint was early-stopped, and training objectives differ across runs.

## K=4 soft-normalized MLP diagnostic, matched steps
The K=4 fast `[2,2]` run completed1000 updates without OOM in81.21s, followed by full validation. B8/L32768/G8, bf16, seed1234 and constantLR1e-3 match the completed linear diagnostic. Historical MLP checkpoints use the earlier execution/centering and long cosine schedule, so they are descriptive controls, not a fully isolated head-only ablation. All rows below use the same32 validation windows of32768 bytes.
| Gate | Step | Mean absolute logit | Emission probability | Bias | Positions p<.01 or p>.99 |
|---|---:|---:|---:|---:|---:|
|mlp|500|17.146|20.19%|-1.111|99.475%|
|mlp|1000|19.490|20.16%|-1.107|99.915%|
|linear|500|9.928|48.82%|-1.092|99.251%|
|linear|1000|12.417|48.86%|-1.111|99.765%|
|mlp-softnorm|500|2.512|59.07%|-0.736|0.000%|
|mlp-softnorm|1000|3.396|63.70%|-0.212|0.000%|

At step1000, softnorm raw/effective output-weight norms are7.154/3.491 and the head input norm is1.0. Fine-state norm is10.05 (MLP9.39, linear14.06). Softnorm pairwise Bernoulli disagreement is6.385%, versus0.04795% linear and0.01069% MLP. The constraint suppresses extreme saturation at these endpoints, while the bias moves toward zero and emission rises; longer-run bias escape is not ruled out. Raw results/config and checkpoint hashes: `runs/gate-amplification/mlp-linear-softnorm-matched.json`. Reproduce with `experiments.compare_gate_checkpoints`.

## Centered unit-normalized K=4 gate

Replaced post-SiLU L2 normalization with channel-mean subtraction followed by L2 normalization; no LayerNorm-only training was launched. The same1000-step fast PG19 configuration completed without OOM in78.48s and full validation finished. Matched32-window measurements:

| Step | Mean absolute logit | Emission probability | Bias | Confident positions |
|---|---:|---:|---:|---:|
|500|2.490|63.34%|-0.733|0.00%|
|1000|3.386|67.88%|-0.190|0.00%|

At1000 steps, effective weight norm3.491, head input norm1, and pairwise disagreement6.541% closely match uncentered K=4 (3.491,1,6.385%). Centering changes emission placement/rate but does not materially change saturation in this single-seed short diagnostic. Raw measurements and hashes: `runs/gate-amplification/centered-softnorm-matched.json`.

## Centered unit normalization without a weight cap

`mlp-centered` retains the same centered post-SiLU L2 normalization and replaces the soft-bounded head with an ordinary linear projection. The same1000-step diagnostic completed without OOM in83.13s and full validation finished. All measurements use the matched32 validation windows.

| Step | Mean absolute logit | Output weight norm | Bias | Emission probability | Confident positions |
|---|---:|---:|---:|---:|---:|
|500|4.039|4.388|-0.766|61.59%|35.870%|
|1000|6.539|6.761|-0.525|62.97%|99.956%|

Head input norm stays1, but the uncapped projection grows to6.76 and restores>99% confidence on99.956% of positions by step1000. Pairwise disagreement remains0.322%, versus6.541% for centered K=4 and0.01069% for the original MLP. Thus activation normalization alone does not prevent high confidence; it still yields less extreme sampling determinism than the historical MLP. Step1000 logged training byte NLL is1.90894 (centered K=4:1.95732; linear:1.88719). These losses are individual training batches, not validation or interval averages. Measurements/hashes: `runs/gate-amplification/centered-uncapped-matched.json`.

## Attention-only PG19 MLP diagnostic

Seed 5678, original MLP gate, fast [2,2], B8/L32768/G8, constant LR .001, 1000 steps. Replacing projected residual attention with projected attention-only pooling completed in 77.32 seconds; full-validation PPL 7.15434 and emission rate 29.89%. On the same 16 validation windows, after-whitespace lift 3.171x and inside-word lift 0.5298x (residual-pooling control: 4.532x and .0434x). These single-seed short runs change pooling only; attention-only retains lexical alignment but changes placement and emission rate. Artifacts: `runs/pg19-t8/hier-2-2-mlp-attention-only-seed5678-fast-1000/`.

## Post-fusion attention-only diagnostic

Seed 5678, [1,2]+[1], original MLP gate and attention-only pooling, otherwise matching the preceding 1000-step PG19 diagnostic. Training completed in 103.24 seconds without OOM. Full-validation PPL 6.91816 and emission rate 44.55% versus 7.15434 and 29.89% for [2,2]. Same 16-window boundary probe: after-space lift 2.1975x, inside-word lift 0.7709x. Architecture changes seeded RNG consumption, so this is not a shared-weight controlled comparison; higher emission also changes compute. Artifacts: `runs/pg19-t8/hier-1-2-post1-mlp-attention-only-seed5678-fast-1000/`.

## PG19 group-size and efficiency-temperature diagnostic

Default [2,2], original MLP gate, projected mean-plus-attention pooling, B8/L32768, seed 5678, fast single-route NTP with deduplication, constant LR .001, 1000 steps. Full-validation endpoints; runtime is logged training elapsed time including startup, excluding validation. Single-seed results do not distinguish stable regimes from seed-dependent early optimization.

| G | T | Validation PPL | Emission rate | Training seconds |
|---|---|---|---|---|
| 5 | 1 | 8.2810 | 0.253% | 44.54 |
| 5 | 2 | 8.2343 | 0.421% | 47.10 |
| 5 | 4 | 7.6882 | 19.106% | 61.45 |
| 5 | 8 | 6.3692 | 48.575% | 62.74 |
| 8 | 4 | 7.8233 | 19.270% | 72.94 |
| 8 | 8 | 7.6633 | 20.146% | 76.39 |
## Six-layer hierarchy boundary comparison

`experiments.compare_emission_boundaries` measures all hierarchy gates on the same 16 full within-book validation windows (seed1234, L32768, G5). Completed checkpoints for [2,4], [2,2]+[2], [1,3]+[2] and the last saved early-stopped multiscale checkpoint are compared. Reports contain checkpoint hashes, selected offsets, raw-byte rates, eligible-parent rates, category shares/lifts, completed-patch byte histograms, and marked text; figure/report are in `runs/pg19-six-layer-boundaries/`. Categories overlap and use ASCII word/whitespace definitions. Lifts use uniform raw-byte placement as chance, including the second gate; that gate is constrained to first-gate boundaries, so its lift does not isolate additional lexical preference beyond its parent policy. Patch lengths exclude unfinished suffixes, which matters especially for sparse gates. Probe-subset rates differ from full validation; the multiscale checkpoint is early-stopped, not a matched-duration comparison.
