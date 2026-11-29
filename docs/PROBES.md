# Model probes

The active models are the SWA attention hierarchy; the GDN, convolutional and hybrid probes are archived with their models. Use these diagnostics to separate prediction quality, boundary placement, routing incentives, and execution cost. Most are frozen-checkpoint analyses, not training experiments. Record the checkpoint step, config, split, sampled windows, precision, seed, and actual normalization rule. Keep reports and plots under the relevant `runs/` directory.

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

**Efficiency multiplier distribution.** Compute the actual reward advantages and current-probability count variance. Report positive-subset weight quantiles, mean absolute change, advantage-weighted absolute change, and total positive mass before/after modulation. Count positions with zero, one, or multiple positive advantages. Negative advantages are unchanged by the present mechanisms. A global mean near one can hide substantial per-position changes.

**Temperature/normalization sweep.** Hold the checkpoint, losses, and sampled routes fixed; recompute multipliers for each temperature and for mean-one versus mass normalization. This isolates the shaping rule. It does not predict the emission rate or PPL after retraining. Shared helper: `model.routed.standardized_efficiency_weights`; its advantage input uses the existing **cost** sign convention, so positive reward corresponds to a negative input.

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

`python -m experiments.analyze_emissions --run RUN_DIRECTORY [--windows N]` samples validation routes and classifies each boundary by the bytes around it: word end (word byte then non-word), word start (non-word then word), inside a word, after whitespace, before whitespace, before a newline, and after punctuation. For each category it reports the observed share of emissions, the share of eligible positions (chance under uniform placement at the same rate), and the lift. It also reports patch-length statistics and a marked passage with `|` boundaries, writing `emission-placement.json` in the run directory. The chance control matters: at these emission rates most bytes sit inside words by default, so observed shares alone do not show alignment.

## Policy counterfactuals and gate confidence

`python -m experiments.probe_emission_policy --run RUN_DIRECTORY [--windows N]` reports the gate probability distribution (mean, std, quantiles, mass above 0.5/0.9 and below 0.1) and evaluates the same validation windows under: the learned sampled gate, rate-matched random boundaries (each window's mean gate probability at random positions), a deterministic 0.5 threshold, all-emit, and all-off. It writes `emission-policy-probe.json`. Threshold decisions coincide with sampled ones once the gate saturates near 0/1; the random control isolates whether placement matters beyond the emission rate, and the all-off/ablated cases measure reliance on coarse context.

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
