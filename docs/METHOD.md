# Learning hierarchical token boundaries from byte prediction

The active model is a two-scale sliding-window attention (SWA) hierarchy over bytes. A fine causal attention stack reads every byte. After any eligible byte, an emission gate samples whether to close an interval; completed intervals are pooled into one native token for a coarse attention stack. The latest completed coarse token is fused into the fine state before a bias-free byte readout. The gate is trained only from the effect of its sampled decisions on future byte cross-entropy. GDN, convolutional and hybrid variants are retired and archived under `archive/`.

## Fine stage

The byte embedding maps 256 entries to width $d$. Each of the $n_0$ fine blocks is pre-norm:

$$
u=x+\operatorname{ALiBiAttn}(\operatorname{RMSNorm}(x)),\qquad
y=u+\operatorname{MLP}(\operatorname{RMSNorm}(u)).
$$

`ALiBiAttn` is causal sliding-window attention with window 128 and $d/\text{head\_dim}$ heads. Standard fixed ALiBi slopes are fused into compiled FlexAttention scores; QKV and output projections are bias-free. The MLP is bias-free SiLU, expanding by `--mlp-ratio` (4 by default). The local window and ALiBi encode relative positions.

## Boundaries and pooling

At every byte $t$ where the input scale received a token, sample

$$
b_t\sim\operatorname{Bernoulli}\!\left(\sigma\!\left(v^\top\operatorname{SiLU}(W\operatorname{RMSNorm}(h_t)+d)+c\right)\right).
$$

$W$ preserves width, $v$ is a scalar projection initialized to zero, and $c=\log(p_0/(1-p_0))$ for the initial emission probability $p_0$. A boundary closes the interval through the current byte; the unfinished suffix emits nothing.

Completed intervals $X=[h_{a+1},\ldots,h_b]^\top$ are pooled by projected residual channel attention. With $Y=XW_v$,

$$
\operatorname{pool}(X)=\operatorname{RMSNorm}\!\left(\operatorname{mean}_iY_i+\eta\sum_i\operatorname{softmax}_i(YW_a)_i\odot Y_i\right),
$$

where $W_a$ and $W_v$ are bias-free and the scalar $\eta$ is initialized to one.

## Coarse stage and fusion

Optional `--scale-integration co-modulation` independently RMS-normalizes coarse
and fine states and applies bias-free, standard-initialized projections:
`[u1,u2] = Wc RMSNorm(c)`, `[v1,v2] = Wf RMSNorm(h)`, each pair having the
fine/target width. Fusion is `(1+u1)*v1 + (1+v2)*u2`, with elementwise products.
Coarse projections run once per coarse token, then align to the latest completed
patch using the same causal indexing as FiLM; fine projections preserve shared
route broadcasting. Before the first emission, with empty coarse input, or under
coarse ablation, `u1=u2=0` and the output is `v1`. There is no additional skip
residual or output norm. Different coarse/fine widths and both fusion levels of
three-scale models use the same factory. FiLM and slot-Flex remain selectable.
The module supports the existing regional compile switch and enclosing captures;
verification includes native versus compiled/replayed gradients and own-gradient
AdamW transitions. Current controls and limits are in [execution/README.md](../execution/README.md).

$n_1$ blocks of the same construction consume the pooled tokens in order. FiLM fusion uses only the latest completed coarse token:

$$
\operatorname{fuse}(x)=\operatorname{RMSNorm}(x)\odot(1+\operatorname{scale})+\operatorname{shift},
\qquad(\operatorname{scale},\operatorname{shift})=W_c\operatorname{RMSNorm}(z_{\text{latest}}).
$$

Missing or ablated coarse context is exactly neutral (scale and shift are zero). The concat alternative RMS-normalizes both sides, concatenates and projects. Optional post-fusion blocks (`--post-fine-layers N`) run each route's fused byte sequence through N pre-norm attention blocks and a final RMSNorm before the readout, so fine byte-level compute can sit on both sides of the coarse stage while remaining causal.

## Readout and objective

The fused state feeds a bias-free linear projection to 256 next-byte logits; a uniform 256-way prior is charged before the first byte. Each window samples $G$ trajectories that share the fine states and gate probabilities but draw independent boundaries, so their coarse inputs, forecasts and costs differ.

The loss is byte cross-entropy plus a leave-one-out REINFORCE surrogate: for each eligible decision, the route's discounted future byte costs are centered against the other routes on the same window, detached, and multiplied by the log-probability of the sampled action. Optional sign-aware efficiency modulation (canonical, temperature 8) reweights positive and, separately, negative reward advantages by a softmax over leave-one-out count-saving Z scores, preserving each sign's mass; it replaces additive token-count penalties. There is no coarse forecast loss. At inference the same gate can emit deterministically where its probability reaches a threshold, evaluated as a single route without sampling or the routing surrogate; when the learned gate is saturated near 0/1 this coincides with sampled decoding. The alternative `mean` rule gives positive-reward weights mean one; `mass` preserves their total advantage mass. Both leave negative reward advantages unchanged. Canonical `sign-mass` favors count savings among positive rewards and higher counts among negative rewards, preserving each sign’s total absolute advantage.

Prediction costs are centered numerically by first subtracting original route zero within each window: $d_g=c_g-c_0$, then $a_g=\frac{G}{G-1}(d_g-\operatorname{mean}_h d_h)$. This is algebraically the same leave-one-out advantage and gives exactly zero for bitwise-identical per-window rewards. The previous direct subtraction of the group mean could leave a small spurious advantage for identical costs; AdamW can amplify such residual gradients. Anchor centering intentionally changes floating-point behavior for nonidentical groups too, improving accuracy for nearly equal costs. It is the corrected reference for both ordinary and optimized execution.

The optimized split may skip routing when exact deduplication proves every window's group contains one deterministic route. It still samples the full group each batch, retains connected zero gate/fine gradients for AdamW momentum and decay, and applies independently configured direct penalties. This shortcut does not infer zero reward advantage from equal actions in a generic stochastic-reward setting. Earlier grouped-RL training and gradient reports used the previous centering and may contain residual routing signal; their trajectory impact is unquantified. Saved checkpoint weights and their byte-PPL evaluations remain valid historical results.

Optional exact route deduplication samples the full group, identifies identical complete boundary masks within each window, and executes each unique route once. Costs are gathered back to the original group before computing the byte mean and routing surrogate, so sample multiplicities, leave-one-out baselines, and efficiency weights are preserved. Equality includes the final boundary; no confidence threshold or approximate matching is used.

The attention-only pooling variation (`--pooling projected-attention-only`) retains the projected values and per-channel interval softmax above, but removes the mean residual and eta mixing scalar. The existing pooled RMSNorm remains. Historical runs use projected residual attention pooling.

## Optional group-relative Monte Carlo action-value objective

Select `--rl-objective action-value` for a two-scale hierarchy (including optional post-fusion layers). The default remains `reinforce`. The gate head now predicts raw utility $u_t$, with on-policy independent samples $a_{i,t}\sim\mathrm{Bernoulli}(\sigma(u_t/\beta))$. `--policy-temperature` sets $\beta>0$ (default 1), independently of the old efficiency temperature. The zero-initialized output weights are retained; the initial bias becomes $\beta\log(p_0/(1-p_0))$, preserving the requested initial emission probability. Reported probabilities and deterministic threshold evaluation use the same temperature.

Byte costs are stored at the byte being scored. For a decision after input byte $t$, the available Monte Carlo reward is

$$R_{i,t}=-\sum_{s=t+1}^{T-1}\gamma^{s-t-1}c_{i,s},$$

where $\gamma$ is `--routing-decay` and a window contains $T$ bytes. This is the next-byte-aligned reward-to-go; the final decision is excluded because its next-byte target lies outside the window. Unlike the REINFORCE surrogate, returns are **not divided by window length**. A common route-zero cost anchor is subtracted before accumulating returns. It cancels from the conditional mean difference, reduces floating-point cancellation, and produces exactly zero relative targets for identical costs.

At each window and position, estimate $\widehat U_t=\mathrm{mean}_{i:a_{i,t}=1}R_{i,t}-\mathrm{mean}_{i:a_{i,t}=0}R_{i,t}$ only if both action subsets are nonempty. With this comparison mask $m$, minimize

$$\mathcal L_v=\frac{\sum_{b,t}m_{b,t}(u_{b,t}-\operatorname{sg}(\widehat U_{b,t}))^2}{2\sum_{b,t}m_{b,t}}.$$

A batch with no comparisons produces a connected zero loss, preserving optimizer momentum/decay semantics. Equal returns with mixed actions still regress utility toward zero. `--value-loss huber --value-huber-delta D` substitutes conventional Huber loss (quadratic $\frac12 e^2$ within $D$, linear outside); default is `mse`. The joint loss is the unchanged byte objective plus `--lambda-value` times this regression (`--lambda-route` is an alias for the same weight, default 1). Utility regression trains the head and shared fine encoder; targets and sampled actions are detached. There is no policy log-probability term, action-count reweighting, efficiency modulation, or token penalty. Incompatible efficiency options are rejected; the implicit count-advantage default becomes zero.

The full-group, exact deduplicated, and single-route NTP paths use the same value objective. Restore original sample multiplicities before conditional means. Fast NTP still differentiates only original route zero's byte loss and uses all G costs for value targets. Ordinary execution and replay share the objective and temperature logic. Sampling remains on-policy; prescribed action masks are useful for controlled tests, but this implementation adds no off-policy estimator or exploration correction.

This estimator relies on a shared fine state across the group. Three-scale middle gates have route-dependent states, so this objective currently rejects multiscale models instead of interpreting those returns as the same state's action values. Small G, near-deterministic policies, and long return horizons can yield sparse comparisons or noisy targets. These are Monte Carlo conditional action-value estimates, not paired counterfactual effects with all other decisions fixed. Changing beta changes sampling and the meaning of the learned on-policy values; it does not rescale the regression target. Existing REINFORCE-specific pressure/decomposition probes do not measure this objective.

## One-route byte gradients with full-group routing

The opt-in `--single-route-ntp` training mode samples the requested full group of G trajectories, differentiates byte NTP through original slot zero in each window, and scores the other routes under `no_grad`. The full group of detached per-byte costs supplies the selected routing objective: leave-one-out discounted advantages and optional modulation for REINFORCE, or conditional return differences for action-value regression. Shared pooling projections and mean prefixes retain gradients only through the selected route. Duplicate masks retain their original multiplicity in those statistics. Deduplication evaluates slot zero once with gradients and evaluates only the remaining distinct masks without gradients. Slot zero is an iid policy sample before deduplication, so its byte gradient has the same conditional expectation as the original G-route mean. Its segmentation variance is larger. AdamW updates and future training trajectories can consequently differ from the full-group method.

The shared fine encoder receives both selected-route NTP and full-group routing gradients. Pooling, coarse blocks, fusion, any post-fusion blocks, and the readout receive selected-route NTP gradients. Rewards have no differentiable path through the downstream predictor. Training reports `byte_loss` and `byte_costs` over all G routes for comparison with prior runs, exposes the differentiated scalar as `ntp_loss`, and returns slot-zero logits with shape B×1×T×256. Evaluation and calls under `no_grad` use the ordinary full-group path. Replay may add unused coarse slots and dummy reward rows. Their outputs are excluded from the original trajectory costs and policy statistics. The default remains full-group byte gradients.

## Soft-normalized MLP gate

`--emission-gate mlp-softnorm --gate-weight-limit 4` keeps the gate RMSNorm and first affine layer, then uses $v=\operatorname{normalize}(\operatorname{SiLU}(W_1\operatorname{RMSNorm}(h)+b_1))$ and $w_{eff}=w/\sqrt{1+\|w\|_2^2/K^2}$. The scalar logit is $w_{eff}^Tv+b_2$. Default $K=4$ is saved in the run configuration. Gradients flow through both normalizations; the raw output weights retain the usual zero initialization and initial-probability bias. This gives $|z-b_2|<K$ for finite weights, with normalized zero features handled by PyTorch's normalization epsilon. The learned bias is unbounded, so this does not impose a global probability/confidence bound. The original MLP and linear gates are unchanged.

`--emission-gate mlp-centered-softnorm` changes only the activation normalization: after SiLU, subtract the channel mean and apply L2 normalization, $v=(a-\operatorname{mean}(a))/\max(\|a-\operatorname{mean}(a)\|_2,\epsilon)$. It retains the same K=4 soft weight bound and free output bias. There are no new affine parameters. This is centered unit normalization, not a LayerNorm-only output of norm approximately sqrt(width).

`--emission-gate mlp-centered` applies the same centered unit normalization after SiLU, followed by an ordinary unbounded linear projection and learned bias. It isolates activation normalization from the soft weight cap; `gate_weight_limit` is unused for this gate.

## Three-scale attention decoder

The [1,1,2]+[1,1] model encodes bytes, emits and pools to middle tokens, encodes those tokens and emits/pools to coarse tokens, then runs two coarse blocks. Coarse context FiLM-modulates middle encoder states, followed by one middle decoder block and RMSNorm. The decoded middle context FiLM-modulates byte encoder states, followed by one byte decoder block and RMSNorm before logits. Gates act on encoder states. Both policies are aligned to raw-byte time, and the middle policy is eligible only at first-level emissions.

Fast training uses one sampled route for byte NTP and all G routes for detached RL rewards. Every route keeps the first pooling and middle encoder differentiable because the second gate depends on them. Only computation after the second gate is no-grad for reward-only routes. Deduplication requires both levels of boundary masks to match; it preserves multiplicities for both RL objectives.

## Correlated perturbation trajectories for action-value pilots

`--route-flip-probability EPS` changes training sampling for the selected routing objective. Route zero is sampled from the current Boltzmann policy. Each other route independently flips every reference bit with probability EPS; all routes share the same reference. This uses one full-group uniform draw outside replay: its first slice samples the reference and the remaining slices sample flips. EPS is a saved constant (no schedule). Native evaluation uses independent on-policy trajectories. Known masks and deterministic threshold controls override sampling.

By default every route enters the group-conditional value target. `--value-exclude-reference` removes route zero from those statistics while retaining its byte-NTP gradient. Thus group-size5 means five total trajectories: G5 value learning normally, or G4 value learning plus one byte-NTP reference with exclusion. The latter still needs mixed actions among the four perturbations. Exact deduplication restores original multiplicities before this exclusion. The intended byte-NTP estimator requires `--single-route-ntp`; ordinary full-group NTP would also differentiate the perturbed routes.

These are correlated exploration targets, not the independent on-policy estimator and not single-bit paired counterfactuals. Perturbations alter many boundaries simultaneously; conditioning on a focal action changes the distribution of the shared reference and hence other boundaries. No importance correction is introduced. A nonreference route's marginal emission probability is EPS+(1-2EPS)*p. Small EPS lowers mixed-action coverage; all-identical groups still have connected-zero value loss. Correlation/selection bias and variance must be measured empirically.

Correlated REINFORCE pilots can use the same `--route-flip-probability EPS` with `--rl-objective reinforce --route-exclude-reference --single-route-ntp`. Route zero supplies the on-policy byte-NTP gradient; only the remaining G-1 routes enter leave-one-out cost centering, log probabilities, and optional efficiency statistics. Group-size5 thus supplies G4 policy learning plus one reference. The loss retains `log Bernoulli(a;p)` with the unperturbed gate probability p; it does not differentiate the sampling reference or apply importance correction. This is an intentionally experimental, biased policy surrogate: perturbed trajectories have different marginals, share a latent reference, and their peer baselines are correlated with their actions. It is not the gradient of the actual correlated sampling distribution. Efficiency modulation, when selected, retains the existing on-policy Bernoulli variance heuristic rather than modeling the perturbation distribution. Predictive-only controls explicitly disable all efficiency/count terms. Native evaluation still samples independent on-policy routes. Multiscale correlated sampling is rejected.

For selective readout regularization, combine `--emission-gate mlp-centered`
with `--gate-output-weight-decay 0.1`. The override affects only scalar gate
readout weights and preserves their gate/tokenizer LR multiplier. Biases and
normalization parameters always have zero decay. Other weights retain the
configured AdamW decay (CLI default0.01; PG19 presets0.1). This is decay, not a
norm or confidence bound. Historical pilots decayed biases/norms too and are
not exact controls for the corrected optimizer.

### Optimizer decay groups

`make_optimizer` splits every existing LR group into decay/no-decay parameters.
Bias parameters and affine parameters of RMSNorm, LayerNorm, GroupNorm, BatchNorm
and InstanceNorm get zero decay, including gate norms/biases. Classification is
by module role, not tensor rank: ordinary vector weights and pooling mixture
parameters retain configured decay. Explicit gate-output decay applies only to
readout weights; the no-decay exclusions take precedence. Parameters appear once,
and parameters with `grad=None` remain skipped by AdamW. Model/checkpoint tensor
names are unchanged, but optimizer parameter-group layouts have changed: old
optimizer states are not directly loadable into the new grouping. Weight-only
loading/evaluation is unaffected. Existing frozen training runs retain their
original optimizer and algorithm; no running process is migrated.

A truncated diagnostic can preserve the parent run's learning-rate schedule with `--cosine-schedule-steps N`: it stops at the requested training steps while computing cosine LR against N. Omission preserves the existing full-duration schedule. The original-config centered-head PG19 pilot uses1000updates of the83818-step cosine schedule, independent G5, sign-massT4, and the original[2,4]settings; only the gate activation normalization and output-vector decay differ scientifically.

`--gate-policy-link sinh-sigmoid` optionally uses p=sigmoid(sinh(z)) for a REINFORCE gate. Raw head outputs remain z; sampling, reported probabilities, deterministic thresholding, policy log probabilities and the direct mean-p penalty all use the transformed logit sinh(z). The output weights stay zero at initialization and the bias becomes asinh(logit(p0)), preserving p0 rather than unintentionally changing exploration. Action-value regression rejects this option. An FP32 overflow guard clamps raw z to[-80,80] before sinh; probabilities already round to0/1 well before this range. This only guards overflow, and does bound surrogate log-probabilities for impossible prescribed actions at extreme raw outputs. It does not prevent saturation or exploding gradients in the active range. Default remains the original sigmoid link.

The corrected compressive variation is `--gate-policy-link asinh-sigmoid`: p=sigmoid(asinh(z)). Sampling, Bernoulli policy log probabilities, reported probabilities, deterministic controls and mean-p penalties share the link. Initial raw bias is sinh(logit(p0)), preserving p0; output weights remain zero. Asinh uses its native derivative1/sqrt(1+z²) and needs no sinh overflow guard on raw outputs. It compresses large logits, unlike the expansive sinh variation, which was stopped at the user's correction. Pilot retains independentG5,linearhead,predictiveREINFORCE+.01meanp,defaultdecay,noclip,originalPG19schedule,1000steps/50stepcheckpoints.

### Squared mean-probability penalty

`--emit-penalty-power 2` adds
`sum_level(lambda_level * mean_window(rate_window_level ** 2))`, with
`rate_window_level = sum_{g,t}(p * eligible) / max(1, sum_{g,t}(eligible))`.
Every emission scale has its own eligible denominator, window rate and lambda;
there is no pooling of decisions across scales or windows before squaring.
A window with no eligible decisions at a level contributes a connected zero to
that level's equally weighted batch mean. Original trajectory multiplicities are
preserved. For an eligible probability at level `l`, window `b`, the derivative
is `2 * lambda_l * rate_bl / (B * eligible_count_bl)`.

`--lambda-emit L` broadcasts L to all emission scales. Alternatively,
`--lambda-emit-levels L0 L1` supplies independent fine-to-coarse weights for a
three-scale hierarchy and overrides the scalar. The list must match the number
of gates and contain finite nonnegative weights. These weights are saved in
configuration; scalar-only old configs now use independent penalties per level.
For a two-scale hierarchy, the corrected squared objective is unchanged.
Neither the old cross-scale pooled penalty nor batch-global square remains an
alternative. Earlier multiscale results using the pooled reduction optimize a
different objective. Use `--emit-penalty-power 2` for this squared formulation;
the existing default power1 remains a linear eligible-weighted mean independently
at each level. No efficiency modulation or sampled-count penalty is implied.

The squared penalty is separable: microbatch means weighted by their window
counts have the same objective and gradients. The multiscale linear variant
retains its microbatch restriction because global eligible-count weighting at
each level is not generally separable. Existing G1 behavior still skips direct
penalties; this correction does not change it.

### Gate confidence excess penalty

`--lambda-gate-confidence C --gate-confidence-bound K` adds `C * mean(relu(abs(v)-K)**2)` over eligible gate positions. Here `v` is the effective policy logit (the ordinary linear score for sigmoid gates), before sigmoid. Defaults are C=0 and K=4. There is no half factor and no penalty inside the bound; outside it the derivative is `2*C*sign(v)*(abs(v)-K)` divided by the eligible count. This is a soft regularizer, not a logit clamp: logits can exceed the bound. At K=4 the corresponding sigmoid probabilities are approximately 0.018 and 0.982. It composes with the existing emission-rate penalty and is included in result replay.

### Default inference emission policy

Inference and validation now use deterministic emission at p>=0.5 (including
ties). Training continues to sample Bernoulli trajectories. Both two-scale and
multiscale model.forward resolve their default threshold="auto" from model.training:
None for training, 0.5 for eval. Explicit threshold=None requests stochastic
sampling; prescribed action masks retain precedence at each scale.

The experiment CLI exposes --stochastic-evaluation for explicit sampled validation
(including validation during training). Without the flag, evaluating old run
configs also uses threshold 0.5. New evaluation reports record emission_policy;
existing reports are preserved until explicitly reevaluated. Historical reports
without this field predate the default change and generally used sampling.
Diagnostic probes that supply explicit masks retain their requested policies.

Full PG19 validation controls on six existing linear-gate models are recorded in
runs/pg19-deterministic-validation/FINDINGS.md (artifacts outside Git). Thresholding
changed saturated rate-only PPL by less than 0.001%; confidence-regularized K=4
models improved 3.996476->3.941070 ([2,4]) and 4.096822->4.019681 ([1,4]+[1]).
These are inference-policy changes at fixed weights, not training improvements.

### Variable-width byte baseline

`--layers-per-scale 4 --layer-widths 32 64 64 32 --width 64 --head-dim 32
--attention-window 512` builds a single-scale, four-block byte baseline. The
shared head count is width/head_dim=2; actual head dimensions are 16/32/32/16.
The byte embedding has 32 channels. Width changes insert RMSNorm(eps=1e-5)
followed by a bias-free linear projection (32->64 after block 1; 64->32 after
block 3). Equal-width neighboring blocks have no extra projection. Each block
retains its usual pre-norm attention and 4x SiLU MLP residual branches. A final
32-channel RMSNorm and bias-free 32->256 readout produce byte logits. Embedding
and readout weights are untied, matching existing baselines. Every layer sees
the complete byte sequence; no emission gates, pooling, or scale fusion exist.

Variable-width layouts require one baseline depth matching the width list and
no post-fusion layers. Checkpoint/model names include the width list to avoid
colliding with homogeneous [4] baselines. Training/validation and byte NTP reuse
the existing baseline implementation. This configuration has been implemented
for profiling only; no full training run has been launched.

### Unequal-width [1,2]+[1] hierarchy

Architecture flags: `--layers-per-scale 1 2 --post-fine-layers 1 --width 32
--head-dim 16 --coarse-width 64 --attention-window 512 --scale-integration concat`.
There is one width-32 byte encoder, two width-64 coarse SWA blocks, and one
width-32 byte decoder. Every block has two heads and window 512, matching the
32/64/64/32 baseline. Embedding/readout use 32 channels. There is one gate on
the fine encoder; there are no separate baseline channel-transition layers.

Projected mean+attention pooling absorbs expansion: its value projection maps
32->64, interval mean and channel attention operate on those 64-channel values,
and the existing pooled RMSNorm has 64 channels. The attention-only projected
pool also supports this shape. Nonprojected pooling methods are rejected for
unequal widths rather than silently adding an unspecified projection.

Fusion uses independent RMSNorm32(fine) and RMSNorm64(coarse), causal alignment
of the latest completed coarse token, concatenation to 96 channels, and a
bias-free Linear96->32. The result goes through the final width-32 SWA block,
RMSNorm32 and bias-free 32->256 byte readout. Missing coarse context contributes
zeros after normalization/alignment. Scale-independent normalization is retained
at both sides of fusion. Existing homogeneous hierarchies still default to FiLM;
the new unequal-width layout defaults to concat unless explicitly overridden.

The existing REINFORCE/action-value objectives, gate choices and penalties remain
selectable independently. Fast single-route NTP and full-group RL reuse existing
routing/deduplication code; channel width is independent of trajectory count.
Zero-emission paths construct empty coarse states at the coarse width. Checkpoint
names include fine/coarse widths. No training run has been launched for this layout.

### Prepared attention-only G5 objective protocol

The new unequal-width [1,2]+[1] protocol uses attention-only projected pooling,
linear sigmoid gate, and independent G5 sampling. Its loss is single-route byte
NTP + group-relative predictive REINFORCE (discount0.999) +0.5*mean(p)^2
+0.5*mean(relu(abs(logit)-4)^2). There is no efficiency/count modulation or mean
pooling residual. The PG19 short protocol applies (B16/T16384, one epoch,
LR0.001->0.0001 cosine, decay0.1). This is a historical narrow-model preset in `configs/pg19-hierarchy-attnonly.json`,
not the current128D protocol. Readiness reports are in the documentation archive;
current settings are described in [PG19_PROTOCOL.md](PG19_PROTOCOL.md).

## hg38 data contract

The hg38 preparation uses the unmodified, pinned HyenaDNA `HG38` data module,
`HG38Dataset`, `FastaInterval` and `CharacterTokenizer`. Its BED assignments
remain `train`/`valid`/`test`; its vocabulary has 12 IDs, with A/C/G/T/N at
7/8/9/10/11, left padding at 4, and EOS at 1. With official `max_length=1024`,
the tokenizer includes EOS in 1,024 IDs and the dataset returns 1,023-position
input/target pairs by shifting once. Consumers must use those supplied targets.
N replacement, reverse-complement augmentation and interval padding are off.
An execution adapter reopens the upstream FASTA in each loader worker, avoiding
shared file-position races after fork without changing sequence semantics.
The source pipeline records ordinary cross-entropy, perplexity, token count and
`test/loss` minimization. That upstream monitor is provenance; project model
selection must use the validation split. Exact configuration, input checksums,
reproduction commands and verified results are in `docs/HG38_DATA_PLAN.md`.

### Deterministic NTP route with stochastic RL4

`--deterministic-ntp-route --single-route-ntp --route-exclude-reference` uses
route0 boundaries `p>=0.5` for differentiable byte NTP. Routes1–4 are independent
Bernoulli samples and are the only routes included in the group-relative
REINFORCE objective (discount0.999). The mean-probability and confidence penalties
remain unchanged. Total execution group size is5; RL group size is4. Exact route
deduplication restores costs before excluding route0 from the RL estimator.

This option initializes linear gate weights with standard `nn.Linear.reset_parameters`
and restores the bias to `logit(init_emit_prob)` (0.25 in this run), rather than
zeroing the weights.
The head is therefore capable of emitting deterministic boundaries at startup.
No correlated flip sampling is used. Inference remains threshold0.5. Explicit
boundary-mask overrides used by checks/probes take precedence over sampling.

### Compiled FiLM scale fusion experiment

`--scale-integration film` separately RMS-normalizes fine32 and coarse64 states.
The bias-free64→64 coarse projection produces32 scale offsets and32 shifts,
aligned to the latest completed emission. Fusion is
`RMSNorm(fine) * (1 + scale) + shift`, with no additional post-fusion norm.
Missing coarse context is neutral. Decoder blocks use pre-norm and the final
readout has its own norm. This experiment retains stochastic NTP/G5, the0.5
mean-probability-squared penalty and zero confidence penalty.

### Four-slot cross-attention fusion prototype

See [SLOT_FUSION.md](SLOT_FUSION.md) for causal four-slot memory, two-head and
direct single-head variants, normalization, residual and missing-context semantics.

### Short constant-LR pilots

The diagnostic protocol uses2,000 updates at constant LR1e-3, B16×16384,
weight decay0.1 and seed5678, preserving the shared training-window order.
Baseline32/64/64/32; hierarchy32/64/32 with concat,1+s FiLM or two-head slot-flex.
Stochastic NTP / G5 RL,0.5*mean(p)^2, discount0.999. Confidence penalty is now
zero by default; explicit nonzero variants remain available. Optional
`--loss-tail-steps 200` records mean byte NTP over the final200 actual updates;
it does not change optimizer gradients or normal logging/checkpoint cadence.

### Global-attention feasibility prototype

[the global-attention investigation](../archive/docs/2026-12-02-cleanup/GLOBAL_ATTENTION.md) describes the causal global SDPA
mixer, no-position/RoPE versus ALiBi-preserving global Flex controls, and the
coarse-only integration contract. Current SWA training defaults are unchanged.

### Coarse-index RoPE with global attention

`--coarse-mixer global-rope` replaces coarse-stage SWA with causal global Flash
SDPA. Q and K are rotated using coarse indices0,1,2,..., base10000, at every
coarse layer; V is unchanged. Positions reset per training window/trajectory,
without normalization by eventual sequence length or byte offsets. Fine and
post-fusion layers retain their existing mixers. Causal right padding cannot
affect preceding valid outputs. The option is saved/reloaded with the model;
old configurations default to SWA. See [the global-attention investigation](../archive/docs/2026-12-02-cleanup/GLOBAL_ATTENTION.md)
for historical overhead measurements; current compilation and replay contracts
are in [execution/README.md](../execution/README.md).

### Pure byte NTP with a pretrained tokenizer

The FiLM diagnostic launcher `experiments/train-pg19-hierarchy-film-ntp-only-1epoch.sh`
uses the matched one-epoch PG19 protocol, with G1 stochastic routing and all
routing/emission/confidence losses disabled. It initializes embedding, first
fine stage, first gate, attention pooling and its output RMSNorm from the trained
G5 checkpoint. Coarse stages, FiLM, post-fusion decoder/norm and byte readout
remain seeded random initialization; optimizer state is fresh. A source hash and
loaded tensor keys are recorded in `initialization.json`. Initialization is only
applied at training startup, not when loading the resulting trained checkpoint.

The gate head is frozen because discrete NTP sampling supplies no gate gradient;
this also prevents incidental zero-gradient materialization from applying AdamW
decay to it. Fine encoder and pooling remain trainable, so emissions may change
as encoder features evolve. There are no additional reward forwards. The G1
path retains encoder/selected/loss replay but disables reward and RL replay.
Inference remains threshold0.5. This is a training-split warm start, not a held-out
fit or a continuation of the old optimizer/LR schedule.

### Updated three-scale preparation

See [the three-scale preparation report](../archive/docs/2026-12-02-cleanup/MULTISCALE.md) for `[1,1,2]+[1,1]` widths32/64/128,
independent middle/top SWA or global coarse-index-RoPE mixers, conditional
raw-byte policy credit and exact prefix/joint-route deduplication. Gate1 remains
fully differentiable through first pooling and the middle encoder for all
policy trajectories; reward-only work becomes no-grad after that final gate.
Encoder-prefix dedup restores original trajectory multiplicities before credit.
The new stage-mixer, scale-width and decoder-depth choices are saved in configs.
In fast execution, prefix dedup precedes incoming pooling, so duplicate routes
share pooling, encoder and gate computation. Hidden states and logits are
restored to all trajectories before independently sampling the next gate.
Deterministic per-level regions replay these computations; sampling, routing
metadata and prefix selection remain outside capture. Outgoing shared pool
preparation is separate so unused projections preserve `grad=None`. The separate
stage-only replay backend is retired. These execution changes preserve the
objective and checkpoint parameter names.

## Mean-query NoPE attention pooling

`mean-query-attention` replaces channel-wise pooling with MHA within each
completed patch. The raw patch mean is RMS-normalized then projected to Q;
byte states are independently RMS-normalized then projected to K and V. Q/K/V
use the fine width and fine encoder head count, with the usual inverse-square-root
head-dimension scaling and softmax over patch bytes. There is no positional
encoding, dropout or mean residual. Concatenated head outputs project directly
to the coarse width; the existing pooled-state RMSNorm remains before the coarse
backbone. Empty padded patches produce zero output; the unfinished suffix is
excluded. The output is cast to FP32 before the existing pooled RMSNorm,
preserving coarse residual precision; Q/K/V/output projections still use
standard autocast. At 100% emission every patch contains one byte.

Shared K/V and raw-mean prefix sums prepare once across all trajectories.
The implementation uses segmented gather/reduction with native autograd and
compilation, algebraically matching patch-local SDPA. It avoids both a dense
patch-by-byte attention matrix and padding every patch to a common maximum
length. This is cross-attention arithmetic, not a call to the FlashAttention
kernel. CPU explicit-SDPA output/gradient/AdamW controls, GPU BF16/replay controls
and full-size warmed optimizer capacity checks guard adoption.

`mean-query-flex` is a backend alternative with identical parameters and pooling
mathematics. FlexAttention queries the interval's bytes using a block-sparse
mask made directly from interval offsets. A query block visits KV blocks between
its first and last interval offsets, then an exact per-query mask restricts it
to its own half-open interval. No positional encoding or global/causal attention
mask is added. Repeated offsets and fully empty query blocks are valid; padded
outputs remain zero. Query bounds derive from tensor shapes, avoiding a captured
Python sequence-length constant. CPU execution uses the segmented reference.

The optimized Flex backend gathers raw prefix sums directly at interval endpoints
for the selected input rows, then compiles interval mean, query RMSNorm and query
projection together. This preserves gradient accumulation when input rows repeat.
No-grad reward forwards omit the transposed block map used only by backward.
Block-mask and kernel tile dimensions are configured together; backward subtiles
satisfy both sparse-block divisibility and the kernel's internal divisibility
constraints. Fully masked query rows remain permitted; no safe-row assumption is
made. KV-index capacity still covers the full input, including a single long patch.

## Expanded global middle:128→256→128

Prepared configs `pg19-baseline-128-256-128.json` and
`pg19-hierarchy-128-256-128.json` keep four blocks and four heads throughout.
Both use SWA512/ALiBi outside and causal Flash MHA with index RoPE in the middle.
The baseline is128/256/256/128, with RMSNorm and bias-free linear projections
at channel changes; `layer_mixers` selects each block's mixer and is serialized.
The hierarchy is `[1,2]+[1]`:128-wide fine encoder/decoder and256-wide coarse
blocks. Flex mean-query pooling projects128→256; separately pre-normalized
1+scale FiLM projects coarse256→two128-wide modulation vectors. Coarse RoPE
uses emitted-token indices; baseline middle RoPE uses byte indices. Fine and
coarse head dimensions are32 and64 respectively. Final RMSNorm/readout uses128.
Hierarchy keeps G3, single-route NTP, deduplication and the existing objectives.
These are prepared variants, not launched training or new performance claims.

The six-model PG19 width queue orders128 baseline/hierarchy,256 baseline/hierarchy,
then128→256→128 baseline/hierarchy. All use B16×16384, one epoch, seed5678,
cosine LR0.001→0.0001 and AdamW decay0.1. Baselines use whole-step replay and
one NTP route; hierarchies use G3, fast single-route NTP, Flex pooling, FiLM,
0.5*mean(p)^2 and no confidence/efficiency modulation. Logs are every200 steps
plus first/final; rolling checkpoints every1000. Validation is full/deterministic.
`experiments/pg19_queue.py` runs each model in a separate worker, saves its return
status and continues after training/validation failures. Each hierarchy first
runs the existing warmed60% advisory capacity check at its exact batch/context/G;
OOM warnings do not block training, while correctness failures skip that model.
Launch manifests, configs, frozen source hashes and per-model logs live under
ignored `runs/pg19-16k/width-queue-*/`; later workspace edits do not change queued
code. The queue is a fresh-run launcher, not a checkpoint-resume mechanism.


## Sampled emission compute ceiling

Current hierarchy presets use `emission_ceiling=0.5`. For each window and gate,
compare each trajectory's mean sampled action over eligible positions with the
ceiling. If any trajectory exceeds it, reject that window's whole group from
remaining prediction/coarse computation and policy learning. Keep its independent
per-scale probability-squared penalty. Other batch windows remain active. At a
later gate, the preceding encoder work has necessarily already happened; reject
before subsequent pooling/decoding. Whole-group rejection keeps original G and
peer membership for accepted windows.

Prediction/RL terms retain the original batch denominator, rather than increasing
accepted windows' weight. Rejected windows receive no prediction or confidence
penalty gradients; their emission-probability penalty remains. For a first-gate
rejection, later gates have no eligible decisions. All-rejected batches still
backpropagate the direct probability penalty. Gate reports retain actual sampled
masks; predictive NLL reports only executed windows and is null when none execute.
Logged metrics include rejected-window counts and prediction bytes.

This is a practical computational ceiling. Recommend a threshold above the normal
compression operating point. Tune `--emission-ceiling X` or disable with `none`;
disabling permits dense outliers to exhaust VRAM. It does not constrain evaluation
routing or establish a target compression rate. Omitted fields in historical
saved configs keep ceiling disabled; current CLI and hierarchy presets choose50%.

Tiled within-book training filters **all-NUL windows only** before shuffling and
epoch-size calculation. Source bytes, book boundaries, mixed-content windows and
validation remain unchanged. Baselines and hierarchies share this selection;
`training_filter.json` lists excluded offsets. Partial corruption is retained.
