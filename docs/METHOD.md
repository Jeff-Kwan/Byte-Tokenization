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

## One-route byte gradients with full-group routing

The opt-in `--single-route-ntp` training mode samples the requested full group of G trajectories, differentiates byte NTP through original slot zero in each window, and scores the other routes under `no_grad`. The full group of detached per-byte costs still supplies the leave-one-out discounted advantages and sign-mass modulation. Shared pooling projections and mean prefixes retain gradients only through the selected route. Duplicate masks retain their original multiplicity in those statistics. Deduplication evaluates slot zero once with gradients and evaluates only the remaining distinct masks without gradients. Slot zero is an iid policy sample before deduplication, so its byte gradient has the same conditional expectation as the original G-route mean. Its segmentation variance is larger. AdamW updates and future training trajectories can consequently differ from the full-group method.

The shared fine encoder receives both selected-route NTP and full-group REINFORCE gradients. Pooling, coarse blocks, fusion, any post-fusion blocks, and the readout receive selected-route NTP gradients. Rewards have no differentiable path through the downstream predictor. Training reports `byte_loss` and `byte_costs` over all G routes for comparison with prior runs, exposes the differentiated scalar as `ntp_loss`, and returns slot-zero logits with shape B×1×T×256. Evaluation and calls under `no_grad` use the ordinary full-group path. Replay may add unused coarse slots and dummy reward rows. Their outputs are excluded from the original trajectory costs and policy statistics. The default remains full-group byte gradients.

## Soft-normalized MLP gate

`--emission-gate mlp-softnorm --gate-weight-limit 4` keeps the gate RMSNorm and first affine layer, then uses $v=\operatorname{normalize}(\operatorname{SiLU}(W_1\operatorname{RMSNorm}(h)+b_1))$ and $w_{eff}=w/\sqrt{1+\|w\|_2^2/K^2}$. The scalar logit is $w_{eff}^Tv+b_2$. Default $K=4$ is saved in the run configuration. Gradients flow through both normalizations; the raw output weights retain the usual zero initialization and initial-probability bias. This gives $|z-b_2|<K$ for finite weights, with normalized zero features handled by PyTorch's normalization epsilon. The learned bias is unbounded, so this does not impose a global probability/confidence bound. The original MLP and linear gates are unchanged.

`--emission-gate mlp-centered-softnorm` changes only the activation normalization: after SiLU, subtract the channel mean and apply L2 normalization, $v=(a-\operatorname{mean}(a))/\max(\|a-\operatorname{mean}(a)\|_2,\epsilon)$. It retains the same K=4 soft weight bound and free output bias. There are no new affine parameters. This is centered unit normalization, not a LayerNorm-only output of norm approximately sqrt(width).

`--emission-gate mlp-centered` applies the same centered unit normalization after SiLU, followed by an ordinary unbounded linear projection and learned bias. It isolates activation normalization from the soft weight cap; `gate_weight_limit` is unused for this gate.

## Three-scale attention decoder

The [1,1,2]+[1,1] model encodes bytes, emits and pools to middle tokens, encodes those tokens and emits/pools to coarse tokens, then runs two coarse blocks. Coarse context FiLM-modulates middle encoder states, followed by one middle decoder block and RMSNorm. The decoded middle context FiLM-modulates byte encoder states, followed by one byte decoder block and RMSNorm before logits. Gates act on encoder states. Both policies are aligned to raw-byte time, and the middle policy is eligible only at first-level emissions.

Fast training uses one sampled route for byte NTP and all G routes for detached RL rewards. Every route keeps the first pooling and middle encoder differentiable because the second gate depends on them. Only computation after the second gate is no-grad for reward-only routes. Deduplication requires both levels of boundary masks to match; it preserves multiplicities for both RL objectives.
