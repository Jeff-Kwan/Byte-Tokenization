# Learning hierarchical token boundaries from byte prediction

The active model is a two-scale sliding-window attention (SWA) hierarchy over bytes. A fine causal attention stack reads every byte. After any eligible byte, an emission gate samples whether to close an interval; completed intervals are pooled into one native token for a coarse attention stack. The latest completed coarse token is fused into the fine state before a bias-free byte readout. The gate is trained only from the effect of its sampled decisions on future byte cross-entropy. GDN, convolutional and hybrid variants are retired and archived under `archive/`.

## Fine stage

The byte embedding maps 256 entries to width $d$. Each of the $n_0$ fine blocks is pre-norm:

$$
u=x+\operatorname{ALiBiAttn}(\operatorname{RMSNorm}(x)),\qquad
y=u+\operatorname{MLP}(\operatorname{RMSNorm}(u)).
$$

`ALiBiAttn` is causal sliding-window attention with window 128 and $d/\text{head\_dim}$ heads. Standard fixed ALiBi slopes are fused into compiled FlexAttention scores; QKV and output projections are bias-free. The MLP is bias-free SiLU, expanding by `--mlp-ratio` (4 by default). Only the window and the emission/pooling path see positions; the fine block is otherwise a standard pre-norm transformer block.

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

The loss is byte cross-entropy plus a leave-one-out REINFORCE surrogate: for each eligible decision, the route's discounted future byte costs are centered against the other routes on the same window, detached, and multiplied by the log-probability of the sampled action. Optional sign-aware efficiency modulation (canonical, temperature 8) reweights positive and, separately, negative reward advantages by a softmax over leave-one-out count-saving Z scores, preserving each sign's mass; it replaces additive token-count penalties. There is no coarse forecast loss. At inference the same gate can emit deterministically where its probability reaches a threshold, evaluated as a single route without sampling or the routing surrogate; when the learned gate is saturated near 0/1 this coincides with sampled decoding. [README](../README.md) lists the explicit equations and the `mean` and positive-only `mass` variants.
