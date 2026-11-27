# Learning hierarchical token boundaries from byte prediction

The model learns **when to summarize** a stream of bytes. A fine causal model sees every byte. A coarser model sees a continuous summary only when the finer scale closes an interval. The hypothesis is that useful boundaries make subsequent bytes easier to predict. Each coarse scale learns to forecast the next summary. Each boundary policy learns from the effect of its sampled decisions on future byte prediction. A low summary-prediction error alone is insufficient evidence for useful segmentation, because the model also constructs the targets.

## From bytes to nested intervals

A depth list $(n_0,\ldots,n_{L-1})$ specifies $n_\ell$ blocks at scale $\ell$, with bytes at scale zero and one emission gate between adjacent scales. Each scale uses the upstream Gated DeltaNet backbone, including its final RMSNorm. Within every block, $u=x+\mathrm{GDN}(N_1(x))$ and $y=u+\mathrm{SwiGLUMLP}(N_2(u))$, with separate learned RMS normalizations. Both residual additions operate within the same scale; only emitted interval summaries move upward. Let $z^\ell_i$ be its $i$-th input and $h^\ell_i=F_\ell(z^\ell_{1:i})$ its state readout. At the byte scale, $z^0_t=E(x_t)$. After processing a native token, each scale below the top samples a boundary:

$$
b^\ell_i\sim\operatorname{Bernoulli}\!\left(\sigma(w_\ell^\top h^\ell_i+c_\ell)\right).
$$

Let $a$ and $b$ be consecutive emission positions on this scale, taking $a=0$ at the start. The token delivered to the next scale is

$$
z^{\ell+1}_j=N^{\rm pool}_\ell\!\left(P_\ell(X)\right),
\qquad X=[h^\ell_{a+1},\ldots,h^\ell_b]^\top.
$$

The rows of $X$ are all native states in the interval, including the closing state. Mean pooling averages the rows. With channel-wise attention pooling, each transition learns two bias-free projections $W_a,W_v$. Each output channel $c$ takes its own weighted average over the same interval:

$$
[P_\ell(X)]_c=\sum_i
\frac{\exp((XW_a)_{ic})}{\sum_r\exp((XW_a)_{rc})}(XW_v)_{ic}.
$$

A trailing open interval produces no token. Each stack carries its own memory across its emissions.

In the two-scale model, a gate can act after every byte. In the three-scale model, the middle gate can act only after a middle token arrives. Its intervals therefore group whole middle tokens; each such token has equal weight in the upper mean regardless of its byte length. Coarse predictions never enter the finer stacks or gates. Under teacher forcing, each stack consumes the actual tokens constructed below it. Thus all trajectories on a given window share the same byte states and byte-gate probabilities. Each trajectory samples its own boundaries, which determine its coarse inputs and forecasts.

## Native forecasts and causal byte readout

After observing coarse token $z^\ell_j$, scale $\ell>0$ forecasts its next token as $p^\ell_{j+1}=W_\ell h^\ell_j+d_\ell$. Before the first arrival, the scale contributes a fixed zero vector to the readout. Let $k_\ell(t)$ count tokens delivered to scale $\ell$ through raw byte $t$. For $k_\ell(t)>0$, its latest available forecast is $p^\ell_{k_\ell(t)+1}$. The fine state goes directly to the byte head alongside these forecasts:

$$
q(x_{t+1}\mid x_{\le t},B_{\le t})=
\operatorname{softmax}\!\left(
W_{\rm out}\left[
h^0_t\,;\,
N^{\rm read}_1(p^1_{k_1(t)+1})\,;\,\ldots\,;\,
N^{\rm read}_{L-1}(p^{L-1}_{k_{L-1}(t)+1})
\right]\right).
$$

The brackets concatenate one normalized feature per scale in the default readout. In the attention-readout variant, stack these same features into $S_t$ and replace the concatenation with $\sum_s \mathrm{softmax}_s(S_t W_a)_s \odot (S_t W_v)_s$. The readout learns its own projections; the softmax runs over scales at the same byte. A scale awaiting its first emission supplies a zero vector. The fine state $h^0_t$ already includes the backbone’s final RMSNorm. Each coarse forecast has its own readout RMSNorm after its forecast projection. With a single scale, concatenation is the identity and the logits reduce to $W_{\rm out} h^0_t$, the vanilla Gated DeltaNet byte head. For the first byte, all features are zero. If a byte closes intervals at multiple scales, all resulting forecasts first affect the **following** byte.

## Why a boundary receives credit only for future bytes

For a fixed window $X=x_{1:T}$, let $B$ denote the joint trajectory of all gates. Write $e_t=-\log q(x_t\mid x_{<t},B_{<t})$ and $C(B)=T^{-1}\sum_t e_t$. The objective grounding segmentation is $J=\mathbb E_{B\sim\pi_\theta(\cdot\mid X)}[C(B)]$. Differentiating the expectation gives

$$
\nabla J=\mathbb E_B\!\left[
\nabla_\theta C(B)\big|_{B\ \mathrm{fixed}}+
C(B)\sum_{a\in B}\nabla_\theta\log\pi_\theta(b_a\mid S_a)
\right],
$$

where $a$ indexes an eligible decision, including a decision to continue, and $S_a$ is its observed history. The first term differentiates through the selected continuous computation. For the second term, the conditional mean of each action's score is zero because the action probabilities sum to one. All byte costs through the decision's raw position $t$ are already determined, so their expected contribution to that score is zero. This leaves the exclusive future cost $D_i(t)$ below.

Sample $G$ independent joint trajectories on the same bytes. Raw position aligns their costs even when their boundaries disagree. For trajectory $i$, use a leave-one-out advantage:

$$
D_i(t)=\frac1T\sum_{u=t+1}^{T}\gamma^{u-t-1}e_{i,u},\qquad
A_i(t)=D_i(t)-\frac1{G-1}\sum_{m\ne i}D_m(t).
$$

At $\gamma=1$ this is the score-function term derived for mean byte cost. Choosing $\gamma<1$ discounts delayed routing credit while the byte prediction loss continues to weight every byte equally. If the routes incur identical future costs, their advantages vanish. Agreement on the current gate action alone does not imply equal future costs.

Conditional on the byte window, the peer baseline is independent of trajectory $i$'s sampled action, so subtracting it preserves the expected routing gradient. For an upper gate, use the raw endpoint of the arriving lower-scale token. Peers contribute their future byte costs even if their upper gates had no decision at that position.

## Combined learning rule

Let $\operatorname{sg}$ denote stop-gradient, $K_{i,\ell}$ the number of completed tokens at coarse scale $\ell$, and $d$ their dimension. Its native next-token loss is

$$
L_{i,\ell}=\frac{1}{(K_{i,\ell}-1)d}\sum_{j=2}^{K_{i,\ell}}
\left\|p^\ell_{i,j}-\operatorname{sg}(z^\ell_{i,j})\right\|_1,
$$

for two or more arrivals, with zero contribution otherwise. The cosine variant replaces each per-pair mean absolute error with $1-\cos(p^\ell_{i,j},\operatorname{sg}(z^\ell_{i,j}))$, using a norm floor of $10^{-8}$ for each vector. Detaching the target trains the forecast to match the observed token. Earlier pooled tokens remain differentiable inputs to later predictions.

For one window, minimize the surrogate

$$
\mathcal L=\frac1G\sum_{i=1}^{G}\left[
 \lambda_{\rm byte}C(B_i)+\lambda_{\rm coarse}\sum_{\ell=1}^{L-1}L_{i,\ell}
 +\lambda_{\rm route}\sum_{a\in B_i}\operatorname{sg}(A_i(t_a))\log\pi_\theta(b_a\mid S_a)
\right].
$$

The three coefficients weight byte prediction, coarse forecasts, and routing credit independently. With one scale, there are no coarse targets or gate decisions; the objective reduces to $\lambda_{\rm byte} C$.

The positive sign follows from minimizing cost: a sampled action with lower future cost than its peers receives a negative advantage, so gradient descent increases its log probability. The routing term credits byte prediction alone; the coarse losses shape continuous representations along sampled paths. [Model implementation](../model/hierarchy.py)
