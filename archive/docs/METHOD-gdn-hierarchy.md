# Learning hierarchical token boundaries from byte prediction

The model learns **when to summarize** a stream of bytes. A fine causal model sees every byte. A coarser model sees a continuous summary only when the finer scale closes an interval. The hypothesis is that useful boundaries make subsequent bytes easier to predict. Each coarse scale produces a forecast used to predict subsequent bytes. An optional auxiliary objective trains that forecast against the next emitted summary. Each boundary policy learns from the effect of its sampled decisions on future byte prediction. A low summary-prediction error alone is insufficient evidence for useful segmentation, because the model also constructs the targets.

## From bytes to nested intervals

A depth list $(n_0,\ldots,n_{L-1})$ specifies $n_\ell$ blocks at scale $\ell$, with bytes at scale zero and one emission gate between adjacent scales. Each scale uses the upstream Gated DeltaNet backbone, including its final RMSNorm. Within every block, $u=x+\mathrm{GDN}(N_1(x))$ and $y=u+\mathrm{SwiGLUMLP}(N_2(u))$, with separate learned RMS normalizations. Both residual additions operate within the same scale; only emitted interval summaries move upward. Let $z^\ell_i$ be its $i$-th input and $h^\ell_i=F_\ell(z^\ell_{1:i})$ its state readout. At the byte scale, $z^0_t=E(x_t)$. After processing a native token, each scale below the top samples a boundary:

$$
b^\ell_i\sim\operatorname{Bernoulli}\!\left(\sigma(w_\ell^\top h^\ell_i+c_\ell)\right).
$$

The default gate uses the linear logit above. The MLP variant uses its own learned RMSNorm and replaces that logit with $v^\top\operatorname{SiLU}(W\operatorname{RMSNorm}(h_i^\ell)+d)+c$, where $W$ maps the embedding dimension to itself. Both gates initialize the scalar output weights to zero and the bias to $\log(p_0/(1-p_0))$, where $p_0$ is the chosen initial emission probability (default 0.2).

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

Residual attention pooling adds the unprojected interval mean to the channel-wise attention summary before the single pooled RMSNorm. For a singleton interval the residual is the input state itself. In the projected-residual variant, first form $Y=XW_v$. The emitted token is $N^{\rm pool}(\operatorname{mean}_i Y_i + \eta\sum_i \operatorname{softmax}_i(YW_a)_i\odot Y_i)$. Each pooling module learns one unconstrained scalar $\eta$, initialized to one. A trailing open interval produces no token. Each stack carries its own memory across its emissions.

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

## Routing credit for byte prediction and token count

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

At $\gamma=1$ this is the score-function term derived for mean byte cost. Choosing $\gamma<1$ discounts delayed routing credit while the byte prediction loss continues to weight every byte equally. If the routes incur identical future costs, their prediction advantages vanish. Agreement on the current gate action alone does not imply equal future costs.

Conditional on the byte window, the peer baseline is independent of trajectory $i$'s sampled action, so subtracting it preserves the expected routing gradient. For an upper gate, use the raw endpoint of the arriving lower-scale token. Peers contribute their future byte costs even if their upper gates had no decision at that position.

The canonical routing advantage adds an undiscounted token cost. For each gate $s$, normalize its completed emission count as $Q_{i,s}=N_{i,s}/(T p_0)$, where $p_0$ is its initial emission probability. At each eligible decision for that gate, including the final one, use
$$
A_{i,s}^{\rm route}(t)=A_i(t)+\lambda_{\rm count}\left(Q_{i,s}-\frac{1}{G-1}\sum_{m\ne i}Q_{m,s}\right).
$$
The count term charges for producing coarse tokens. Its weight is constant across the window. Both advantages are unwhitened.

## Count-modulated positive reward advantage (convolutional U-Net and hybrid option)

This option replaces additive token costs with a preference among trajectories that predict better than their peers. For a gate decision after byte $t$, define the next-byte loss $\ell_{i,t}=e_{i,t+1}$. At the final position its reward-to-go is zero because there is no remaining target in the window. With zero terminal conditions, compute

$$
R_{i,t}=-\ell_{i,t}+\gamma R_{i,t+1},\qquad
C_{i,t}=a_{i,t}+\gamma C_{i,t+1}.
$$

Counts include the current sampled emission and future eligible emissions on the raw-byte clock, using the same discount as reward. They are discounted sums, not rates or averages over the remaining horizon. Across the other trajectories of the same window, let

$$
A^R_{i,t}=R_{i,t}-\frac1{G-1}\sum_{j\ne i}R_{j,t},\qquad
\bar C_{i,t}=\frac1{G-1}\sum_{j\ne i}C_{j,t},
$$
$$
\widetilde A^R_{i,t}=\max(A^R_{i,t},0)\frac{\bar C_{i,t}+1}{C_{i,t}+1}
+\min(A^R_{i,t},0).
$$

A successful route receives stronger reinforcement when it uses fewer discounted emissions than its peers, and weaker reinforcement when it uses more. Negative reward advantages are unchanged. Equal reward-to-go gives zero routing signal regardless of counts. The positive pseudocount keeps the ratio finite even with no emissions.

The policy surrogate is $L_{\rm route}=-(BGT)^{-1}\sum_{b,i,t\text{ eligible}}\operatorname{stopgrad}(\widetilde A^R_{b,i,t})\log\pi(a_{b,i,t})$. The existing sequence-length normalization is applied to the policy loss, not the counts. There is no whitening and no extra count weight. Byte cross-entropy remains unchanged; additive count, broadcast count and direct probability penalties are disabled. This deliberately shapes the routing gradient: the trajectory-dependent multiplier does not preserve the unbiased gradient of the original expected byte loss.

The horizon-prior variant uses $H_t=1+\gamma H_{t+1}$ with zero terminal horizon, and replaces the multiplier by
$$
w_{i,t}=\frac{\bar C_{i,t}+1+p_{\rm init}H_t}{C_{i,t}+1+p_{\rm init}H_t}.
$$
Here $\bar C$ remains the leave-one-out mean. The fixed initial emission probability anchors the denominator as learned counts shrink; the horizon includes the current decision and shortens at the window end. Enable it with `--count-horizon-prior` alongside count modulation. No additive token penalty is introduced.

Select with `--count-modulated-advantage` for `--architecture conv` or `--architecture hybrid`. The same shared routing calculation applies to either backbone; GDN-only models retain their existing objective.

## Variance-standardized efficiency modulation

`--count-standardized-advantage` favors efficient trajectories among those with positive prediction advantage. Standardizing count differences removes the shrinking fluctuation scale of count ratios over long horizons; normalizing over successful trajectories controls the average multiplier.

For each window, let $a_{i,t}$ be the emission decision and $e_{i,u}$ the loss of predicting byte $u$. Define

$$
C_{i,t}=\sum_{s=t}^{T}\gamma^{s-t}m_{i,s}a_{i,s},\qquad
R_{i,t}=-\sum_{u=t+1}^{T}\gamma^{u-t-1}e_{i,u},\qquad
A^R_{i,t}=R_{i,t}-\operatorname{LOO}_i(R_t),\quad
\bar C_{i,t}=\operatorname{LOO}_i(C_t).
$$

Counts include the current emission; reward includes only subsequent prediction losses. From the **current**, detached gate probabilities $p_{i,s}$ and eligibility indicators $m_{i,s}$, compute

$$
V_{i,t}=\sum_{s=t}^{T}\gamma^{2(s-t)}m_{i,s}p_{i,s}(1-p_{i,s}),\qquad
S_{i,t}^2=V_{i,t}+\frac{\sum_{j\ne i}V_{j,t}}{(G-1)^2},\qquad
Z_{i,t}=\frac{\bar C_{i,t}-C_{i,t}}{S_{i,t}}.
$$

The variance recurrence is $V_{i,t}=m_{i,t}p_{i,t}(1-p_{i,t})+\gamma^2 V_{i,t+1}$: variance uses the **squared discount**. For the two-scale fine gate, probabilities are shared across trajectories and sampled decisions are independent conditional on the byte window. Thus $S^2=G V/(G-1)$ is the exact variance of the count difference, removing its horizon-dependent scale. For later gates with trajectory-dependent states, the same calculation is a conditional Bernoulli variance estimate; it does not include variance from changing future states or eligibility. Zero variance gives $Z=0$.

Let $\mathcal P_t=\{i:A^R_{i,t}>0,\ m_{i,t}=1\}$ and $K_t=|\mathcal P_t|$. Normalize **only across that positive-advantage subset**, separately at each byte and for each window:

$$
w_{i,t}=K_t\frac{\exp(Z_{i,t}/\tau)}{\sum_{j\in\mathcal P_t}\exp(Z_{j,t}/\tau)}\quad(i\in\mathcal P_t),\qquad
\widetilde A^R_{i,t}=\begin{cases}A^R_{i,t}w_{i,t},&i\in\mathcal P_t,\\A^R_{i,t},&\text{otherwise}.\end{cases}
$$

Temperature $\tau>0$ is exposed as `--efficiency-temperature` (default 8). The positive subset has mean multiplier one; this preserves total positive advantage for equal magnitudes, but does not generally preserve it for unequal magnitudes. A single positive trajectory gets weight one; no positives require no modulation. Negative and zero advantages are unchanged. Probabilities, counts, variances, advantages, and weights are detached: the gate receives the policy-gradient term through its log probability, not through the multiplier. Byte loss and the existing $1/T$ policy-loss normalization are unchanged. No initial-probability prior, additive count penalty, or direct probability penalty is combined with this option. There is no reward-advantage whitening. Temperature softens modulation but does not impose hard bounds.

### Positive reinforcement mass redistribution

With `--efficiency-normalization mass`, replace the mean-one multiplier normalization by advantage-weighted normalization. For $S_t=\sum_{j\in\mathcal P_t}A^R_{j,t}$,

$$
\widetilde A^R_{i,t}=S_t\frac{A^R_{i,t}\exp(Z_{i,t}/\tau)}{\sum_{j\in\mathcal P_t}A^R_{j,t}\exp(Z_{j,t}/\tau)}\quad(i\in\mathcal P_t).
$$

This is $S_t\,\operatorname{softmax}_{\mathcal P_t}(\log A^R+Z/\tau)$: the total positive advantage is preserved exactly in real arithmetic. Relative allocation among positive trajectories is identical to the mean-one variant; only their common scale changes. Negative and zero advantages remain unchanged. Empty or singleton positive subsets and zero variance remain neutral. Current-probability variance, detachment, temperature, and the policy-loss normalization are unchanged. The default `--efficiency-normalization mean` retains the original mean-one formulation for reproducibility.

## FiLM coarse-to-fine integration

Convolutional U-Net decoders can replace normalized concat projection with `--scale-integration film`. Let $f_t$ be the encoder skip state and $c_{k(t)}$ the latest completed patch after its coarse processing and any deeper decoder stages. At each finer-scale position,

$$
u_t=N_f(f_t),\qquad
[\Delta\gamma_k;\beta_k]=W_{\rm FiLM}N_c(c_k),\qquad
y_t=(1+\Delta\gamma_{k(t)})\odot u_t+\beta_{k(t)}.
$$

The existing causal decoder blocks consume $y_t$ before the final normalized byte head. The scale and shift are constant until another patch completes, but their multiplicative interaction with the changing fine state lets the coarse state modulate fine features instead of contributing only an additive term at the merge. This is a hypothesis about useful integration, not a guarantee of semantic patch formation; the concat variant already has a nonlinear decoder after its merge.

The coarse projection is bias-free, uses standard linear initialization, and is computed once per patch before alignment. Before the first completed patch, or when coarse context is ablated, both modulation vectors are zero and $y_t=N_f(f_t)$. There is no learned initial prior. FiLM and concat fusion have the same parameter count at equal widths. Causal alignment is unchanged: a patch closing after byte $t$ may first affect the prediction of byte $t+1$. The integration module is independent of pooling, gate sampling, and the routing objective.

The canonical efficiency configuration for new trials is positive reinforcement mass redistribution. The WikiText trial preset uses temperature 4; `--efficiency-normalization mean` remains available to reproduce earlier runs.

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
 +\lambda_{\rm route}\sum_{a\in B_i}\operatorname{sg}(A_{i,s(a)}^{\rm route}(t_a))\log\pi_\theta(b_a\mid S_a)
\right].
$$

By default, the objective combines byte prediction and routing credit with unit weights. The auxiliary coarse forecast weight is zero. The forecast projection still receives gradients through the byte readout. With one scale, there are no coarse targets or gate decisions; the objective reduces to $\lambda_{\rm byte} C$.

The positive sign follows from minimizing cost: a sampled action with lower future cost than its peers receives a negative advantage, so gradient descent increases its log probability. The coarse forecast losses shape continuous representations along sampled paths. [Model implementation](../model/hierarchy.py)

## Causal convolutional U-Net

The convolutional baseline embeds each byte, applies a stack of causal residual blocks, then RMS-normalizes and projects to byte logits. Each residual branch applies RMSNorm, a pointwise channel projection, a depthwise causal convolution with one temporal filter per channel, SiLU, and a final pointwise channel projection. The block adds this result to its input.

The U-Net uses the same blocks. At each encoder stage it saves the local states as a skip and passes normalized summaries of completed intervals to the next stage. The decoder traverses these levels in reverse. At native position $t$, let $k(t)$ count intervals closed through that position. The decoder input is a learned linear projection of the concatenation of two separately RMS-normalized vectors: the encoder skip at $t$ and the deeper output at $k(t)$. The deeper contribution is zero until the first closure. The decoder blocks process the fused sequence causally before the next upsampling stage or byte head. Training uses byte prediction and the same combined routing advantage. There is no auxiliary coarse forecast head.

The fixed-stride convolutional ablation closes intervals at zero-based native positions $0,s,2s,\ldots$ in every window. A stride of two therefore gives a singleton first interval followed by pairs. These deterministic paths train on byte prediction alone and require one trajectory per window.


### Alternative emission objectives

The broadcast penalty adds $N_i/(T p_0)$ to every byte cost before constructing the discounted suffix. Its influence depends on the discount and the remaining window length. The direct expected-emission objective adds a weighted mean of the Bernoulli probabilities over eligible decisions and differentiates it through the gate and encoder.

## Hybrid convolutional GDN

A causal convolutional residual block embeds local byte context before the GDN stages. The layout gives the number of full upstream GDN blocks per actual scale. A zero first entry places the first gate directly after the byte conv. Between stages, a gate closes intervals and the projected residual attention pool writes their normalized summaries. Each scale supplies its own RMS-normalized final state to the merge. At each byte, a coarse scale supplies its latest completed state or zero before its first arrival. Concatenate these aligned states, project to embedding width, apply one byte-resolution causal conv block, RMS-normalize, and project to next-byte logits.

## Gate learning rate

All emission-gate parameters use a separate optimizer group with learning rate $\eta_{\rm gate}=m\eta_{\rm model}$, where the configurable multiplier defaults to $m=0.1$. The ratio is preserved throughout cosine decay. Backbone, pooling and readout parameters use the main learning rate. This slows policy adaptation without changing the routing objective.

## Local-attention prototype

Each scale uses causal ALiBi sliding-window attention blocks with two pre-normalized residual branches:
\[
u=x+\operatorname{LocalAttn}(\operatorname{RMSNorm}(x)),\qquad
h=u+W_2\operatorname{SiLU}(W_1\operatorname{RMSNorm}(u)).
\]
Attention includes QKV/output projections; the MLP has a configurable expansion ratio. Window distance is measured in native tokens of each scale (bytes on the fine scale, completed patches on the coarse scale).

For the one-scale baseline, all blocks run at byte resolution and the final RMS-normalized state projects to byte logits. For two scales, fine blocks produce both gate evidence and fine readout states. Emission closes an interval; the existing projected residual attention pool and RMSNorm produce its coarse input. Coarse blocks process completed intervals causally. Let \(j(t)\) index the latest interval closed at or before byte \(t\), and define normalized states \(f_t=\operatorname{RMSNorm}(h_t^{\rm fine})\), \(c_t=\operatorname{RMSNorm}(h_{j(t)}^{\rm coarse})\), with \(c_t=0\) before the first emission.

The shared scale-integration module selects:
\[
\begin{aligned}
\text{FiLM:}\quad &m_t=f_t\odot(1+W_s c_t)+W_b c_t,\\
\text{concat:}\quad &m_t=W_m[f_t;c_t].
\end{aligned}
\]
FiLM is the default for this prototype. Its modulation projections are bias-free, so absent coarse context yields \(m_t=f_t\). Both merges output embedding width, followed directly by \(z_t=W_{\rm out}m_t\); there is no additional normalization or sequence block after the merge. Logits at \(t\) predict byte \(t+1\). There is no coarse prediction objective. Training reuses byte NTP and the shared group routing objective, including positive reinforcement-mass redistribution when selected.


## Sign-aware efficiency mass redistribution

The selectable `sign-mass` variant also redistributes negative prediction-only reward advantages. For each byte, let
\[
C_i=\sum_{s\ge t}\gamma^{s-t}a_{i,s},\quad
V_i=\sum_{s\ge t}\gamma^{2(s-t)}p_{i,s}(1-p_{i,s}),\quad
Z_i=\frac{\operatorname{LOO}_i(C)-C_i}
{\sqrt{V_i+\sum_{j\ne i}V_j/(G-1)^2}}.
\]
For the shared fine gate, the denominator is exactly \(\sqrt{G V/(G-1)}\). Zero variance gives \(Z_i=0\). Counts include the current decision; prediction returns begin with the following byte, as in the existing routing loss.

Let \(A_i\) be the reward advantage, \(s_i=\operatorname{sgn}(A_i)\), and \(S_i=\{j:s_j=s_i\}\). Then
\[
\widetilde A_i=A_i
\frac{\exp(s_iZ_i/\tau)\sum_{j\in S_i}|A_j|}
{\sum_{j\in S_i}|A_j|\exp(s_iZ_j/\tau)}.
\]
Zero advantages remain zero. Positive and negative masses are conserved separately, preserving a zero-sum input advantage. Efficient successes receive more reinforcement; efficient failures receive less punishment. Inefficient successes receive less reinforcement; inefficient failures receive more punishment. Single-member subsets are unchanged. For gates with eligibility masks, subsets and count/variance contributions exclude ineligible decisions; conservation applies within those eligible subsets.

All shaping statistics, including prediction advantages and current probabilities, are detached. The implementation stores cost advantages \(-A_i\) and reverses their sign when choosing the efficiency tilt. It uses a per-subset maximum subtraction for the exponentials. Temperature remains configurable. Existing `mean` and positive-only `mass` modes remain available.
