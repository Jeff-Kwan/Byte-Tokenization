# Methodology corrections

## Implemented corrections

- **Bias/norm decay exclusions:** all optimizer LR groups now split by module
  role, with zero decay on biases and normalization parameters, including gates.
  Gate-output weight overrides and gate/tokenizer learning rates are preserved.
- **Independent emission scales:** squared penalties use
  `sum_level(lambda_level * mean_window(rate_window_level ** 2))`. Each level
  normalizes only its eligible decisions. `--lambda-emit-levels` supplies the
  per-scale lambdas; the scalar broadcasts when the list is omitted.

See [METHOD.md](METHOD.md) for formulas, controls and configuration semantics.
Existing frozen runs are unchanged. Old cross-scale pooled penalties and
all-parameter decay are historical methods; old optimizer states need their old
parameter grouping rather than direct loading into the corrected optimizer.

Validation:28 focused CPU checks passed,3 CUDA cases skipped to leave the
ongoing run alone. Controls cover heterogeneous/empty eligible windows,
independent lambda gradients, explicit versus fast three-scale gradients and
AdamW updates, bias/norm exclusions, vector-weight decay, LR overrides,
optimizer moments/None semantics and trainer microbatch boundaries. Frozen
training-source hashes were verified unchanged. GPU replay verification of the
new grouping/objective is deferred until the GPU is available.

## Acknowledged, with no correction planned

- **G1 removes gate regularization.** The current single-route loss skips direct
  emission and confidence penalties; the model factory can also freeze the gate
  when the routing weight is zero.
- **The older sampled-token-count penalty has a position bias.** Broadcasting
  the full trajectory count into byte costs before taking future suffixes gives
  earlier decisions more penalty pressure and leaves the final decision without
  that pressure.

The remaining audit findings are considered intentional design choices. No
correction is planned for probability-penalty saturation, the discounted
predictive horizon, or the experimental biased correlated REINFORCE surrogate.
