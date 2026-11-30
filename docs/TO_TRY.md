# Experiments to try

- **Pooling:** switch to channel attention pooling without the mean residual. Investigate a fused kernel to speed up pooling.
- **Token fusion:** try concatenation followed by a post-fusion sequence layer instead of FiLM. Hypothesis: the post-fusion layer already learns nonlinear integration of coarse and fine information, and FiLM may distort gradients unnecessarily.
- **Hierarchy training speed:** find a faster training step. The current optimized run remains near the original training speed despite reducing byte-gradient work. Let the current PG19 run finish safely before further runtime changes or competing benchmarks.
- **SWA width and sequence length:** sweep channel widths and sequence lengths under a fixed compute budget. Motivated by sequence lengths 32, 64, and 128 having approximately the same measured cost; check whether that budget can buy more capacity or context.
- **Cross-attention for pooling and token fusion — low priority:** explore cross-attention alternatives. Details to be elaborated later.
- **Fine skip-connection gradients — random thought:** detach byte NTP gradients flowing back into the fine encoder through its skip connection to fusion. Probably more relevant when combined with post-fusion layers.

- **MLP gate and lexical tokenization:** why does the MLP head seem to retain lexical tokenization? Check early predictive preferences, selective suppression by efficiency modulation, and generalization through the gate features. The 1,000-step seed-5678 replication also preferred whitespace boundaries; distinguish repeated behavior from a causal explanation.
