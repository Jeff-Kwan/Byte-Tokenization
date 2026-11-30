# Experiments to try

- **Early NLL deficit:** investigate why the hierarchy falls behind the baseline early and retains a convergence gap. Coarse-state ablations already show declining predictive utility with patch age; determine how to improve it.
- **Token fusion:** concat, FiLM and two-head four-slot FlexAttention now have matched2k pilots. Investigate their remaining NLL gap and patch-aging behaviour; avoid treating their differing emission rates as equal compression.
- **Hierarchy training speed:** revisit the remaining reward-forward and routing costs once the architecture settles. Current replay controls and measured tradeoffs are in [OPTIMIZATIONS.md](OPTIMIZATIONS.md).
