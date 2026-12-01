# Retired execution experiments

These files preserve earlier infrastructure, benchmark controls, launchers and
associated tests. They are historical source, not supported entry points.
Normal packages do not import this directory; pytest collects only `tests/`.

- `experiments/backbone_graph.py`, `region_graph.py`, `replay_capacity.py`: frozen
  pre-cleanup adapters, non-default schedulers and older baseline replay wrapper.
- Other `experiments/` files: old32k/G8, WikiText, six-layer/penalty diagnostics,
  timing drivers, the frozen Flex pool and superseded full-step verifier.
- `tests/`: original tests for retired paths, or complete originals of mixed
  files whose still-relevant cases remain in the active suite.
- `README_before_cleanup.md`: previous entry-point guide and historical protocol.

Imports and launcher paths deliberately retain their original spelling. They
may require historical dependencies/configs and restoring their old source tree;
do not run them against the current trainer as reproduction guarantees. Saved
run configs/results were not changed. Current numerical controls use native
model expressions and the active optimized implementation.

The active scheduler is `execution/replay_policy.py`; current capture adapters,
producer ownership and safe retirement remain under `experiments/`. Separate RL
replay still supports full-group objectives, so it remains active. A narrow
`--legacy-execution` comparison switch also remains in the current profiler.
