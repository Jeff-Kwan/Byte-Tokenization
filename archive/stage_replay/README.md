# Retired stage-only replay

Historical source snapshots before per-level encoder/gate replay replaced the
generic stage cache. Nothing here participates in active imports or pytest.
The snapshots may reference APIs that have since been removed; they are source
provenance, not supported entry points.

Current hierarchy execution lives in `experiments/region_graph.py` and is wired
by `experiments/backbone_graph.py`. Sampling, routing metadata and prefix dedup
stay outside capture. Pooling/encoder/gate computation remains differentiable
for unique prefixes until the final gate, followed by selected/reward decoding.

Still-relevant tests were migrated to per-level regions and the common replay
ownership primitive. Stage-cache counters, old flags, admission delays and
stage-only replacement expectations are obsolete. See
`tests/test_multiscale_replay.py`, `tests/test_hierarchy_execution.py` and
`tests/test_microbatch.py` for active controls.
