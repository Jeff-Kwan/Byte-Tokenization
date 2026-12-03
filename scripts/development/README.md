# Opt-in development reproducers

These checks are excluded from default collection and routine subsystem checks.
They can compile many kernels, change replay shapes, stress ownership/memory, or
exercise the historical workspace defect. They are not routine adoption gates.

Run exactly the relevant case:

```bash
.venv/bin/python -m scripts.development.check variable_shapes
.venv/bin/python -m scripts.development.check sparse_fusion --sanitizer
```

Cases: `workspace_churn` (including isolated legacy-cache negative control),
`backend_ownership`, `optimizer_pressure`, `variable_shapes`, `fusion_replay`,
and `sparse_fusion`. The runner serializes GPU use. Sanitizer requires an installed
Compute Sanitizer and instruments child processes. Assertions and fixtures are
preserved; these scripts use pytest only as their explicit execution harness.

Duplicate FiLM compiler/optimizer and hierarchy protocol GPU variants were removed;
current formula, authoritative-module, routing, ownership and replay controls stay
in `tests/`. Historical checkpoint/timeline/emission-report checks were removed.

Additional targeted CLI tools: `check_replay_region`, `check_residency_shift`,
`check_preparation_backward`, `probe_fusion_workspace`,
`probe_preparation_workspace`, `stress_flex_pipeline`, and
`launch_flex_diagnostic`. Invoke these explicitly with
`python -m scripts.development.<name> --help`; they are not routine test gates.
