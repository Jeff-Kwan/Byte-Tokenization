# Archived models

GDN, convolutional and hybrid byte models are retired. The active code trains the
attention hierarchy (SWA and coarse global Flash/RoPE); nothing here is imported by the
package, the trainer, or the test suite.

Retired scheduling policies, baseline replay wrappers, historical launchers and
older profiling controls are documented separately in
[`execution_legacy/README.md`](execution_legacy/README.md). Their snapshots do not
participate in current imports or test collection.
The retired stage-only replay backend and its original tests are preserved in
[`stage_replay/README.md`](stage_replay/README.md).

## Contents

- `model/` — `gdn.py`, `hierarchy.py` (Gated DeltaNet hierarchy), `conv_unet.py`,
  `hybrid.py`, `causal_conv.py`, `packed_gdn.py`.
- `experiments/` — their training launchers and profilers, the frozen hybrid
  emission-intervention diagnostic, and unmodified reference copies of the trainer
  (`experiment_gdn_conv.py`) and replay module (`backbone_graph_gdn_conv.py`) from
  before the trim.
- `tests/` — their tests, the GDN/conv-specific tests split out of
  `test_routing.py`, and the original `test_microbatch.py`, which used the hybrid
  replay wrapper. `pytest.ini` restricts collection to `tests/`, so nothing here
  runs.

## Reviving a model

Move the module back into `model/`, restore the matching branch and CLI options in
`experiments/experiment.py` (compare with `experiment_gdn_conv.py`), and point the
archived tests at the restored import paths. The archived trainer copy imports
`model.gdn`, `model.hierarchy`, `model.conv_unet` and `model.hybrid`, which now live
under `archive/model/`, so it is reference material rather than a runnable entry
point.

## Research documentation

Historical measurement and deleted-run reports are indexed in
[docs/2026-12-02-cleanup/README.md](docs/2026-12-02-cleanup/README.md).
Current execution guidance lives in [execution/README.md](../execution/README.md).
