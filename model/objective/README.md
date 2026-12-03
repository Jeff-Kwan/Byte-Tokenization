# Objectives

Training mathematics and shared routed-model behavior.

| Module | Responsibility |
| --- | --- |
| `routed.py` | NTP loss, REINFORCE returns/credit assignment, sampling transforms, emission and confidence penalties, ceiling semantics, and the shared `RoutedByteModel` base |

The base computes byte losses and `_loss_terms`, then assembles diagnostic
results separately. It also pools completed byte intervals for architecture classes. Trajectory deduplication and cost restoration live in `../runtime/`;
they preserve the intended objective while reducing duplicate execution.

Objectives consume a feature tensor directly. Training uses the selected route's
NTP loss while reporting full-group byte NLL; emission penalties retain the
original window denominator. Route scheduling, metadata transfer and ceiling
execution filtering belong in `../runtime/routed_execution.py`.

Use [`tmp/`](../../tmp/README.md) for one-off objective checks; keep reusable formulas here and persistent correctness controls in `tests/`.
