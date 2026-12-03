# Objectives

Training mathematics and shared routed-model behavior.

| Module | Responsibility |
| --- | --- |
| `routed.py` | NTP loss, REINFORCE returns/credit assignment, sampling transforms, emission and confidence penalties, ceiling semantics, and the shared `RoutedByteModel` base |

The base also assembles routed results and packs intervals for architecture
classes. Trajectory deduplication and cost restoration live in `../runtime/`;
they preserve the intended objective while reducing duplicate execution.
