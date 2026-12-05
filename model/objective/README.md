# Objectives

Training losses and shared routed-model behavior.

| Module | Responsibility |
| --- | --- |
| `latent_ntp.py` | Optional selected-route next-patch or residual regression and predictor |
| `routed.py` | NTP loss, REINFORCE returns/credit assignment, sampling transforms, emission and confidence penalties, ceiling semantics, and the shared `RoutedByteModel` base |

[Routing execution](../runtime/README.md) ·
[Objective semantics](../../docs/reports/IMPLEMENTATION_REFERENCE.md#objective-semantics)
