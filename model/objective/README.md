# Objectives

Training losses and shared routed-model behavior.

| Module | Responsibility |
| --- | --- |
| `latent_ntp.py` | Optional selected-route next-patch regression with a configurable low-rank predictor |
| `routed.py` | NTP loss, REINFORCE byte-time returns and native-axis credit mapping, sampling transforms, probability/softplus emission and confidence penalties, truncation ceiling semantics, and the shared `RoutedByteModel` base |

[Routing execution](../runtime/README.md) ·
[Objective semantics](../../docs/reports/IMPLEMENTATION_REFERENCE.md#objective-semantics)
