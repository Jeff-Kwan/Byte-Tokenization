# Model

| Directory | Responsibility |
| --- | --- |
| [architecture/](architecture/README.md) | Model computations and composition |
| [objective/](objective/README.md) | Losses, sampling and routed-model behavior |
| [runtime/](runtime/README.md) | Model-specific compilation and replay adapters |

Construct configured models with `experiments.tools.model_factory.models`.
Generic CUDA management lives in [cuda_runtime/](../cuda_runtime/README.md);
training and validation live in [experiments/](../experiments/README.md).

[Interfaces and responsibility boundaries](../docs/reports/IMPLEMENTATION_REFERENCE.md#model-responsibilities)
