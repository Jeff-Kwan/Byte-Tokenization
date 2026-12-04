# Training tools

Reusable training and validation machinery. Dataset workflows and launchers live
in [experiments/](../README.md).

| Module | Responsibility |
| --- | --- |
| `experiment.py` | Training loop, schedule, checkpoints, utilization telemetry and train/evaluate CLI |
| `replay_costs.py` | Compatible cost-cache lookup and isolated setup calibration |
| `config.py` | CLI defaults, canonical saved configuration loading and validation |
| `model_factory.py` | Construct supported architectures from configuration |
| `optimizer.py` | Parameter groups, weight decay, learning rates and optimizer steps |
| `microbatch.py` | Explicit gradient accumulation across window microbatches |
| `input_pipeline.py` | Pinned input staging and transfer lifetime handling |
| `evaluation.py` | Held-out validation and optional routing controls |
| `scoring.py` | Precision and inference-policy dispatch |
| `metrics.py` | Detached loss and emission summaries |
| `provenance.py` | Runtime/backend provenance and runtime.json publication |
| `training_telemetry.py` | Capacity counters, sampled coarse-length statistics and buffered ceiling events |

```bash
.venv/bin/python -m experiments.tools.experiment train --help
.venv/bin/python -m experiments.tools.experiment evaluate --output runs/MODEL
```

[Telemetry definitions](../../docs/reports/IMPLEMENTATION_REFERENCE.md#training-telemetry) ·
[Model execution](../../model/runtime/README.md)
