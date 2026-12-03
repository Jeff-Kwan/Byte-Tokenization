# Training tools

Reusable training and validation machinery, independent of individual launchers.
Dataset handling and experiment queues remain one directory above. Model equations
and CUDA adapters live in `model/`; generic replay infrastructure in `cuda_runtime/`.

| Module | Responsibility |
| --- | --- |
| `experiment.py` | Training loop, schedule, checkpoints and train/evaluate CLI |
| `config.py` | CLI defaults, saved configuration loading and normalization |
| `model_factory.py` | Construct supported architectures from configuration |
| `optimizer.py` | Parameter groups, weight decay, learning rates and optimizer steps |
| `microbatch.py` | Explicit gradient accumulation across window microbatches |
| `input_pipeline.py` | Pinned input staging and transfer lifetime handling |
| `evaluation.py` | Held-out validation and optional routing controls |
| `scoring.py` | Precision and inference-policy dispatch |
| `metrics.py` | Detached loss and emission summaries |
| `training_telemetry.py` | Capacity counters and buffered ceiling events |

Run `python -m experiments.tools.experiment --help` from the repository root.
Imports launch no jobs. Training never automatically invokes load diagnostics.
