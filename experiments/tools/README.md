# Training tools

Reusable training and validation machinery, independent of individual launchers.
Dataset handling and experiment queues remain one directory above. Model equations
and CUDA adapters live in `model/`; generic replay infrastructure in `cuda_runtime/`.

| Module | Responsibility |
| --- | --- |
| `experiment.py` | Training loop, schedule, checkpoints and train/evaluate CLI |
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

`sampled_coarse_sequence_lengths` reports cumulative count/min/mean/median/max
per level across all sampled routes, before ceiling rejection or padding.
It uses existing CPU metadata; no added GPU transfer or synchronization.

Run `python -m experiments.tools.experiment --help` from the repository root.
Imports launch no jobs. Training never automatically invokes load diagnostics.

Training, profiling and load checks share `model.runtime.execution.TrainingExecution`
and `make_training_optimizer`; the trainer is not a helper re-export module.
Saved aliases are normalized once at loading. New run configurations contain
resolved canonical fields, with no inheritance/composition layer.

One-off training checks belong in [`tmp/`](../../tmp/README.md); these shared tools must not depend on temporary scripts.
