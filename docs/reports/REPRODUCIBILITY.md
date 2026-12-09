# Reproduction contract and verification

Updated 2026-12-09. [Root setup and usage](../../README.md#setup) and
[requirements.txt](../../requirements.txt) define the supported installation.
The tracked PG19 reference and study generators remove the need for local
checkpoints, run folders or pre-existing compiler caches to prepare a new run.
No training or long GPU tests were launched for this change.

## Environment

Use an isolated Python 3.12 environment on Linux x86-64, a C++ compiler, and an
NVIDIA driver supporting CUDA 13.2. The CUDA runtime comes with the pinned
PyTorch wheel; the system driver does not. Queue launching additionally needs
`tmux`; direct `train-one --config` does not.

Direct dependencies are pinned to the research environment: PyTorch
2.15.0+cu132, Triton 3.9.0, NumPy 2.5.5, Matplotlib 3.11.2 and pytest 9.2.0.
Torch is available from the [official CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/torch/).
The other versioned packages were checked against PyPI metadata. This is a small
direct-dependency manifest, not an exhaustive transitive environment lock. Save
`pip freeze` alongside new results when archiving a particular installation.
The trainer also records Python, GPU, driver, Torch/Triton/CUDA and backend
provenance in `runtime.json`.

The full-size experiments used an RTX 5090 with 32 GB VRAM. Other GPUs are not
newly validated by this packaging change. Preserve requested B/T/G rather than
silently substituting microbatches to fit another GPU. Keep
`TORCH_CUBLAS_WORKSPACE_CACHE` unset or zero. Native compilation uses private
Torch interfaces guarded for the pinned backend; upgrading those dependencies
requires separate focused validation. Relevant installed FlexAttention, graph,
Inductor and Triton files were checked against their distribution RECORD hashes;
no external source edits were found in the inspected files.

## PG19 byte contract

Source: [Google DeepMind's PG19 repository](https://github.com/google-deepmind/pg19),
whose download link points to the public `deepmind-gutenberg` storage bucket.
`experiments/prepare_pg19.py` implements:

1. List `.txt` books in each official train/validation/test prefix; sort by the
   complete object name lexicographically, not by numeric book ID.
2. Compare the source catalog fingerprint with
   [pg19-source.json](../../experiments/pg19-source.json). It pins the object
   names, sizes, MD5 values and generation IDs collectively. Download requests
   specify each object generation and validate raw size and MD5.
3. Decode strict UTF-8. Normalize CRLF and lone CR to LF, as Python universal
   newline reading does; encode back to UTF-8. Preserve all remaining content,
   including NULs. Add no separator and strip no whitespace.
4. Concatenate books, retaining empty books. Write cumulative exclusive byte
   boundaries including initial zero to little-endian int64 NumPy arrays.
5. Require SHA256 and byte sizes of all resulting `.bin` and `_offsets.npy`
   files to match the tracked reference before publishing the output directory.

The reference fingerprints describe the exact byte/offset files used by the
reported PG19 runs: 28,602 training books, 50 validation books and 100 test books.
The training stream contains 11,450,872,935 bytes; validation 17,397,435; test
40,473,002. Expected fingerprints were computed from those local reference files;
source catalog fingerprints came from the official storage API. Sampled first
books from every split matched the local bytes after the specified conversion.
Full training download/conversion was not repeated for this change.

Only output publication is atomic across the requested splits. On failure, its
temporary output is removed while completed, checksum-verified raw downloads
remain in `cache/pg19` for a rerun. Download batches are bounded. Existing output
directories are never replaced. `--verify` checks existing prepared files without
network access or writes; it also works with the original corpus that predates
preparation manifests. Newly prepared output includes `manifest.json` with the
pinned reference, reference checksum and per-book source metadata. Upstream
catalog changes or unavailable historical generations cause an explicit failure,
not an automatic substitution of another dataset revision.

The preparer does not filter or repair text. Training subsequently excludes only
fully NUL within-book windows through the existing configured filter. It retains
mixed corruption, so preparation and the training filter remain distinct.

## Reported configurations

All tracked preset data/output paths are relative to the repository. Run commands
from its root; normalization resolves paths for that machine. Generated manifests
and configs contain local resolved paths and must be regenerated after moving.
The study generator reads tracked presets, never an old `runs/` directory.

| Report rows | Preparation command arguments |
| --- | --- |
| A–D | `--study stage1 --output runs/reproduce/stage1` |
| E/F/G, chosen by the original validation rule | `--stage1-manifest runs/reproduce/stage1/manifest.json --output runs/reproduce/stage2` |
| One-tenth upper softplus penalty, ceilings [0.5,0.5] | `--study upper-tenth --output runs/reproduce/upper-tenth` |
| [6] followed by the six middle-mixer/latent/depth comparisons | `--study middle-comparison --output runs/reproduce/middle` |
| Matching low-LR [6] and [8] baselines | `--study baselines --output runs/reproduce/baselines` |

Use these arguments with
`.venv/bin/python -m experiments.prepare_pg19_three_scale_queue`. Every command
is preparation-only. Stage2 requires completed stage1 validation; the minimum
PPL with both native emission rates below 40% wins, with no silent fallback.
An explicit `--reference C` overrides automatic selection when intentionally
reproducing the reported C-based follow-ups. All follow-ups start from fresh
weights and the same seed, not the chosen run's checkpoint.

Generated settings retain 256D/four heads, B16/T16384, hierarchy G2/baseline G1,
one epoch, seed 5678 and cosine LR 3e-4 to 3e-5. The latest hierarchy study uses
softplus [0.05,0.005], k=2, ceilings [0.5,0.8], discounts [0.999,0.999] and no
probability/confidence penalties. Optional latent prediction is top-only,
low-rank full-state, rank 128, lambda 1. The [6]/[8] references have one SWA
block at each edge and four/six global MHA blocks inside. This is distinct from
the older general [8] preset with four middle MHA blocks and higher LR.

The [results report](PG19_THREE_SCALE_RESULTS.md) remains the metric reference.
Its raw artifact links target ignored local evidence and are not expected to
resolve on GitHub. Tracked study generators replace that missing dependency for
retraining; they do not supply historical trained weights or compiled binaries.

## Verification scope and open issues

Completed checks:

- 15 focused offline CPU controls passed in 6.03s, covering preparation fixtures,
  checksum/cache behavior, pagination/order, no-overwrite/failed publication,
  portable studies, source freezing, queues and book-window contracts.
- All 17 generated resolved configs (including the repeated [6] reference)
  matched the archived reported inputs, excluding only local data/output paths.
  This also checked that the inactive baseline latent weight remains zero.
- Fresh downloads and conversion of all 50 validation and 100 test books matched
  the reference byte streams and offsets exactly. Those text streams contain
  57,870,437 bytes. The existing training stream and all offsets were hashed;
  the 11.45 GB training source was not independently redownloaded/rebuilt.
- An export of staged tracked files, in a temporary Git repository without data,
  old runs or compiler caches, imported all 61 project modules, loaded 23 presets
  and generated the seven-run comparison with paths resolved into that export.
  CUDA was not initialized. This used the existing interpreter environment;
  it was not a fresh multi-gigabyte dependency installation.

Raw records: [CPU fixtures](../../runs/checks/reproducibility-cpu-20261209.xml),
[config comparisons](../../runs/checks/reproduction-configs-final-20261209/verification.json),
[source-only export](../../runs/checks/reproducibility-export-20261209/report.json),
[dataset preparation](../../runs/checks/pg19-reproduction-20261209/prepare.log)
and its [manifest](../../runs/checks/pg19-reproduction-20261209/bytes/manifest.json).
No training or long GPU workflow was run.

An earlier stage1 B run finished training but hit a validation-only Inductor
fusion assertion (`expected rnumel1 == 1 and rnumel2 != 1, got 1 and 1`). That
backend issue is still open; packaging changes do not claim to fix it or invent
a missing validation result. The current native-adapter cleanup has CPU coverage;
fresh full GPU validation on another machine remains unperformed. Setup/package
availability and CPU import success do not establish numerical GPU equivalence.
Normal hardware/backend floating-point variation can change sampled policies;
this workflow reproduces data, methodology and settings, not bit-identical
boundaries or guaranteed identical final PPL.
