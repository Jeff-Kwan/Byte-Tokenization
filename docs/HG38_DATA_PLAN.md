# hg38 preparation and evaluation: official HyenaDNA protocol

Status: implemented and verified on 2026-11-30. The preparation command uses the
official HyenaDNA implementation, pinned to revision
[`d553021b483b82980aa4b868b37ec2d4332e198a`](https://github.com/HazyResearch/hyena-dna/tree/d553021b483b82980aa4b868b37ec2d4332e198a).
The original preparation plan is retained below, followed by executable
reproduction instructions and measured checks. The
[official installation instructions](https://github.com/HazyResearch/hyena-dna#dependencies)
describe the upstream training environment.

## 1. Download the official inputs

Use the [HyenaDNA README's hg38 preparation instructions](https://github.com/HazyResearch/hyena-dna#pretraining-on-human-reference-genome):

```bash
mkdir -p data/hg38/
curl https://storage.googleapis.com/basenji_barnyard2/hg38.ml.fa.gz > data/hg38/hg38.ml.fa.gz
curl https://storage.googleapis.com/basenji_barnyard2/sequences_human.bed > data/hg38/human-sequences.bed
```

Extract the FASTA to `data/hg38/hg38.ml.fa`, matching the README's layout:

```text
data/hg38/
  hg38.ml.fa
  human-sequences.bed
```

## 2. Use the official dataset implementation

Use these upstream components directly:

- [HG38 data module](https://github.com/HazyResearch/hyena-dna/blob/main/src/dataloaders/genomics.py).
- [HG38Dataset and FastaInterval](https://github.com/HazyResearch/hyena-dna/blob/main/src/dataloaders/datasets/hg38_dataset.py).
- [CharacterTokenizer](https://github.com/HazyResearch/hyena-dna/blob/main/src/dataloaders/datasets/hg38_char_tokenizer.py).

Preserve the BED's `train`, `valid` and `test` assignments. Use the data module's
A/C/G/T/N character tokenizer, including its special-token IDs. Let the upstream
FASTA reader and interval extractor handle sequence retrieval, extension, clipping
and truncation. Let the tokenizer handle special tokens and padding.

The dataset constructs inputs and targets by shifting the tokenized sequence by
one position. Retain that implementation, including its EOS behavior and optional
N-to-padding replacement controlled by configuration.

## 3. Apply the official hg38 configuration

Use [hg38_hyena.yaml](https://github.com/HazyResearch/hyena-dna/blob/main/configs/experiment/hg38/hg38_hyena.yaml)
and its inherited [dataset configuration](https://github.com/HazyResearch/hyena-dna/blob/main/configs/dataset/hg38.yaml).
The experiment specifies:

| Dataset setting | Official value |
|---|---|
| `tokenizer_name` | `char` |
| `add_eos` | `true` |
| `rc_aug` | `false` |
| `replace_N_token` | `false` |
| `pad_interval` | `false` |
| `use_fixed_len_val` | `false` |
| `max_length` | `1024` |
| `max_length_val` | inherits `dataset.max_length` |
| `max_length_test` | inherits `dataset.max_length` |

## 4. Prepare official language-model evaluation

Use the upstream validation/test dataloaders and
[hg38 pipeline configuration](https://github.com/HazyResearch/hyena-dna/blob/main/configs/pipeline/hg38.yaml).
It specifies cross-entropy loss, perplexity and token-count metrics, with
`train.monitor: test/loss` and minimization. Preserve these upstream settings for
reproduction rather than replacing them with a new scoring or selection protocol.

## 5. Reproduce locally

From the repository root, with `python3` (3.11.8 or newer) and `uv` available:

```bash
bash experiments/prepare-hg38.sh
```

This downloads the exact Google Cloud Storage object generations and the pinned
HyenaDNA source archive, verifies their SHA256 hashes, and extracts the FASTA.
It installs Python 3.11.14 and a separate CPU environment in `data/hg38/`, using
the complete version and hash lock in `requirements-hg38.lock`. The command then
imports the unmodified official `HG38` module, constructs its tokenizer and all
three datasets, builds the upstream pyfaidx index, and runs one batch through
each official dataloader and the official loss/metric implementations.
An execution adapter adds a worker initializer that reopens the upstream FASTA
reader in each worker; the source files, interval extraction and tokenization
remain unmodified. The reason and measured impact are documented below.

`configs/hg38-hyenadna.json` records the immutable inputs and resolved settings.
Verification checks these settings against the original experiment, inherited
dataset YAML, pipeline YAML and loader defaults. Every archived upstream file
is checked against the pinned source archive before import. The source retains
its original license. The source checkout, environment, downloads, index and
manifest all remain in Git-ignored `data/`.

The optional first launcher argument changes the data directory. Keep repository
outputs under `data/`, or use a directory outside the repository. For separate
download and offline verification phases:

```bash
python3 -m experiments.prepare_hg38 --download-only
data/hg38/.venv/bin/python -m experiments.prepare_hg38 --verify-only
```

Existing downloads are verified and reused. Incorrect checksums fail explicitly;
they are not silently replaced. Downloads and FASTA extraction are published
atomically after completion. Offline verification also hashes the decompressed
gzip contents and compares them with the existing FASTA. It records input and
source hashes, package versions, settings, split counts, index hash, first/last
sample fingerprints, seeded batch fingerprints and smoke metrics in
`data/hg38/manifest.json`. Repeat verification compares fingerprints against the
previous manifest before replacing it. Every smoke batch is also compared
position-for-position with serial reads of the exact same BED indices.

The isolated environment preserves `transformers==4.26.1` from the upstream
requirements, and uses pandas 1.5.3 / NumPy 1.26.4 for its positional Series
indexing. PyArrow 17.0.0 supports that NumPy version; current PyArrow 26 fails at
import with NumPy 1.x. TorchMetrics 0.11.4 needs the legacy `pkg_resources` API,
provided by setuptools 75.8.2. CPU PyTorch 2.5.1 / torchvision 0.20.1 provide
the loader and metrics runtime. This leaves the project's CUDA/Transformers 5.x
environment intact. No training extensions or pretrained weights are needed.

## 6. Verified data contract

| BED split | Intervals | Sum of BED interval lengths | Loader batch | Batches |
|---|---:|---:|---:|---:|
| `train` | 34,021 | 4,459,200,512 | 256 | 133 |
| `valid` | 2,213 | 290,062,336 | 512 | 5 |
| `test` | 1,937 | 253,886,464 | 512 | 4 |

The interval lengths include overlapping regions; they are not unique genome
coverage. Every BED row is checked against the indexed chromosome lengths and
its original split. The upstream extractor truncates long BED intervals to the
requested sequence length; preparation does not tile them into new examples.

The official tokenizer vocabulary is:

| Token | ID |
|---|---:|
| `[CLS]` | 0 |
| `[SEP]` / EOS | 1 |
| `[BOS]` | 2 |
| `[MASK]` | 3 |
| `[PAD]` | 4 |
| `[RESERVED]` | 5 |
| `[UNK]` | 6 |
| A / C / G / T / N | 7 / 8 / 9 / 10 / 11 |

With `max_length=1024` and `add_eos=true`, tokenization produces 1,024 IDs,
including EOS, before the dataset returns `seq[:-1]` and `seq[1:]`. Thus each
input and target has **1,023** IDs. Padding is on the left. N remains ID 11;
`replace_N_token=false` and ordinary cross-entropy do not mask it. The upstream
loss also includes any padding targets (its default ignore index is -100).
`drop_last=false` is the actual `HG38` constructor default: this module ignores
the runner's separate loader kwargs, including `configs/loader/default.yaml`'s
`drop_last=true`. The last batch is retained in every split.

The first real batches had shapes `[256, 1023]`, `[512, 1023]` and `[512, 1023]`.
Uniform logits over 12 classes gave upstream cross-entropy approximately
`2.484907`, perplexity `12.000000–12.000003`, and token counts 261,888 / 523,776 /
523,776. These are analytic smoke controls, not trained-model evaluation results.
The checked FASTA contains 3,091,663,428 bytes and 23 indexed chromosomes.

| File | SHA256 |
|---|---|
| `hg38.ml.fa.gz` | `cbdb5abd0d48c9272f4b377e9f0762f8505ec3df90a487a92c903a583ac3f5ec` |
| `hg38.ml.fa` | `a3145abd8cad4cfdedde7e68a5c6263d4dfbdf1bfe4008beac9f002ddc6c8149` |
| `human-sequences.bed` | `42a81b3240ad9e7868053101f166b71f1da8db6c757abb8bb407b9d7cb2024c2` |

Access the prepared data in the isolated environment through the official module:

```python
import json
from experiments.prepare_hg38 import CONFIG, ROOT, load_hg38

data = load_hg38(ROOT / "data/hg38", json.loads(CONFIG.read_text()))
train_loader = data.train_dataloader()
validation_loader = data.val_dataloader()
test_loader = data.test_dataloader()
# Each batch already contains (inputs, targets); targets include EOS.
```

For upstream reproduction, `test/loss` and minimization remain recorded exactly
in the config and manifest. Upstream `train.py` includes the actual BED test
loader in its validation phase; its name does not mean the BED validation split.
This preparation does not fit or select models. Any subsequent project training
must use `train` for fitting and `valid` for model selection, per `AGENTS.md`.

## 7. Functional verification

```bash
data/hg38/.venv/bin/python -m pytest --confcutdir=tests/hg38 tests/hg38 -q
```

Six tests passed: verified download reuse and corruption rejection; BED split
and coordinate auditing; extraction and detection of edited upstream source;
the real official module's vocabulary, split assignments and shifted targets;
upstream truncation, chromosome-edge padding, optional N replacement and
EOS-off behavior; and worker initialization reopening the inherited FASTA file
without changing samples. The tests use a tiny synthetic FASTA and BED. The separate
real-data smoke uses the full official batch sizes and 12 workers, with seed
2222 and one CPU compute thread. The `--confcutdir` isolates these CPU tests
from the main suite's CUDA/PyTorch-version-specific Dynamo configuration.

## 8. Discovered upstream multiprocessing defect

The original upstream data module opens pyfaidx FASTA readers in the parent,
before PyTorch forks its loader workers. Those workers inherit file descriptors
that share a file position. pyfaidx's thread lock is private to each process,
so it cannot protect another worker's seek/read. Repeating the original B256,
12-worker training batch at seed 2222 produced 12 and 23 incorrect rows in two
checks against serial reads of the same BED indices. Shift/EOS checks and
uniform-logit metrics still pass on such rows, because they check token
structure rather than the requested genome coordinates.

`load_hg38` therefore uses a subclass that calls the original upstream loader
constructor and adds `worker_init_fn=reopen_worker_fasta`. Each child closes
its inherited reader and opens the same FASTA with the same upstream defaults.
The batch sizes and 12 workers are preserved. Two checks after this change
matched all 256 serial rows and reproduced the same batch SHA256
`99824e683681d3401d7d92ec1f70e5cacb9fb3445b96e56a6cff2ceb77c16ae3`.

This defect can affect train, validation and test sequences whenever the
original loader uses forked workers with shared open FASTA files. No hg38 model
training or selection was performed here; the initial data smoke outputs
before this fix are superseded. Earlier upstream model results were not audited.
The exact corrupt-row count is scheduling-dependent. Reproduce the controlled
comparison after preparing the data:

```bash
data/hg38/.venv/bin/python -m experiments.prepare_hg38 --audit-workers
```

It runs two original-loader and two corrected-loader batches against serial
oracles at the unchanged official training shape, and writes
`data/hg38/worker-read-audit.json`. The normal preparation command always uses
worker-local readers and rejects any mismatch with the serial oracle.
