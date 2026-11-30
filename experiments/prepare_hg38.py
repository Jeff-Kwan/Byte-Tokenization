"""Reproduce hg38 with pinned, unmodified HyenaDNA data code.

The download phase uses only the standard library. Run the verification phase in
the isolated requirements-hg38.lock environment (see prepare-hg38.sh).
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/hg38-hyenadna.json"
SPLITS = ("train", "valid", "test")
CHUNK = 8 * 1024 * 1024


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def download(url, destination, expected):
    """Reuse verified files; publish downloads only after checking their hash."""
    destination = Path(destination)
    if destination.exists():
        check_hash(destination, expected)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    try:
        print(f"Downloading {url}", flush=True)
        with urlopen(url, timeout=60) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, CHUNK)
        check_hash(partial, expected)
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def check_upstream(data_dir, config, *, extract=False):
    """Check every archived source file, including configs and license."""
    upstream = config["upstream"]
    archive = data_dir / "hyena-dna-source.tar.gz"
    source_dir = data_dir / "upstream"
    check_hash(archive, upstream["archive_sha256"])
    prefix = "hyena-dna-" + upstream["revision"]
    with tarfile.open(archive, "r:gz") as tar:
        if extract and not source_dir.exists():
            with tempfile.TemporaryDirectory(dir=data_dir) as temporary:
                tar.extractall(temporary, filter="data")
                (Path(temporary) / prefix).rename(source_dir)
        hashes = {}
        for member in tar.getmembers():
            if not member.isfile():
                continue
            relative = Path(member.name).relative_to(prefix)
            path = source_dir / relative
            expected = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
            hashes[str(relative)] = check_hash(path, expected)
    return source_dir, hashes


def prepare(data_dir, config):
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in config["inputs"].items():
        download(spec["url"], data_dir / name, spec["sha256"])
    upstream = config["upstream"]
    download(
        "https://codeload.github.com/HazyResearch/hyena-dna/tar.gz/" + upstream["revision"],
        data_dir / "hyena-dna-source.tar.gz", upstream["archive_sha256"],
    )
    check_upstream(data_dir, config, extract=True)
    fasta = data_dir / "hg38.ml.fa"
    if not fasta.exists():
        partial = fasta.with_name(fasta.name + ".part")
        try:
            print("Extracting hg38.ml.fa", flush=True)
            with gzip.open(data_dir / "hg38.ml.fa.gz", "rb") as source, partial.open("wb") as target:
                shutil.copyfileobj(source, target, CHUNK)
            partial.replace(fasta)
        finally:
            partial.unlink(missing_ok=True)


def check_config(source_dir, config):
    """Check resolved settings against the pinned experiment and inherited YAML."""
    import yaml

    def read(relative):
        return yaml.safe_load((source_dir / relative).read_text())

    base = read("configs/dataset/hg38.yaml")
    experiment = read("configs/experiment/hg38/hg38_hyena.yaml")
    inherited = base | experiment["dataset"]
    # Resolve just the dataset's three interpolation expressions, without
    # evaluating unrelated model, scheduler or GPU-dependent Hydra expressions.
    for key in ("max_length_val", "max_length_test"):
        if inherited[key] != "${dataset.max_length}":
            raise ValueError(f"unexpected upstream interpolation for {key}")
        inherited[key] = inherited["max_length"]
    if inherited["batch_size_eval"] != "${eval:${.batch_size} * 2}":
        raise ValueError("unexpected upstream evaluation batch interpolation")
    inherited["batch_size_eval"] = 2 * inherited["batch_size"]
    # drop_last is HG38.__init__'s default, not configs/loader/default.yaml:
    # the upstream HG38 loader ignores **kwargs supplied by the Lightning runner.
    from src.dataloaders.genomics import HG38
    import inspect
    inherited["drop_last"] = inspect.signature(HG38).parameters["drop_last"].default
    for key, expected in config["dataset"].items():
        if inherited[key] != expected:
            raise ValueError(f"upstream dataset.{key}: {inherited[key]!r} != {expected!r}")
    pipeline = read("configs/pipeline/hg38.yaml")
    actual = {"loss": pipeline["task"]["loss"], "torchmetrics": pipeline["task"]["torchmetrics"],
              "monitor": pipeline["train"]["monitor"], "mode": pipeline["train"]["mode"]}
    if actual != config["evaluation"] or experiment["train"]["seed"] != config["seed"]:
        raise ValueError("upstream evaluation settings or seed changed")


def reopen_worker_fasta(worker_id):
    """Give each forked worker its own file position; upstream opens before fork."""
    import torch
    from pyfaidx import Fasta

    reader = torch.utils.data.get_worker_info().dataset.fasta
    filename = reader.seqs.filename
    reader.seqs.close()
    reader.seqs = Fasta(filename)


def load_hg38(data_dir, config, *, source_dir=None):
    """Use upstream HG38 with worker-local files; no local interval/token logic."""
    data_dir = Path(data_dir).resolve()
    source_dir = Path(source_dir or data_dir / "upstream").resolve()
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    from src.dataloaders.genomics import HG38
    if Path(sys.modules[HG38.__module__].__file__).resolve() != source_dir / "src/dataloaders/genomics.py":
        raise RuntimeError("another 'src' package shadows the pinned HyenaDNA source")
    check_config(source_dir, config)

    class WorkerLocalHG38(HG38):
        def _data_loader(self, *args, **kwargs):
            loader = super()._data_loader(*args, **kwargs)
            loader.worker_init_fn = reopen_worker_fasta
            return loader

    module = WorkerLocalHG38(bed_file=str(data_dir / "human-sequences.bed"),
                            fasta_file=str(data_dir / "hg38.ml.fa"), **config["dataset"])
    module.setup()
    return module


def audit_bed(path, chromosome_lengths):
    counts, bases = Counter(), Counter()
    with Path(path).open() as stream:
        for line, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(row) != 4:
                raise ValueError(f"BED row {line} must have four columns")
            chromosome, start, end, split = row
            start, end = int(start), int(end)
            if split not in SPLITS or not 0 <= start < end <= chromosome_lengths[chromosome]:
                raise ValueError(f"invalid BED row {line}: {row}")
            counts[split] += 1
            bases[split] += end - start
    if set(counts) != set(SPLITS):
        raise ValueError("BED must contain nonempty train, valid and test splits")
    return {split: {"intervals": counts[split], "bed_bases": bases[split]} for split in SPLITS}


def fingerprint(tensor):
    return hashlib.sha256(tensor.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def check_environment():
    """Fail before reading gigabytes if the isolated dependency lock is missing."""
    if platform.python_version() != "3.11.14":
        raise RuntimeError("hg38 verification requires Python 3.11.14; run bash experiments/prepare-hg38.sh")
    for name, version in re.findall(r"^([\w.-]+)==([^\s]+)",
                                    (ROOT / "requirements-hg38.lock").read_text(), re.MULTILINE):
        actual = importlib.metadata.version(name)
        if actual != version:
            raise RuntimeError(f"hg38 requires {name}=={version}, found {actual}; run prepare-hg38.sh")


def batch_and_serial(loader):
    """Read one worker batch and a serial oracle for the identical BED indices."""
    import torch

    before_iteration = torch.get_rng_state()
    x, y = next(iter(loader))
    after_iteration = torch.get_rng_state()
    # DataLoader consumes one RNG value for its worker base seed before
    # iterating the batch sampler. Restore RNG after recovering those indices.
    torch.set_rng_state(before_iteration)
    torch.empty((), dtype=torch.int64).random_()
    indices = next(iter(loader.batch_sampler))
    torch.set_rng_state(after_iteration)
    serial = [loader.dataset[index] for index in indices]
    return x, y, torch.stack([pair[0] for pair in serial]), torch.stack([pair[1] for pair in serial])


def audit_workers(data_dir, config):
    """Measure the original fork race and the worker-local fix at official shapes."""
    check_environment()
    import torch
    check_upstream(data_dir, config)
    module = load_hg38(data_dir, config)
    torch.set_num_threads(1)
    results = {"config": config, "runs": {}}
    try:
        for mode in ("upstream_shared_file", "worker_local_file"):
            runs = []
            for _ in range(2):
                torch.manual_seed(config["seed"])
                loader = module.train_dataloader()
                if mode == "upstream_shared_file":
                    loader.worker_init_fn = None
                x, y, sx, sy = batch_and_serial(loader)
                mismatches = int(((x != sx) | (y != sy)).any(dim=1).sum())
                runs.append({"batch_sha256": fingerprint(x), "serial_sha256": fingerprint(sx),
                             "mismatched_rows": mismatches, "batch_shape": list(x.shape)})
                print(f"{mode}: {mismatches}/{x.shape[0]} rows differ from serial reads", flush=True)
                if mode == "worker_local_file" and mismatches:
                    raise ValueError("worker-local FASTA reads differ from serial reads")
            results["runs"][mode] = runs
    finally:
        for dataset in (module.dataset_train, module.dataset_val, module.dataset_test):
            dataset.fasta.seqs.close()
    (data_dir / "worker-read-audit.json").write_text(json.dumps(results, indent=2) + "\n")


def smoke(module, splits, seed):
    """One real batch per upstream loader; uniform logits test metric plumbing."""
    import torch
    from src.tasks.metrics import cross_entropy
    from src.tasks.torchmetrics import Perplexity, NumTokens

    torch.manual_seed(seed)
    # This controls CPU smoke-test overhead only; there is no model training.
    torch.set_num_threads(1)
    report = {}
    loaders = (module.train_dataloader, module.val_dataloader, module.test_dataloader)
    for split, make_loader in zip(SPLITS, loaders):
        start = time.monotonic()
        loader = make_loader()
        if len(loader.dataset) != splits[split]["intervals"]:
            raise ValueError(f"upstream {split} length disagrees with BED")
        x, y, sx, sy = batch_and_serial(loader)
        if not torch.equal(x, sx) or not torch.equal(y, sy):
            raise ValueError(f"{split} worker batch differs from serial reads of the same BED indices")
        if x.shape != y.shape or x.shape[1] != module.max_length - 1:
            raise ValueError(f"unexpected {split} input/target shapes: {x.shape}, {y.shape}")
        if x.shape[0] != min(loader.batch_size, len(loader.dataset)):
            raise ValueError(f"unexpected {split} batch size")
        if not torch.equal(x[:, 1:], y[:, :-1]):
            raise ValueError(f"{split} targets are not shifted inputs")
        if not torch.all(y[:, -1] == module.tokenizer.eos_token_id):
            raise ValueError(f"{split} is missing EOS targets")
        logits = torch.zeros((*y.shape, module.vocab_size))
        loss = cross_entropy(logits, y)
        ppl, tokens = Perplexity(), NumTokens()
        ppl.update(logits, y, loss=loss)
        tokens.update(logits, y, loss=loss)
        if not math.isclose(ppl.compute().item(), module.vocab_size, rel_tol=1e-5):
            raise ValueError("uniform-logit perplexity check failed")
        if tokens.compute().item() != y.numel():
            raise ValueError("upstream token count disagrees with target size")
        samples = {}
        for index in (0, len(loader.dataset) - 1):
            sx, sy = loader.dataset[index]
            samples[str(index)] = {"input_sha256": fingerprint(sx), "target_sha256": fingerprint(sy)}
        report[split] = {
            "batch_shape": list(x.shape), "batches": len(loader),
            "input_sha256": fingerprint(x), "target_sha256": fingerprint(y),
            "samples": samples, "uniform_loss": loss.item(),
            "serial_match": True,
            "uniform_perplexity": ppl.compute().item(), "num_tokens": tokens.compute().item(),
            "seconds": time.monotonic() - start,
        }
        print(f"{split}: {len(loader.dataset):,} intervals; batch {list(x.shape)}; "
              f"uniform PPL {ppl.compute().item():.6f}", flush=True)
    return report


def verify(data_dir, config):
    started = time.monotonic()
    check_environment()
    files = {}
    for name, spec in config["inputs"].items():
        files[name] = {"sha256": check_hash(data_dir / name, spec["sha256"]),
                       "bytes": (data_dir / name).stat().st_size, "url": spec["url"]}
    source_dir, source_hashes = check_upstream(data_dir, config)
    fasta = data_dir / "hg38.ml.fa"
    # Compare against the verified gzip even when reusing an existing FASTA.
    with gzip.open(data_dir / "hg38.ml.fa.gz", "rb") as stream:
        extracted_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    files[fasta.name] = {"sha256": check_hash(fasta, extracted_hash), "bytes": fasta.stat().st_size}
    module = load_hg38(data_dir, config, source_dir=source_dir)
    try:
        splits = audit_bed(data_dir / "human-sequences.bed", module.dataset_train.fasta.chr_lens)
        batches = smoke(module, splits, config["seed"])
    finally:
        for dataset in (module.dataset_train, module.dataset_val, module.dataset_test):
            dataset.fasta.seqs.close()
    index = data_dir / "hg38.ml.fa.fai"
    files[index.name] = {"sha256": sha256(index), "bytes": index.stat().st_size}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "files": files, "upstream_source_sha256": source_hashes,
        "splits": splits, "smoke": batches,
        "tokenizer": {"vocab": module.tokenizer._vocab_str_to_int,
                      "padding_side": module.tokenizer.padding_side, "vocab_size": module.vocab_size},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}},
        "requirements_lock_sha256": sha256(ROOT / "requirements-hg38.lock"),
        "seconds": time.monotonic() - started,
        "evaluation_note": "Uniform logits verify upstream metric plumbing, not model quality. "
                           "test/loss is upstream metadata; use validation for model selection in this project.",
    }
    previous = data_dir / "manifest.json"
    if previous.exists():
        old = json.loads(previous.read_text())
        if old["config"] == config:
            for split in SPLITS:
                for key in ("input_sha256", "target_sha256", "samples"):
                    if old["smoke"][split][key] != batches[split][key]:
                        raise ValueError(f"{split} {key} changed from the previous preparation")
    temporary = data_dir / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    temporary.replace(previous)
    print(f"Verified hg38; provenance and smoke results: {previous}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/hg38")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-only", action="store_true", help="stdlib-only download and extraction")
    mode.add_argument("--verify-only", action="store_true", help="offline verification; no downloads")
    mode.add_argument("--audit-workers", action="store_true", help="diagnose original forked FASTA reads vs worker-local reads")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    data_dir = args.data_dir.resolve()
    if args.audit_workers:
        audit_workers(data_dir, config)
        return
    if not args.verify_only:
        prepare(data_dir, config)
    if not args.download_only:
        verify(data_dir, config)


if __name__ == "__main__":
    main()
