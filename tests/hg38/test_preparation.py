"""Run in the isolated hg38 environment: pytest --confcutdir=tests/hg38 tests/hg38."""
import importlib.metadata
import io
import json
import tarfile

import pytest

from experiments.prepare_hg38 import (
    CONFIG, ROOT, audit_bed, check_upstream, download, load_hg38, reopen_worker_fasta, sha256,
)


def test_download_checks_existing_files_and_does_not_publish_corruption(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"official input\n")
    destination = tmp_path / "download"
    download(source.as_uri(), destination, sha256(source))
    # Reuse is offline, even if the original source is unavailable.
    source.unlink()
    download(source.as_uri(), destination, sha256(destination))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download(source.as_uri(), destination, "0" * 64)
    assert destination.read_bytes() == b"official input\n"
    source.write_bytes(b"corrupt download")
    destination.unlink()
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        download(source.as_uri(), destination, "0" * 64)
    assert not destination.exists()
    assert not (tmp_path / "download.part").exists()


def test_bed_audit_preserves_assignments_and_rejects_invalid_intervals(tmp_path):
    bed = tmp_path / "splits.bed"
    bed.write_text("chr1\t0\t12\ttrain\nchr1\t10\t12\tvalid\nchr1\t0\t2\ttest\n")
    assert audit_bed(bed, {"chr1": 12}) == {
        "train": {"intervals": 1, "bed_bases": 12},
        "valid": {"intervals": 1, "bed_bases": 2},
        "test": {"intervals": 1, "bed_bases": 2},
    }
    bed.write_text("chr1\t0\t13\ttrain\n")
    with pytest.raises(ValueError, match="invalid BED row"):
        audit_bed(bed, {"chr1": 12})


def test_source_extraction_and_verification_reject_edited_upstream(tmp_path):
    archive = tmp_path / "hyena-dna-source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("hyena-dna-revision/src/loader.py")
        contents = b"# original source\n"
        member.size = len(contents)
        tar.addfile(member, io.BytesIO(contents))
    config = {"upstream": {"revision": "revision", "archive_sha256": sha256(archive)}}
    source, hashes = check_upstream(tmp_path, config, extract=True)
    assert hashes == {"src/loader.py": sha256(source / "src/loader.py")}
    (source / "src/loader.py").write_text("# edited source\n")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        check_upstream(tmp_path, config)


@pytest.fixture
def official_module(tmp_path):
    source = ROOT / "data/hg38/upstream"
    try:
        compatible = importlib.metadata.version("transformers") == "4.26.1"
        importlib.metadata.version("pyfaidx")
    except importlib.metadata.PackageNotFoundError:
        compatible = False
    if not compatible or not source.exists():
        pytest.skip("run prepare-hg38.sh, then use its isolated environment")
    (tmp_path / "hg38.ml.fa").write_text(">chr1\nACGTNACGTNAC\n")
    (tmp_path / "human-sequences.bed").write_text(
        "chr1\t0\t12\ttrain\nchr1\t10\t12\tvalid\nchr1\t0\t2\ttest\n"
    )
    module = load_hg38(tmp_path, json.loads(CONFIG.read_text()), source_dir=source)
    yield module
    for dataset in (module.dataset_train, module.dataset_val, module.dataset_test):
        dataset.fasta.seqs.close()


def test_official_module_token_ids_splits_and_shift(official_module):
    module = official_module
    assert module.vocab_size == 12
    assert module.tokenizer._vocab_str_to_int == {
        "[CLS]": 0, "[SEP]": 1, "[BOS]": 2, "[MASK]": 3,
        "[PAD]": 4, "[RESERVED]": 5, "[UNK]": 6,
        "A": 7, "C": 8, "G": 9, "T": 10, "N": 11,
    }
    for split, loader in zip(("train", "valid", "test"),
                             (module.train_dataloader(), module.val_dataloader(), module.test_dataloader())):
        assert loader.dataset.df["split"].tolist() == [split]
        assert loader.batch_size == (256 if split == "train" else 512)
        assert loader.num_workers == 12
        assert loader.worker_init_fn is reopen_worker_fasta
        x, y = loader.dataset[0]
        expected = [4] * 1011 + [7, 8, 9, 10, 11, 7, 8, 9, 10, 11, 7, 8, 1]
        assert x.tolist() == expected[:-1]
        assert y.tolist() == expected[1:]


def test_upstream_truncation_boundary_padding_and_optional_n_replacement(official_module):
    module = official_module
    # Exercise shorter windows using the exact upstream class and tokenizer.
    train = module.dataset_train
    valid = module.dataset_val
    train.max_length = train.pad_max_length = 8
    valid.max_length = valid.pad_max_length = 8
    x, y = train[0]
    assert x.tolist() == [7, 8, 9, 10, 11, 7, 8]
    assert y.tolist() == [8, 9, 10, 11, 7, 8, 1]
    x, y = valid[0]
    assert x.tolist() == [4, 4, 9, 10, 11, 7, 8]
    assert y.tolist() == [4, 9, 10, 11, 7, 8, 1]
    train.replace_N_token = True
    x, y = train[0]
    assert x.tolist() == [7, 8, 9, 10, 4, 7, 8]
    assert y.tolist() == [8, 9, 10, 4, 7, 8, 1]
    train.replace_N_token = False
    train.add_eos = False
    assert train[0][1].tolist() == [8, 9, 10, 11, 7, 8, 9]


def test_worker_initializer_reopens_fasta_without_changing_samples(official_module, monkeypatch):
    import torch
    from types import SimpleNamespace

    dataset = official_module.dataset_train
    expected_x, expected_y = dataset[0]
    inherited_file = dataset.fasta.seqs.faidx.file
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: SimpleNamespace(dataset=dataset))
    reopen_worker_fasta(0)
    assert inherited_file.closed
    assert dataset.fasta.seqs.faidx.file is not inherited_file
    x, y = dataset[0]
    assert torch.equal(x, expected_x)
    assert torch.equal(y, expected_y)
