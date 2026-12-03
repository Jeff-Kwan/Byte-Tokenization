from types import SimpleNamespace

import numpy as np

from experiments.tools.experiment import book_windows, training_batches


def test_training_discards_tails_and_partial_batch_but_validation_keeps_bytes(tmp_path):
    # Includes an empty book, a short book, and books with exact/full-plus-tail lengths.
    boundaries = np.array([0, 0, 3, 15, 23, 33])
    np.save(tmp_path / "train_offsets.npy", boundaries)
    full = book_windows(tmp_path, "train", 33, 4, drop_tails=True)
    assert full == {3: 4, 7: 4, 11: 4, 15: 4, 19: 4, 23: 4, 27: 4}
    config = SimpleNamespace(epochs=2, batch_size=3, drop_book_tails=True)
    batches = list(training_batches(config, None, np.random.default_rng(7), list(full)))
    assert len(batches) == 4
    for start in (0, 2):
        selected = [offset for batch in batches[start:start + 2] for offset in batch]
        assert len(selected) == len(set(selected)) == 6
        assert set(selected).issubset(full)
    complete = book_windows(tmp_path, "train", 33, 4)
    assert sum(complete.values()) == 33
    assert complete[0] == 3 and complete[31] == 2
