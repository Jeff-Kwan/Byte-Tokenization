import numpy as np
import pytest

from experiments.analyze_checkpoint_timeline import confidence, lexical_flags, mask_summary


def test_confidence_handles_saturation_and_counts_disagreement():
    result = confidence(np.array([[0., 1000., -1000.]], dtype=np.float32))
    assert result['entropy_nats'] == pytest.approx(np.log(2)/3)
    assert result['expected_pairwise_disagreements'] == .5
    assert result['confident_fraction'] == pytest.approx(2/3)


def test_placement_counts_duplicate_routes_and_excludes_last_byte():
    raw = np.frombuffer(b'ab c!', dtype=np.uint8)
    flags = lexical_flags(raw)
    masks = np.array([[False, True, False, True, True]] * 3)
    report = mask_summary(masks, flags)
    assert report['emissions'] == 6
    assert report['positions'] == 12
    assert report['categories']['word_end'] == 6
    assert report['categories']['inside_word'] == 0
