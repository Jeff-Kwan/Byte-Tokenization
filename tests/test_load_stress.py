"""The standalone load command has one warmed-cache stress schedule."""
import pytest
from diagnostics.stress_training import stress_phases


def test_warmed_dense_sparse_revisit_and_empty_routes():
    assert stress_phases(.5) == [(.25,320),(.5,80),(.1,80),(.5,80),(0.,20)]
    assert (1.,80) in stress_phases(1.)
    with pytest.raises(ValueError):stress_phases(.5,hold=10)
    with pytest.raises(ValueError):stress_phases(0)
