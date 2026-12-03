import numpy as np
import pytest
import torch

from experiments.tools.experiment import windows


def test_staging_cpu_exact_order_capacity_and_reuse():
    from experiments.tools.input_pipeline import PinnedWindowLoader
    stream=np.tile(np.arange(256,dtype=np.uint8),5)
    loader=PinnedWindowLoader(stream,3,257,'cpu')
    for starts,length in [([0,17,263],257),([22,531],128),([4,39,220],257),([99],17),([80,300],256)]:
        actual=loader.load(starts,length)
        expected=windows(stream,starts,length,torch.device('cpu'))
        assert actual.dtype==torch.long and torch.equal(actual,expected)
        with pytest.raises(RuntimeError,match='mark_consumed'):loader.load(starts,length)
        loader.mark_consumed()
    with pytest.raises(ValueError):loader.load([0],258)
    with pytest.raises(ValueError):loader.load([1200],257)
    loader.close()
    with pytest.raises(RuntimeError,match='closed'):loader.load([0],1)
