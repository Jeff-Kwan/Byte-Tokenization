import numpy as np
import pytest
import torch

from experiments.tools.experiment import windows


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.slow
def test_byte_windows_preserve_integer_tokens(device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA transfer')
    stream = np.tile(np.arange(256, dtype=np.uint8), 4)
    starts = [0, 17, 263]
    actual = windows(stream, starts, 257, torch.device(device))
    expected = torch.tensor(np.stack([stream[s:s+257] for s in starts]), dtype=torch.long, device=device)
    assert actual.dtype == torch.long
    assert actual.device.type == device
    assert torch.equal(actual, expected)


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


@pytest.mark.compile
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA staging lifetime')
def test_pinned_staging_preserves_tokens_with_asynchronous_consumers():
    from experiments.tools.input_pipeline import PinnedWindowLoader
    stream=np.tile(np.arange(256,dtype=np.uint8),5)
    loader=PinnedWindowLoader(stream,3,257,'cuda')
    history=[]
    for index in range(8):
        starts=[index,17+index,263+index]
        tokens=loader.load(starts)
        # Queued consumers must finish before this staging slot is overwritten.
        history.append((tokens.clone(),windows(stream,starts,257,torch.device('cpu'))))
        loader.mark_consumed()
    loader.close()
    torch.cuda.synchronize()
    assert all(torch.equal(actual.cpu(),expected) for actual,expected in history)
