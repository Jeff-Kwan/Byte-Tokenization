"""Explicit control tiers; tests use production compiler limits.

Large stress and sanitizer reproducers live in scripts/development. A small named set
of real CUDA controls forms the smoke tier; inexpensive mocked CUDA contracts are
CPU tests. This mapping never drops a collected test.
"""
import pytest
import torch

# Tiny reductions are considerably slower with the host's default thread count.
# This changes test scheduling, never the numerical/compile production contract.
torch.set_num_threads(1)

@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        tiers = [tier for tier in ('cpu', 'gpu_smoke', 'extended')
                 if item.get_closest_marker(tier)]
        if len(tiers) > 1:
            raise pytest.UsageError(f'{item.nodeid} has conflicting control tiers: {tiers}')
        if tiers:
            continue
        cuda_skip = any('cuda' in str(mark.kwargs.get('reason', '')).lower()
                        or 'gpu' in str(mark.kwargs.get('reason', '')).lower()
                        for mark in item.iter_markers('skipif'))
        tier = 'extended' if (cuda_skip or item.get_closest_marker('compile')
                               or item.get_closest_marker('slow')) else 'cpu'
        item.add_marker(getattr(pytest.mark, tier))


@pytest.fixture(autouse=True)
def cpu_never_initializes_cuda_or_compiles(request, monkeypatch):
    if request.node.get_closest_marker('cpu') is None:
        return
    # CPU controls exercise routing arithmetic through the exact undecorated
    # functions. CUDA smoke/extended checks cover their compiled wrappers.
    import model.route_dedup as route_dedup
    for name in ('first_occurrences', 'route_layout'):
        fn = getattr(route_dedup, name)
        monkeypatch.setattr(route_dedup, name, getattr(fn, '_torchdynamo_orig_callable', fn))
    def forbidden(*args, **kwargs):
        pytest.fail('CPU control attempted CUDA initialization or compilation; use an explicit GPU/extended tier')
    # PyTorch2.15's CPU AdamW health check otherwise asks the available CUDA
    # accelerator for its current stream, even with exclusively CPU parameters.
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch, 'compile', forbidden)
