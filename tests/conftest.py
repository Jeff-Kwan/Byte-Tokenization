"""CPU arithmetic stays native; one explicit GPU workflow owns compilation."""
import pytest
import torch

# Tiny reductions are considerably slower with the host's default thread count.
# This changes test scheduling, never the numerical/compile production contract.
torch.set_num_threads(1)

@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker('gpu') is None:
            item.add_marker(pytest.mark.cpu)


@pytest.fixture(autouse=True)
def cpu_never_initializes_cuda_or_compiles(request, monkeypatch):
    if request.node.get_closest_marker('cpu') is None:
        return
    # CPU controls exercise routing arithmetic through the exact undecorated
    # functions. The shared GPU workflow covers the compiled wrappers.
    import model.runtime.route_dedup as route_dedup
    for name in ('first_occurrences', 'route_layout'):
        fn = getattr(route_dedup, name)
        monkeypatch.setattr(route_dedup, name, getattr(fn, '_torchdynamo_orig_callable', fn))
    def forbidden(*args, **kwargs):
        pytest.fail('CPU control attempted CUDA initialization or compilation; use the shared GPU workflow')
    # PyTorch2.15's CPU AdamW health check otherwise asks the available CUDA
    # accelerator for its current stream, even with exclusively CPU parameters.
    monkeypatch.setattr(torch.accelerator, 'is_available', lambda: False)
    monkeypatch.setattr(torch.cuda, '_lazy_init', forbidden)
    monkeypatch.setattr(torch, 'compile', forbidden)
