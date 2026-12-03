import pytest
import torch
from experiments.memory_preflight import stress_phases, failure_status


def test_default_stress_is_sixty_percent_with_warmed_revisit():
    phases = stress_phases()
    assert phases[0] == (.25, 320)
    assert max(rate for rate, _ in phases) == .6
    assert [count for rate, count in phases if rate == .6] == [80, 80]
    assert (.1, 80) in phases and (0., 20) in phases


def test_extreme_density_remains_explicitly_available():
    phases = stress_phases(1.)
    assert (.999, 80) in phases and (1., 80) in phases
    with pytest.raises(ValueError):
        stress_phases(1.1)


def test_only_preflight_oom_is_advisory():
    oom = torch.OutOfMemoryError('capacity exceeded')
    assert failure_status(oom, 'preflight') == 'warning_oom'
    assert failure_status(oom, 'profile') == 'oom'
    assert failure_status(oom, 'train') == 'oom'
    assert failure_status(RuntimeError('incorrect computation'), 'preflight') == 'error'


@pytest.mark.slow
def test_failed_diagnostic_input_is_drained_before_close(monkeypatch):
    from experiments.memory_preflight import finish_failed_input
    from types import SimpleNamespace
    calls=[]
    loader=SimpleNamespace(_pending=0)
    def consume():
        assert calls==['synchronize']
        calls.append('consume');loader._pending=None
    loader.mark_consumed=consume
    monkeypatch.setattr(torch.cuda,'synchronize',lambda:calls.append('synchronize'))
    finish_failed_input(loader)
    finish_failed_input(loader)
    assert calls==['synchronize','consume']
