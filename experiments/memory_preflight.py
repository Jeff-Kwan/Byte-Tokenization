"""Advisory hierarchy capacity checks; never intercept actual training errors."""
import torch


def stress_phases(rate=.6, hold=80):
    if not 0 < rate <= 1:
        raise ValueError('stress emission rate must be in (0, 1]')
    if hold < 72:
        raise ValueError('hold at least 72 calls to warm admission/cooldown')
    dense = [(rate, hold)] if rate < 1 else [(.999, hold), (1., hold)]
    return [(.25, 320), *dense, (.1, hold), *dense, (0., 20)]


def failure_status(error, check):
    if isinstance(error, torch.OutOfMemoryError):
        return 'warning_oom' if check == 'preflight' else 'oom'
    return 'error'


def finish_failed_input(loader):
    """Drain an aborted diagnostic step before closing its staged input.

    This is teardown only, never an optimizer/training retry.
    """
    if loader._pending is not None:
        torch.cuda.synchronize()
        loader.mark_consumed()
