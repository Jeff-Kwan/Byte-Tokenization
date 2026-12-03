"""Regression coverage for the reproduced cuBLAS-workspace CUDA-graph defect class.

The documented failure: a small BF16 GEMM forward/backward captured on a stream, then
an unrelated GEMM graph captured on the SAME stream, replayed, and retired with
``retire=collect`` (churn); replaying the first graph's backward then wrote through a
freed cached cuBLAS workspace. PyTorch 2.15's default explicit-per-call workspace
(graph-owned during capture) must keep the surviving graph's gradients correct.

Compile-marked and CUDA-only. Run at the authorized end-stage gate, never during
pruning. The legacy `TORCH_CUBLAS_WORKSPACE_CACHE=1` footgun is exercised in a
subprocess so it cannot contaminate the default-mode process.
"""
import gc
import os
import subprocess
import sys

import pytest
import torch

pytestmark = [pytest.mark.compile,
              pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA graph workspace')]

_RUNNER = r'''
import gc, torch
torch.manual_seed(23624)
torch.set_num_threads(1)
rows, width = 32768, 640
stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
x = torch.randn(rows, width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
w = torch.randn(width, width, device='cuda', dtype=torch.bfloat16, requires_grad=True)
with torch.cuda.stream(stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
    outputs = (x @ w,)
    cotangents = tuple(torch.ones_like(o) / o.numel() for o in outputs)
    reference = tuple(v.detach().clone() for v in torch.autograd.grad(outputs, (x, w), cotangents))
    del outputs
torch.cuda.synchronize()
pool = torch.cuda.graph_pool_handle()
fg, bg = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
with torch.cuda.graph(fg, stream=stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
    outputs = (x @ w,)
with torch.cuda.graph(bg, stream=stream), torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
    gradients = torch.autograd.grad(outputs, (x, w), cotangents)
for _ in range(2):
    left = torch.zeros(rows, width, device='cuda', dtype=torch.bfloat16)
    right = torch.zeros(width, width, device='cuda', dtype=torch.bfloat16)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = left @ right
        churn = torch.cuda.CUDAGraph()
        with torch.cuda.graph(churn, stream=stream):
            out = left @ right
        churn.replay()
    torch.cuda.synchronize()
    del churn, out, warm, left, right
    gc.collect(); torch.cuda.empty_cache()
fg.replay(); torch.cuda.synchronize()
bg.replay(); torch.cuda.synchronize()
for actual, expected in zip(gradients, reference):
    torch.testing.assert_close(actual, expected, rtol=.02, atol=2e-5)
print('PASS')
'''


def _run(env_overrides):
    env = dict(os.environ)
    env.pop('TORCH_CUBLAS_WORKSPACE_CACHE', None)
    env.pop('CUBLAS_WORKSPACE_CONFIG', None)
    env.update(env_overrides)
    return subprocess.run([sys.executable, '-c', _RUNNER], capture_output=True, text=True,
                          env=env, timeout=900)


@pytest.mark.skipif(torch.__version__.split('+')[0] < '2.15.0',
                    reason='defect class is repaired by the 2.15 explicit workspace policy')
def test_default_and_zero_modes_keep_surviving_graph_gradients():
    for overrides in ({}, {'TORCH_CUBLAS_WORKSPACE_CACHE': '0'}):
        result = _run(overrides)
        assert result.returncode == 0, (overrides, result.stdout[-2000:], result.stderr[-4000:])
        assert 'PASS' in result.stdout


@pytest.mark.skipif(torch.__version__.split('+')[0] < '2.15.0',
                    reason='legacy path only reachable on 2.15 via the explicit env override')
def test_cache_enabled_negative_control_is_recorded():
    # The legacy path is a footgun: record whether it still corrupts/faults rather than
    # asserting one specific failure mode (the fault is intermittent; task-2 repeats and
    # Compute Sanitizer measured it). A clean run is skipped, not silently passed.
    result = _run({'TORCH_CUBLAS_WORKSPACE_CACHE': '1'})
    if result.returncode == 0:
        pytest.skip('legacy cached path did not fault in this run (intermittent by nature)')
    assert result.returncode in (1, 134, 139, -6), (result.returncode, result.stderr[-2000:])
