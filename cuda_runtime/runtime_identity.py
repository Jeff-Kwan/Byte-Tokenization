"""Persisted runtime/backend provenance for reproducible failure diagnosis.

The original intermittent training failures did not record the runtime identity,
cuBLAS workspace mode, capture-stream ids or graph lifetimes that later diagnosis
needed. Every run now writes a `runtime.json` next to its config, and the opt-in
capture journal (`cuda_runtime.capture.capture_lifetime_journal`) records native
stream ids and graph capture/replay/reset/destroy events.

CPU-safe: no CUDA work is required to read the environment/flags, GPU fields are
only probed when CUDA is available, and `include_gpu=False`/`include_inductor=False`
keep tests fast. The record is cached per process; pass refresh=True to re-read.
"""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_TORCH_CUBLAS_WORKSPACE_CACHE = 'TORCH_CUBLAS_WORKSPACE_CACHE'
_CUBLAS_WORKSPACE_CONFIG = 'CUBLAS_WORKSPACE_CONFIG'
_TORCH_CUDNN_V8_API = 'TORCH_CUDNN_V8_API'

_cache = None


def _env(name):
    value = os.environ.get(name)
    return None if value is None else str(value)


def workspace_cache_setting(raw=None):
    """Decode TORCH_CUBLAS_WORKSPACE_CACHE the way c10::utils::check_env does.

    Returns {'raw', 'state', 'caching_enabled', 'new_explicit_workspace_path'}.
    '1'/'true' enable the legacy stream-keyed cache; '0'/'false' and unset keep
    the 2.15 explicit per-call workspace path. Unparsable values are treated like
    c10's invalid-env case (warning, no override -> caching disabled).
    """
    if raw is None:
        raw = _env(_TORCH_CUBLAS_WORKSPACE_CACHE)
    if raw is None:
        state = 'unset'
        enabled = False
    elif raw == '1' or raw.lower() == 'true':
        state = '1' if raw == '1' else 'true'
        enabled = True
    elif raw == '0' or raw.lower() == 'false':
        state = '0' if raw == '0' else 'false'
        enabled = False
    else:
        state = f'invalid:{raw}'
        enabled = False
    return dict(raw=raw, state=state, caching_enabled=enabled,
                new_explicit_workspace_path=not enabled)


def _git(repo):
    def run(*args):
        try:
            result = subprocess.run(['git', '-C', str(repo), *args],
                                    capture_output=True, text=True, timeout=10)
            return result.stdout.strip() if result.returncode == 0 else None
        except Exception:
            return None
    head = run('rev-parse', 'HEAD')
    short = run('rev-parse', '--short=12', 'HEAD')
    status = run('status', '--porcelain')
    return dict(head=head, short=short,
                dirty=bool(status) if status is not None else None,
                dirty_entries=(len(status.splitlines()) if status else 0))


def _driver_version():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version,name,memory.total,compute_cap',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return None


def _gpu(include_gpu):
    import torch
    if not include_gpu or not torch.cuda.is_available():
        return dict(available=False)
    try:
        properties = torch.cuda.get_device_properties(0)
        return dict(available=True, name=properties.name,
                    compute_capability=[properties.major, properties.minor],
                    total_memory_bytes=int(properties.total_memory),
                    device_count=torch.cuda.device_count(),
                    driver=_driver_version())
    except Exception as error:  # a broken/incomplete CUDA context must not mask the run
        return dict(available=True, probe_error=repr(error))


def _backends():
    import torch
    flags = dict(
        cudnn_enabled=bool(torch.backends.cudnn.enabled),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
        cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
        cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cuda_matmul_allow_bf16_reduced_precision_reduction=bool(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
        cuda_matmul_allow_fp16_reduced_precision_reduction=bool(
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
        float32_matmul_precision=str(torch.get_float32_matmul_precision()),
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
    )
    try:
        flags['preferred_blas_library'] = str(torch.backends.cuda.preferred_blas_library())
    except Exception:
        flags['preferred_blas_library'] = None
    return flags


def _inductor():
    try:
        from torch._inductor import config as inductor_config
        return dict(
            triton_cudagraphs=bool(inductor_config.triton.cudagraphs),
            triton_cudagraph_trees=bool(inductor_config.triton.cudagraph_trees),
            triton_cudagraph_skip_dynamic_graphs=bool(
                inductor_config.triton.cudagraph_skip_dynamic_graphs),
            triton_cudagraph_support_input_mutation=bool(
                inductor_config.triton.cudagraph_support_input_mutation),
            static_triton_launcher=bool(inductor_config.use_static_triton_launcher),
            fast_triton_launcher=bool(inductor_config.use_fast_triton_launcher),
        )
    except Exception as error:
        return dict(probe_error=repr(error))


def runtime_identity(*, include_gpu=True, include_inductor=True, refresh=False, repo=None):
    """Return a JSON-safe provenance record for the current process."""
    global _cache
    if _cache is not None and not refresh:
        return dict(_cache)
    import torch
    triton_version = None
    try:
        import triton
        triton_version = triton.__version__
    except Exception:
        pass
    identity = dict(
        created_utc=_utc_now(),
        host=platform.node(),
        python=sys.version,
        python_executable=sys.executable,
        platform=platform.platform(),
        torch=torch.__version__,
        torch_git_version=getattr(torch.version, 'git_version', None),
        torch_file=torch.__file__,
        torch_cuda=torch.version.cuda,
        cudnn_version=(torch.backends.cudnn.version()
                       if torch.backends.cudnn.is_available() else None),
        triton_version=triton_version,
        env=dict(
            TORCH_CUBLAS_WORKSPACE_CACHE=_env(_TORCH_CUBLAS_WORKSPACE_CACHE),
            CUBLAS_WORKSPACE_CONFIG=_env(_CUBLAS_WORKSPACE_CONFIG),
            TORCH_CUDNN_V8_API=_env(_TORCH_CUDNN_V8_API),
            CUBLASLT_WORKSPACE_SIZE=_env('CUBLASLT_WORKSPACE_SIZE'),
            TORCH_CUBLASLT_UNIFIED_WORKSPACE=_env('TORCH_CUBLASLT_UNIFIED_WORKSPACE'),
            PYTORCH_CUDA_ALLOC_CONF=_env('PYTORCH_CUDA_ALLOC_CONF'),
            CUDA_VISIBLE_DEVICES=_env('CUDA_VISIBLE_DEVICES'),
            TORCH_USE_CUDA_DSA=_env('TORCH_USE_CUDA_DSA'),
            CUDA_LAUNCH_BLOCKING=_env('CUDA_LAUNCH_BLOCKING'),
        ),
        cublas_workspace=workspace_cache_setting(),
        backends=_backends(),
        gpu=_gpu(include_gpu),
        git=_git(repo or REPO_ROOT),
    )
    if include_inductor:
        identity['inductor'] = _inductor()
    _cache = identity
    return dict(identity)


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def write_runtime_identity(directory, *, include_gpu=True, include_inductor=True,
                           refresh=True):
    """Write/refresh `runtime.json` in a run directory; returns the record."""
    identity = runtime_identity(include_gpu=include_gpu,
                                include_inductor=include_inductor, refresh=refresh)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'runtime.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)
    return identity
