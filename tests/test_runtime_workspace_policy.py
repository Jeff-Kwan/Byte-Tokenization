"""CPU-only static checks for the adopted 2.15 cuBLAS workspace default policy.

No CUDA, no model forward/backward, no capture. The launcher documents the 2.15 default
(cache off/0) but does not enforce it or set any workspace env var; these tests pin that
documented default/no-enforcement contract plus the environment decoding used by the
provenance record.
"""
from pathlib import Path

from cuda_runtime.runtime_identity import workspace_cache_setting


def test_launch_script_documents_default_policy_without_enforcement():
    script = Path('experiments/launch-pg19-128d-fusions.sh').read_text()
    # 2.15 defaults the cache off; the launcher documents that and sets nothing.
    assert 'TORCH_CUBLAS_WORKSPACE_CACHE' in script
    assert 'export TORCH_CUBLAS_WORKSPACE_CACHE' not in script
    assert 'refusing to run' not in script
    assert 'TORCH_CUBLAS_WORKSPACE_CACHE=0' not in script.replace(
        'TORCH_CUBLAS_WORKSPACE_CACHE=0 .venv', '')


def test_workspace_cache_decoding_matches_c10_check_env(monkeypatch):
    monkeypatch.delenv('TORCH_CUBLAS_WORKSPACE_CACHE', raising=False)
    assert workspace_cache_setting()['new_explicit_workspace_path'] is True
    for raw, enabled in (('0', False), ('1', True), ('true', True), ('false', False)):
        monkeypatch.setenv('TORCH_CUBLAS_WORKSPACE_CACHE', raw)
        setting = workspace_cache_setting()
        assert setting['caching_enabled'] is enabled
        assert setting['new_explicit_workspace_path'] is (not enabled)
    monkeypatch.setenv('TORCH_CUBLAS_WORKSPACE_CACHE', 'yes')
    setting = workspace_cache_setting()
    assert setting['caching_enabled'] is False  # invalid values keep the safe default
    assert setting['state'].startswith('invalid')
