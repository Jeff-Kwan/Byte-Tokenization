"""Runner reporting and timeout logic without starting CUDA or another suite."""
import xml.etree.ElementTree as ET
from tests.check import coverage, BUDGETS


def test_coverage_counts_executed_checks(tmp_path):
    path=tmp_path/'cases.xml'
    path.write_text('<testsuite><testcase/><testcase><skipped/></testcase><testcase><failure/></testcase><testcase><error/></testcase></testsuite>')
    assert coverage(path)==dict(passed=1,failed=2,skipped=1)
    assert BUDGETS=={'cpu':60,'gpu':600}


def test_provenance_queries_do_not_share_stale_options(monkeypatch):
    from experiments.tools import provenance
    import torch
    monkeypatch.setattr(torch.backends.cudnn,'version',lambda:'test')
    monkeypatch.setattr(provenance, '_gpu', lambda enabled: dict(available=enabled))
    monkeypatch.setattr(provenance, '_git', lambda repo: dict(root=str(repo)))
    monkeypatch.setattr(provenance, '_inductor', lambda: dict(enabled=True))
    a=provenance.runtime_identity(include_gpu=False,include_inductor=False,repo='first')
    b=provenance.runtime_identity(include_gpu=True,include_inductor=True,repo='second')
    assert not a['gpu']['available'] and 'inductor' not in a
    assert b['gpu']['available'] and b['inductor']['enabled'] and b['git']['root']=='second'
