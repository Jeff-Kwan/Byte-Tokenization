"""Runner reporting and timeout logic without starting CUDA or another suite."""
import xml.etree.ElementTree as ET
from tests.check import coverage, BUDGETS


def test_coverage_counts_executed_checks(tmp_path):
    path=tmp_path/'cases.xml'
    path.write_text('<testsuite><testcase/><testcase><skipped/></testcase><testcase><failure/></testcase><testcase><error/></testcase></testsuite>')
    assert coverage(path)==dict(passed=1,failed=2,skipped=1)
    assert BUDGETS=={'cpu':60,'gpu':600}
