"""Runner outcomes must reflect executed coverage, not only pytest exit zero."""
from contextlib import nullcontext
import io
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest
from tests import check


def xml_report(path, outcomes):
    root = ET.Element('testsuites')
    suite = ET.SubElement(root, 'testsuite')
    for number, (gpu, outcome) in enumerate(outcomes):
        case = ET.SubElement(suite, 'testcase', name=f'test_{number}')
        props = ET.SubElement(case, 'properties')
        ET.SubElement(props, 'property', name='requires_cuda', value=str(gpu).lower())
        if outcome != 'passed':
            ET.SubElement(case, outcome)
    ET.ElementTree(root).write(path)


@pytest.mark.parametrize('tier,outcomes,expected_status,expected_code', [
    ('gpu', [(True, 'skipped')], 'unavailable', 3),
    ('extended', [(False, 'passed'), (True, 'skipped')], 'unavailable', 3),
    ('gpu', [(True, 'skipped'), (True, 'passed')], 'passed', 0),
    ('cpu', [(False, 'skipped')], 'unavailable', 3),
    ('cpu', [(False, 'passed')], 'passed', 0),
])
def test_runner_uses_executed_coverage_not_clean_exit(tmp_path, monkeypatch, tier, outcomes,
                                                     expected_status, expected_code):
    monkeypatch.setattr(check, 'ROOT', tmp_path)
    monkeypatch.setattr(check, 'version', lambda package: '2.15.0+cu132' if package == 'torch' else '3.9.0')
    monkeypatch.setattr(check, 'gpu_lock', lambda enabled: nullcontext(1234.))
    commands = []
    def popen(command, **kwargs):
        commands.append(command)
        xml = Path(next(arg.split('=', 1)[1] for arg in command if arg.startswith('--junitxml=')))
        xml_report(xml, outcomes)
        return SimpleNamespace(stdout=io.StringIO('mock pytest: clean exit\n'), wait=lambda: 0)
    monkeypatch.setattr(check.subprocess, 'Popen', popen)
    assert check.main([tier, 'cuda_runtime']) == expected_code
    report = json.loads(next((tmp_path / 'runs/checks').glob('*/report.json')).read_text())
    assert report['status'] == expected_status
    assert report['gpu_lock_wait_seconds'] == 1234.
    coverage = report['measurement']['coverage']
    assert coverage['executed'] == sum(outcome != 'skipped' for _, outcome in outcomes)
    assert coverage['gpu_skipped'] == sum(gpu and outcome == 'skipped' for gpu, outcome in outcomes)
    assert '-p' in commands[0] and 'tests.check' in commands[0]


def test_unavailable_prewarm_does_not_repeat_skipped_suite(tmp_path, monkeypatch):
    monkeypatch.setattr(check, 'ROOT', tmp_path)
    monkeypatch.setattr(check, 'version', lambda _: '2.15.0+cu132')
    monkeypatch.setattr(check, 'gpu_lock', lambda _: nullcontext(0.))
    calls = []
    def run(command, environment, logfile):
        calls.append(logfile)
        path = logfile.with_suffix('.xml')
        xml_report(path, [(True, 'skipped')])
        return dict(returncode=0, elapsed_seconds=.1, coverage=check.junit_coverage(path))
    monkeypatch.setattr(check, 'run', run)
    assert check.main(['gpu', 'cuda_runtime', '--prewarm']) == 3
    assert len(calls) == 1
    report = json.loads(next((tmp_path / 'runs/checks').glob('*/report.json')).read_text())
    assert report['status'] == 'prewarm_unavailable' and 'measurement' not in report


def test_missing_or_failed_report_never_passes(tmp_path):
    base = dict(returncode=0, coverage_error='no junit report')
    assert check.outcome(base, 'gpu') == ('reporting_error', 4)
    assert check.outcome(dict(base, returncode=1), 'gpu') == ('failed', 1)
    xml = tmp_path / 'results.xml'
    xml_report(xml, [(True, 'failure'), (False, 'error'), (False, 'skipped')])
    coverage = check.junit_coverage(xml)
    assert coverage == dict(total=3, executed=2, passed=0, failed=1, errors=1, skipped=1,
                            gpu_total=1, gpu_executed=1, gpu_passed=0, gpu_skipped=0)
    assert check.outcome(dict(returncode=0, coverage=coverage), 'extended') == ('failed', 1)


def test_junit_metadata_identifies_cuda_without_initializing_it():
    values = []
    class Item:
        user_properties = values
        def get_closest_marker(self, name): return None
        def iter_markers(self, name): return [SimpleNamespace(kwargs={'reason': 'requires CUDA'})]
    check.pytest_collection_modifyitems([Item()])
    assert values == [('requires_cuda', 'true')]
