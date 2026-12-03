"""Run focused controls with visible timing budgets and serialized GPU work.

Examples: python -m scripts.check; python -m scripts.check gpu execution
          python -m scripts.check gpu pooling --prewarm
          python -m scripts.check extended hierarchy
Reports and compiler caches are ignored run artifacts, never source files.
"""
import argparse
from contextlib import contextmanager
import fcntl
from datetime import datetime, timezone
import json
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'execution': ['execution_contracts', 'residency', 'residency_cuda', 'bucket_demand',
                  'replay_policy', 'reward_admission', 'replay_budget', 'training_graph_lifetime',
                  'replay_diagnostic_hooks'],
    'backend': ['backend_lifetime', 'runtime_workspace_policy'],
    'global': ['global_attention', 'global_block_execution'],
    'baseline': ['compiled_baseline', 'variable_width_attention', 'optimizer', 'output_head'],
    'routing': ['policy_graph', 'routing_replay', 'routing', 'route_metadata', 'route_dedup',
                'emit_penalty', 'emission_ceiling', 'route_restore'],
    'pooling': ['pooling', 'mean_query_pool'],
    'fusion': ['compiled_film', 'co_modulation', 'slot_fusion', 'fusion_sparse_contract'],
    'hierarchy': ['hierarchy_protocol', 'unequal_width_hierarchy',
                  'expanded_middle', 'policy_graph', 'routing_replay', 'global_attention',
                  'global_block_execution'],
    'data': ['input_windows', 'book_windows', 'training_metrics', 'training_telemetry'],
}


def pytest_collection_modifyitems(items):
    """JUnit metadata from the runner's lightweight pytest plugin (no torch)."""
    for item in items:
        requires_cuda = (item.get_closest_marker('gpu_smoke') is not None or any(
            word in str(mark.kwargs.get('reason', '')).lower()
            for mark in item.iter_markers('skipif') for word in ('cuda', 'gpu')))
        item.user_properties.append(('requires_cuda', str(requires_cuda).lower()))


def junit_coverage(path):
    counts = dict(total=0, executed=0, passed=0, failed=0, errors=0, skipped=0,
                  gpu_total=0, gpu_executed=0, gpu_passed=0, gpu_skipped=0)
    for case in ET.parse(path).getroot().iter('testcase'):
        gpu = any(p.get('name') == 'requires_cuda' and p.get('value') == 'true'
                  for p in case.findall('./properties/property'))
        outcome = ('skipped' if case.find('skipped') is not None else
                   'errors' if case.find('error') is not None else
                   'failed' if case.find('failure') is not None else 'passed')
        counts['total'] += 1
        counts[outcome] += 1
        counts['executed'] += outcome != 'skipped'
        counts['gpu_total'] += gpu
        counts['gpu_executed'] += gpu and outcome != 'skipped'
        counts['gpu_passed'] += gpu and outcome == 'passed'
        counts['gpu_skipped'] += gpu and outcome == 'skipped'
    return counts


def outcome(result, tier):
    """A clean pytest exit without executed controls is not verification."""
    if result['returncode'] == 5:
        return 'unavailable', 5
    if result['returncode']:
        return 'failed', result['returncode']
    if result.get('coverage_error'):
        return 'reporting_error', 4
    coverage = result['coverage']
    if coverage['failed'] or coverage['errors']:
        return 'failed', 1
    needs_gpu = tier == 'gpu' or (tier == 'extended' and coverage['gpu_total'] > 0)
    if not coverage['executed'] or (needs_gpu and not coverage['gpu_executed']):
        return 'unavailable', 3
    return 'passed', 0


def run(command, environment, logfile):
    xml = logfile.with_suffix('.xml')
    command = [*command, f'--junitxml={xml}']
    start = time.perf_counter()
    with logfile.open('w') as log:
        worker = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in worker.stdout:
                print(line, end='', flush=True)
                log.write(line)
            status = worker.wait()
        except BaseException:
            worker.terminate()
            worker.wait()
            raise
    result = {'returncode': status, 'elapsed_seconds': time.perf_counter() - start,
              'log': str(logfile.relative_to(ROOT)), 'junit': str(xml.relative_to(ROOT))}
    try:
        result['coverage'] = junit_coverage(xml)
    except (OSError, ET.ParseError) as error:
        result['coverage_error'] = str(error)
    return result


@contextmanager
def gpu_lock(enabled):
    if not enabled:
        yield 0.
        return
    print('Waiting for exclusive GPU access (wait is excluded from the control budget).', flush=True)
    started = time.perf_counter()
    with open('/tmp/byte-gpu.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield time.perf_counter() - started
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tier', nargs='?', choices=['cpu', 'gpu', 'extended'], default='cpu')
    parser.add_argument('subsystem', nargs='?', choices=['all', *GROUPS], default='all')
    parser.add_argument('--prewarm', action='store_true',
                        help='explicitly run the selected GPU controls once before measuring')
    parser.add_argument('--cold', action='store_true',
                        help='use fresh isolated compiler caches; report cold GPU time separately')
    parser.add_argument('--list', action='store_true', help='collect selected controls without executing')
    args = parser.parse_args(argv)
    if args.cold and args.prewarm:
        parser.error('--cold and --prewarm are mutually exclusive')
    if args.tier == 'cpu' and (args.prewarm or args.cold):
        parser.error('CPU controls do not compile and need neither --cold nor --prewarm')
    selection = {'cpu': 'cpu', 'gpu': 'gpu_smoke', 'extended': 'cpu or gpu_smoke or extended'}[args.tier]
    command = [sys.executable, '-m', 'pytest', '-q', '--strict-markers', '-p', 'scripts.check', '-o', 'addopts=', '-m', selection,
               '--durations=8']
    if args.subsystem != 'all':
        command.extend(str(Path('tests') / ('test_' + name + '.py')) for name in GROUPS[args.subsystem])
    if args.list:
        command.append('--collect-only')
        return subprocess.call(command, cwd=ROOT)
    torch_version = version('torch')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output = ROOT / 'runs' / 'checks' / f'{stamp}-{args.tier}-{args.subsystem}'
    output.mkdir(parents=True)
    environment = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1')
    if args.tier == 'cpu':
        environment['CUDA_VISIBLE_DEVICES'] = ''
    else:
        # Never share compiler artifacts with another PyTorch release.
        cache = output / 'cold-cache' if args.cold else ROOT / '.runtime' / ('torch-' + torch_version.replace('+', '-'))
        environment.update(TORCHINDUCTOR_CACHE_DIR=str(cache / 'inductor'),
                           TRITON_CACHE_DIR=str(cache / 'triton'),
                           TORCH_EXTENSIONS_DIR=str(cache / 'torch_extensions'))
    budget = 60 if args.tier == 'cpu' else 180 if args.tier == 'gpu' and args.subsystem != 'all' and not args.cold else None
    print(f'Controls: tier={args.tier}, subsystem={args.subsystem}; '
          f'budget={budget if budget else "aggregate/extended/cold (reported separately)"} seconds', flush=True)
    report = dict(runtime={'torch': torch_version, 'triton': version('triton'),
                           'python': sys.version, 'executable': sys.executable}, tier=args.tier, subsystem=args.subsystem, command=command, budget_seconds=budget,
                  cache_state='fresh isolated' if args.cold else 'shared, not assumed warm',
                  compiler_cache=environment.get('TORCHINDUCTOR_CACHE_DIR'))
    with gpu_lock(args.tier != 'cpu') as lock_wait:
        report['gpu_lock_wait_seconds'] = lock_wait
        if args.tier != 'cpu':
            print(f'GPU access acquired after {lock_wait:.2f}s; running selected controls.', flush=True)
        if args.prewarm:
            print('Explicit cache preparation: running the same controls once; time reported separately.', flush=True)
            report['prewarm'] = run(command, environment, output / 'prewarm.log')
            preparation_status, preparation_code = outcome(report['prewarm'], args.tier)
            if preparation_code:
                report['status'] = 'prewarm_' + preparation_status
                (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
                print(f"Controls {report['status']}; report {output / 'report.json'}", flush=True)
                return preparation_code
            report['cache_state'] = 'selected controls explicitly prewarmed'
        report['measurement'] = run(command, environment, output / 'check.log')
        measured = report['measurement']
    report['within_budget'] = budget is None or measured['elapsed_seconds'] <= budget
    report['status'], status_code = outcome(measured, args.tier)
    if not status_code and not report['within_budget']:
        report['status'], status_code = 'over_budget', 2
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Controls {report['status']}: {measured['elapsed_seconds']:.2f}s; report {output / 'report.json'}", flush=True)
    if report['status'] == 'unavailable':
        print('No applicable controls executed. Use CPU controls, or explicitly select development-only extended checks when needed.', flush=True)
    # Budget failure is visible and nonzero; correctness checks are never cut short.
    return status_code


if __name__ == '__main__':
    raise SystemExit(main())
