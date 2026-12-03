"""Bounded controls: CPU <60s; one shared GPU workflow <600s, compilation included."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from importlib.metadata import version
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
BUDGETS={'cpu':60,'gpu':600}


def coverage(path):
    counts=dict(passed=0,failed=0,skipped=0)
    for case in ET.parse(path).getroot().iter('testcase'):
        key='skipped' if case.find('skipped') is not None else 'failed' if any(case.find(k) is not None for k in ('failure','error')) else 'passed'
        counts[key]+=1
    return counts


def run(tier):
    output=ROOT/'runs/checks'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+'-'+tier)
    output.mkdir(parents=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if tier=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    else:
        # Reuse compiler artifacts across calls. Cache misses/compilation still
        # count toward the deadline; there is never a separate prewarm pass.
        cache=ROOT/'.runtime/checks'/version('torch')
        env.setdefault('TORCHINDUCTOR_CACHE_DIR',str(cache/'inductor'))
        env.setdefault('TRITON_CACHE_DIR',str(cache/'triton'))
    command=[sys.executable,'-B','-m','pytest','-q','-s','-p','no:cacheprovider','-o','addopts=','-m',tier,'--tb=short',f'--junitxml={output}/results.xml']
    lock=open('/tmp/byte-gpu.lock','a') if tier=='gpu' else None
    if lock:fcntl.flock(lock,fcntl.LOCK_EX)
    print(f'{tier.upper()} controls: {BUDGETS[tier]}s deadline; log {output}/check.log',flush=True)
    started=time.perf_counter();timed_out=False
    try:
        with (output/'check.log').open('w') as log:
            worker=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            try:code=worker.wait(timeout=BUDGETS[tier])
            except subprocess.TimeoutExpired:
                timed_out=True;os.killpg(worker.pid,signal.SIGTERM)
                try:worker.wait(timeout=3)
                except subprocess.TimeoutExpired:os.killpg(worker.pid,signal.SIGKILL);worker.wait()
                code=2
            except BaseException:
                os.killpg(worker.pid,signal.SIGTERM);worker.wait();raise
    finally:
        if lock:lock.close()
    elapsed=time.perf_counter()-started
    try:counts=coverage(output/'results.xml')
    except (OSError,ET.ParseError):counts=dict(passed=0,failed=0,skipped=0)
    if not code and (not counts['passed'] or counts['skipped']):code=3
    status='timeout' if timed_out else 'passed' if code==0 else 'unavailable' if code==3 else 'failed'
    report=dict(tier=tier,status=status,elapsed_seconds=elapsed,budget_seconds=BUDGETS[tier],coverage=counts,command=command)
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print((output/'check.log').read_text(),end='')
    print(f'{tier.upper()} {status}: {elapsed:.2f}s; report {output}/report.json',flush=True)
    return code


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tier',nargs='?',choices=['cpu','gpu','all'],default='cpu')
    args=p.parse_args(argv)
    for tier in ('cpu','gpu') if args.tier=='all' else (args.tier,):
        code=run(tier)
        if code:return code
    return 0


if __name__=='__main__':raise SystemExit(main())
