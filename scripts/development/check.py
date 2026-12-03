"""Explicit development checks, including optional Compute Sanitizer."""
import argparse
import subprocess
import sys
from pathlib import Path

CASES = ('workspace_churn','backend_ownership','optimizer_pressure','variable_shapes','fusion_replay','sparse_fusion')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=CASES)
    p.add_argument('--sanitizer',action='store_true')
    a=p.parse_args()
    root=Path(__file__).resolve().parents[2]
    command=[sys.executable,'-m','pytest','-q','--strict-markers','-o','addopts=',str(root/'scripts/development'/f'{a.case}.py')]
    if a.sanitizer:
        command=['compute-sanitizer','--tool','memcheck','--target-processes','all','--error-exitcode','1',*command]
    return subprocess.call(['flock','/tmp/byte-gpu.lock',*command],cwd=root)

if __name__=='__main__':
    raise SystemExit(main())
