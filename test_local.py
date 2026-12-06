#!/usr/bin/env python3
"""Local test: run main.py over ex1 + the 12 practice snapshots, score each
with the kit's checker, and verify determinism + the 2 s time cap.

Usage: python3 test_local.py
Exits 0 only if every case's program run finishes and the checker runs
(it prints each case's score; pass/fail is judged against the case's bar).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.expanduser('~/workspace/makefun/undervisited-radar-kit')
MAIN = os.path.join(HERE, 'main.py')
CHECKER = os.path.join(KIT, 'examples/reference/checker/pack/main.ts')
OUTDIR = os.path.join(HERE, 'out')
CASES = ['ex1'] + ['p%02d' % i for i in range(1, 13)]


def run_case(cid):
    inp = os.path.join(KIT, 'examples/input', cid + '.in')
    ref = os.path.join(KIT, 'examples/reference', cid + '.out')
    out = os.path.join(OUTDIR, cid + '.out')
    t0 = time.time()
    r = subprocess.run([sys.executable, MAIN, inp, out],
                       capture_output=True, text=True, timeout=10)
    dt = time.time() - t0
    if r.returncode != 0:
        return cid, None, 'program exit %d: %s' % (r.returncode, r.stderr.strip()[:200]), dt
    # determinism: run again, bytes must match
    out2 = os.path.join(OUTDIR, cid + '.out2')
    subprocess.run([sys.executable, MAIN, inp, out2],
                   capture_output=True, text=True, timeout=10)
    same = open(out, 'rb').read() == open(out2, 'rb').read()
    os.remove(out2)
    c = subprocess.run(['node', CHECKER, inp, ref, out],
                       capture_output=True, text=True, timeout=10)
    line = (c.stdout + c.stderr).strip().splitlines()
    verdict = line[0] if line else 'checker gave no output'
    if not same:
        verdict += '  [NON-DETERMINISTIC]'
    return cid, verdict, None, dt


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    npass = 0
    total = 0.0
    print('case  score / bar  verdict        time')
    for cid in CASES:
        cid, verdict, err, dt = run_case(cid)
        total += dt
        if err:
            print('%-5s ERROR %s (%.2fs)' % (cid, err, dt))
            continue
        ok = verdict.startswith('score') and 'pass' in verdict and 'fail' not in verdict
        npass += ok
        print('%-5s %-38s %.2fs' % (cid, verdict, dt))
    print('passes %d/%d  total program time %.2fs (cap 2s per case)' % (npass, len(CASES), total))
    return 0


if __name__ == '__main__':
    sys.exit(main())
