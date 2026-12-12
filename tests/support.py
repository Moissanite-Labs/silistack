"""Test process controls. All paths are relative to the repository root."""

import os
from pathlib import Path
import resource
import subprocess
import sys

BUILD = Path("build")
CORPUS = Path("data/certificates.txt")
PY = [sys.executable, "-I", "-B"]
os.environ.update(TMPDIR=str(BUILD.resolve()), OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
                  ASAN_OPTIONS="halt_on_error=1:detect_leaks=1", UBSAN_OPTIONS="halt_on_error=1")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def run(*args, rejection=None):
    p = subprocess.run(args, capture_output=True, timeout=90)
    errors = p.stderr.decode("utf8", "replace")
    if rejection is None:
        valid = p.returncode == 0 and not errors
    else:
        valid = (p.returncode == 1 and not p.stdout and len(errors.splitlines()) == 1
                 and rejection in errors)
    check(valid and not any(s in errors for s in ("Sanitizer", "runtime error:", "Traceback")),
          f"unexpected status {p.returncode} for {args!r}\n{errors}{p.stdout[:160]!r}")
    return p.stdout


def report_peak(label):
    # On Linux RUSAGE_CHILDREN reports the largest child, in KiB.
    peak = max(resource.getrusage(who).ru_maxrss
               for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    check(peak < 250 * 1024, f"{label} exceeded RSS budget")
    print(f"{label} peak_rss_kib={peak}")
