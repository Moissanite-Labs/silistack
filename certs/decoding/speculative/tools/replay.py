"""Rebuild and compare proof and mutation outputs in three fresh directories."""

import hashlib
import os
import resource
import select
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("Makefile", "certify.py", "csrc", "speculative_certs", "tests", "tools")
PORTABLE = ("certificate.json", "tests.txt", "paired.json", "rational.json")
LOCAL = ("native.txt", "scalar.txt", "sanitize.txt", "vector.json")
MODES = ("-I -B", "-I -O -B", "-I -B -W error")
LIMIT = 250 * 1024


def rss_tree(pid):
    """Single sample in KiB. Includes shared pages once per process."""
    try:
        status = Path(f"/proc/{pid}/status").read_text().splitlines()
        rss = next((int(s.split()[1]) for s in status if s.startswith("VmRSS:")), 0)
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    except (FileNotFoundError, ProcessLookupError):
        return 0
    return rss + sum(rss_tree(int(child)) for child in children)


def run(mode, work):
    for name in SOURCES:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, work / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copyfile(src, work / name)
    env = {"PATH": os.environ["PATH"], "HOME": str(work), "TMPDIR": str(work),
           "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "WEIGHTS": "0",
           "LC_ALL": "C"}
    peak = 0
    timer = select.poll()
    with (work / "run.log").open("wb") as log:
        with subprocess.Popen(["make", "-s", "collect", f"PY={sys.executable} {mode}"],
                              cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            while proc.poll() is None:
                peak = max(peak, rss_tree(os.getpid()))
                timer.poll(20)
    if proc.returncode:
        raise RuntimeError((work / "run.log").read_text())
    output = {name: (work / "build" / name).read_bytes() for name in PORTABLE + LOCAL}
    output["run.log"] = (work / "run.log").read_bytes()
    # Only compare host-dependent records when the dispatch capability matches.
    same_backend = output["native.txt"].split()[:2] == (ROOT / "results/native.txt").read_bytes().split()[:2]
    for name in PORTABLE + (LOCAL if same_backend else ()):
        if output[name] != (ROOT / "results" / name).read_bytes():
            raise RuntimeError(f"published record differs: {name}")
    return output, peak


def main():
    reference, peak = None, 0
    for mode in MODES:
        with tempfile.TemporaryDirectory() as folder:
            records, observed = run(mode, Path(folder))
        peak = max(peak, observed)
        if reference is None:
            reference = records
        if records != reference:
            raise RuntimeError(f"nonidentical replay under {mode}")
        digest = hashlib.sha256()
        for name, data in sorted(records.items()):
            digest.update(name.encode() + b"\0" + len(data).to_bytes(8, "big") + data)
        print(f"{mode} sha256={digest.hexdigest()}", flush=True)
    largest = max(resource.getrusage(who).ru_maxrss for who in
                  (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    print(f"peak_process_kib={largest} sampled_tree_kib={peak}")
    if max(peak, largest) >= LIMIT:
        raise RuntimeError("memory budget exceeded")


if __name__ == "__main__":
    main()
