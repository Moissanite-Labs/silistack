#!/usr/bin/env python3
"""Rebuild locally, replay in fresh directories, and compare every certificate byte."""

import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from flashkv.native import cpu_avx512, dispatch, require

MODES = [[], ["-O"], ["-W", "error"], ["-O", "-W", "error"]]


def run(cmd, cwd, **extra):
    env = dict(os.environ, **extra)
    result = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, check=True)
    return result.stdout


def replay():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", WEIGHTS="0",
                      ASAN_OPTIONS="detect_leaks=1:halt_on_error=1",
                      UBSAN_OPTIONS="halt_on_error=1")
    for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES"):
        os.environ.pop(key, None)
    expected = {name: (ROOT / "results" / f"{name}.json").read_bytes()
                for name in ("exact", "native", "mutations")}
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        shutil.copytree(ROOT / "csrc", base / "csrc")
        shutil.copyfile(ROOT / "Makefile", base / "Makefile")
        run(["make", "-s", "-j1", "all", "build/bench"], base)
        native, san, scalar = [base / "build" / f for f in ("native", "sanitize", "scalar")]
        hardware = cpu_avx512()
        mode = dispatch(native)
        require(mode == dispatch(san) and dispatch(scalar) == "scalar", "dispatch mismatch")
        if hardware is not None:
            require(hardware == (mode == "avx512f"), "cpuinfo and runtime disagree")
        print("cpuinfo avx512f", hardware, "runtime", mode, "forced fallback scalar", flush=True)
        baseline = None
        for i, (flags, exe) in enumerate(zip(MODES, (native, san, scalar, native), strict=True)):
            folder = base / str(i)
            for package in ("flashkv", "scripts", "tests", "csrc"):
                shutil.copytree(ROOT / package, folder / package, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copyfile(ROOT / "certify.py", folder / "certify.py")
            cmd = [sys.executable, "-I", "-B", *flags]
            tests = run([*cmd, "scripts/tests.py"], folder, KV_PROGRAM=str(exe))
            require(tests.endswith(b"tests, 0 skipped\n"), tests)
            pure = run([*cmd, "certify.py"], folder)
            actual = run([*cmd, "certify.py", "--native", exe], folder)
            mutants = run([*cmd, "scripts/mutate.py", "--python"], folder)
            require(pure == expected["exact"] and actual == expected["native"], "stale results")
            require(json.loads(mutants)["killed"]["python"] == json.loads(expected["mutations"])["distinct"],
                    "mutation count mismatch")
            algebra = run([*cmd, "scripts/exact_mutations.py"], folder)
            require(algebra == (ROOT / "results/exact_mutations.json").read_bytes(), "algebra edits")
            current = tests + pure + actual + mutants + algebra
            if baseline is None:
                baseline = current
            require(current == baseline, "non-identical replay")
            print(i+1, flags, exe.name, hashlib.sha256(current).hexdigest(), flush=True)
        print("checking paired source edits", flush=True)
        summary = run([sys.executable, "-I", "-B", "-W", "error", "scripts/mutate.py"], ROOT)
        require(summary == expected["mutations"], "mutation discrepancy")
        print(summary.decode().strip())
        vector = run([sys.executable, "-I", "-B", "-W", "error", "scripts/vector_mutations.py"], ROOT)
        if mode == "avx512f":
            require(vector == (ROOT / "results/vector_mutations.json").read_bytes(), "vector edits")
        print(vector.decode().strip())
        run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], ROOT)
    rss = max(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF,
                                                           resource.RUSAGE_CHILDREN))
    print("manifest OK, peak process RSS (KiB)", rss)
    require(rss < 250 * 1024, "memory limit exceeded")


if __name__ == "__main__":
    replay()
