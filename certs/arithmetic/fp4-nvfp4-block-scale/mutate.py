"""Run source mutants in isolated copies and challenge the native vector reader."""

import argparse
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PYTHON = [sys.executable, "-I", "-B", "-W", "error"]


def edit(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"stale mutation site {old!r}")
    return source.replace(old, new)


def expect_failure(cmd, reason):
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 1 or reason not in result.stderr:
        raise RuntimeError(f"expected rejection for {reason!r}, got {result}")


def producer(tmp):
    # Each mutant writes its own valid manifest. The verifier has no access
    # to the baseline dataset here and must find a mathematical disagreement.
    shutil.copyfile("verify.py", tmp / "verify.py")
    src = Path("generate.py").read_text()
    faults = [
        ("i % 2))", "1 - i % 2))", "probe code"),
        ("peak / 2688", "peak / 2687", "global scale"),
        ("high << 4", "high << 3", "packed code"),
        ("a + b, a - b", "a + b, b - a", "rotation input/output"),
        ("exponent, -126", "exponent, -125", "binary32 rounding"),
    ]
    for old, new, reason in faults:
        path = tmp / "generate.py"
        path.write_text(edit(src, old, new))
        subprocess.run([*PYTHON, path], check=True)
        expect_failure([*PYTHON, tmp / "verify.py"], "Rejection: " + reason)
    return len(faults)


def kernels(tmp, cc):
    # Force the portable path so every fault is exercised even without SIMD.
    src = Path("native/engine.c").read_text()
    faults = [
        ("a > 20*s", "a >= 20*s"),
        ("x < 0 ? 8u", "x > 0 ? 8u"),
        ("q2[packed[i/2] >> 4]", "q2[packed[i/2] & 15]"),
        ("v[j+d] = lo - hi", "v[j+d] = hi - lo"),
    ]
    for old, new in faults:
        path = tmp / "engine.c"
        path.write_text(edit(src, old, new))
        binary = tmp / "mutant"
        subprocess.run([*cc, "-DFP4_SCALAR_ONLY", "-Inative", "-O1", path,
                        "native/bench.c", "native/check.c", "-o", binary], check=True)
        expect_failure([binary], "scalar verification failed")
    return len(faults)


def vectors(tmp):
    line = Path("build/vectors.txt").read_bytes().splitlines(keepends=True)[0]
    path = tmp / "fault.txt"
    cmd = ["build/verifier", "--vectors", path]
    bad = [b"", line[:-1], line + b"\x00", line + b"\n", b"0" + line,
           b"17" + line[2:], b"16 -1 " + line[5:], b"16 1048577 " + line[5:],
           line[:-2] + b"z\n", b"1" * 512 + b"\n"]
    for contents in bad:
        path.write_bytes(contents)
        expect_failure(cmd, "invalid vector stream")
    path.write_bytes(line[:-2] + (b"1" if line[-2:-1] == b"0" else b"0") + b"\n")
    expect_failure(cmd, "external vector 1 disagrees")
    return len(bad) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--flags", required=True)
    args = parser.parse_args()
    cc = shlex.split(args.compiler) + shlex.split(args.flags)
    with tempfile.TemporaryDirectory(dir="build") as work:
        tmp = Path(work)
        p = producer(tmp)
        c = kernels(tmp, cc)
        v = vectors(tmp)
    print(f"PASS source_mutants_rejected python={p} c={c} vector_faults_rejected={v}")


if __name__ == "__main__":
    main()
