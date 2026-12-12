"""Regenerate, compare verified digests byte for byte, exercise all dispatch modes."""

import ast
import hashlib
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory


CORPUS = Path("data/certificates.txt")
MODES = [["-I", "-B"], ["-I", "-O", "-B"],
         ["-I", "-B", "-W", "error"], ["-I", "-O", "-B", "-W", "error"]]


def run(args):
    result = subprocess.run(args, capture_output=True)
    if result.returncode or result.stderr:
        raise ValueError(f"failed {args}, status {result.returncode}, {result.stderr!r}")
    return result.stdout


def digest(data):
    return (hashlib.sha256(data).hexdigest() + "\n").encode("ascii")


def check_digest(args, data):
    if run(args) != digest(data):
        raise ValueError(f"digest mismatch for {args}")


def padding_cases(data):
    # Vary weights in four unconstrained records without affecting any claim.
    # Exercise both SHA padding branches, including an exact block boundary.
    rest = data.split(b"\n", 4)[4]
    for residue in (55, 56, 63, 0):
        line = b"OBS 1 0 1 1 1 0 0\n"
        extra = (residue - len(rest) - 4 * len(line)) % 64
        first = b""
        for _ in range(4):
            count = min(extra, 18)
            first += b"OBS 1 0 1 1" + b"0" * count + b" 1 0 0\n"
            extra -= count
        if len(first + rest) % 64 != residue:
            raise ValueError("padding test construction")
        yield first + rest


def check_measurements():
    """Recompute the archived medians, matrix bandwidths and speedup ratios."""
    def rounded(x, y):
        milli = (1000 * x + y // 2) // y
        return f"{milli // 1000}.{milli % 1000:03d}"

    lines = iter(Path("results/benchmark.txt").read_text("ascii").splitlines())
    if next(lines) != "avx512f=1 forced_scalar=0 kernels=4":
        raise ValueError("benchmark dispatch")
    for n in (1024, 2048, 4096):
        med = {}
        for name in ("dense_scalar", "sparse_scalar", "dense_avx512f", "sparse_avx512f"):
            fields = dict(word.split("=") for word in next(lines).split())
            times = sorted(map(int, fields["ns"].split(",")))
            if (fields["kernel"] != name or fields["m"] != fields["k"] or int(fields["m"]) != n
                    or len(times) != 5 or min(times) <= 0):
                raise ValueError("benchmark trial set")
            med[name] = times[2]
            size = n * (2*n if name.startswith("dense") else n + (n+7)//8)
            if (int(fields["median_ns"]) != times[2]
                    or fields["matrix_GB/s"] != rounded(size, times[2])):
                raise ValueError("benchmark median or bandwidth")
        ratios = f"m={n} k={n} sparse_avx512f_speedup"
        target = med.pop("sparse_avx512f")
        for name, ns in med.items():
            ratios += f" vs_{name}={rounded(ns, target)}"
        if next(lines) != ratios or next(lines) != f"m={n} k={n} roundtrip=ok bit_mismatches=0":
            raise ValueError("benchmark speedup or parity")
    print("archived_trials=60 medians=12 bandwidths=12 speedups=9 arithmetic=ok")


def main():
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("run via make verify for a controlled environment")
    for path in [*Path("python").glob("*.py"), *Path("tests").glob("*.py")]:
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Assert):
                raise ValueError(f"bare assertion in {path}")
            if path.name != "binary64_demo.py" and (
                isinstance(node, ast.Constant) and type(node.value).__name__ in {"float", "complex"}
                or isinstance(node, ast.Name) and node.id in {"float", "complex"}
            ):
                raise ValueError(f"inexact numeric literal in {path}")

    data = CORPUS.read_bytes()
    if run([sys.executable, *MODES[-1], "python/generate.py"]) != data:
        raise ValueError("generator drift")
    for flags in MODES:
        check_digest([sys.executable, *flags, "python/verify.py", CORPUS], data)
        print("python", *flags, "digest=ok")
    for exe in ("build/verify", "build/verify-san"):
        for flags in ([], ["--scalar"]):
            check_digest([exe, CORPUS, *flags], data)
            print(exe, *flags, "digest=ok")
    print(f"records={len(data.splitlines())} bytes={len(data)} sha256={digest(data).decode().strip()}")

    with TemporaryDirectory(dir="build") as tmp:
        test = Path(tmp) / "valid.txt"
        for other in padding_cases(data):
            test.write_bytes(other)
            check_digest([sys.executable, *MODES[-1], "python/verify.py", test], other)
            for exe in ("build/verify", "build/verify-san"):
                check_digest([exe, test], other)
        records = {}
        for row in data.splitlines(keepends=True):
            records.setdefault(row.split()[0], row)
        cmds = [[sys.executable, *MODES[-1], "python/verify.py"],
                ["build/verify"], ["build/verify-san"]]
        for cmd in cmds:
            for record in records.values():
                test.write_bytes(record)
                check_digest([*cmd, "--one", test], record)
            for invalid in (b"", b"UNKNOWN 1\n", data):
                test.write_bytes(invalid)
                result = subprocess.run([*cmd, "--one", test], capture_output=True)
                if (result.returncode != 1 or result.stdout or len(result.stderr.splitlines()) != 1
                        or b"Sanitizer" in result.stderr or b"runtime error" in result.stderr):
                    raise ValueError(f"single-record boundary failure for {cmd}")
    print("additional_valid_corpora=4 sha256_padding=ok one_record_valid=8 one_record_invalid=3")

    for exe in ("build/bench", "build/bench-san"):
        for flags in ([], ["--scalar"]):
            output = run([exe, "--check", *flags]).decode("ascii").splitlines()
            if (len(output) != 5 or "small_cases=32 square_cases=3 bit_mismatches=0" not in output[-1]
                    or not all(f"m={d} k={d} roundtrip=ok bit_mismatches=0" in output
                               for d in [1024, 2048, 4096])):
                raise ValueError(f"incomplete kernel checks for {exe}")
            print(exe, *flags, output[0], output[-1])
    check_measurements()
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"verification_peak_child_rss_KiB={peak}")
    if peak >= 250 * 1024:
        raise ValueError("RSS limit exceeded")


if __name__ == "__main__":
    main()
