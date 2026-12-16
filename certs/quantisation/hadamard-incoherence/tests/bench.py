"""Measure signed transforms and print a Markdown report."""

import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
from time import perf_counter_ns
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from algebra import KERNELS, blocks, fwht, require, signs


class Measurement(NamedTuple):
    reps: int
    batches: tuple[int, ...]
    checksum: int

    @property
    def median(self):
        return sorted(self.batches)[2]


def python_run(n):
    data = [(i*17 + 23) % 257 - 128 for i in range(n)]
    diagonal = signs(n, 42)
    transform = (lambda v: blocks(12, 128, v)) if n == 1536 else fwht
    reps = (1 << 16) // n
    batches = []
    for trial in range(6):
        start = perf_counter_ns()
        for _ in range(reps):
            result = transform([x*s for x, s in zip(data, diagonal, strict=True)])
        elapsed = perf_counter_ns() - start
        total = sum((i+1)*x for i, x in enumerate(result))
        if trial == 0:
            checksum = total
        else:
            require(total == checksum and elapsed > 0, "inconsistent Python sample")
            batches.append(elapsed)
    return Measurement(reps, tuple(batches), checksum)


def collect():
    output = subprocess.check_output([ROOT / "build" / "bench"], text=True)
    rows = {}
    for line in output.splitlines():
        size, mode, reps, *timings, checksum = line.split()
        key = (int(size), mode)
        row = Measurement(int(reps), tuple(map(int, timings)), int(checksum))
        require(key not in rows and len(row.batches) == 5 and min(row.batches) > 0
                and row.reps > 0, "invalid C sample")
        rows[key] = row
    modes = ["scalar"]
    if any(mode == "avx512f" for n, mode in rows):
        modes.append("avx512f")
    require(set(rows) == {(n, mode) for n in KERNELS for mode in modes}, "incomplete C run")
    for n in KERNELS:
        ref = python_run(n)
        for mode in modes:
            require(rows[n, mode].checksum == ref.checksum, f"checksum mismatch {mode} n={n}")
        rows[n, "python"] = ref
    return rows


def decimal(num, den):
    """Round a nonnegative ratio to hundredths, with ties rounded up."""
    whole, cents = divmod((200*num + den) // (2*den), 100)
    return f"{whole}.{cents:02d}"


def speedup(baseline, accelerated):
    return decimal(baseline.median * accelerated.reps,
                   baseline.reps * accelerated.median)


def cpu_name():
    info = Path("/proc/cpuinfo")
    if info.exists():
        for line in info.read_text().splitlines():
            field, _, value = line.partition(":")
            if field.strip() == "model name":
                return value.strip()
    return platform.machine()


def report(rows):
    cc = shlex.split(os.environ.get("CC", "gcc"))
    version = subprocess.check_output([*cc, "-dumpfullversion", "-dumpversion"], text=True)
    print("# Signed transform timings\n")
    print(f"{cpu_name()} · GCC {version.strip()} `-O3` · "
          f"{platform.python_implementation()} {platform.python_version()}\n")
    print("""Each backend repeats the seed-42 KERNEL input per size on one thread
with `OMP_NUM_THREADS=1` and `CUDA_VISIBLE_DEVICES=""`. Times include the C input
copy, validation, dispatch and signed transform, or Python list construction,
sign multiplication and reference transform. Input generation, process startup
and checksum comparisons are outside the timed loops. GCC auto-vectorization
is disabled for the scalar kernel.

These measurements describe hot inputs on this host. They exclude quantization,
model inference and certificate verification. Clock frequency and other
workloads can affect the results.

## Median time and logical throughput

Each entry uses the median wall time of five batches after one warmup batch.
C uses `CLOCK_MONOTONIC` and Python uses `perf_counter_ns()`. Derived values
are rounded to hundredths, so a rate below 0.005 can appear as 0.00.

Logical GB/s counts one 32-bit input and output per element for all backends.
It excludes signs and intermediate storage and does not measure memory traffic.
Gop/s counts additions and subtractions, excluding sign flips. A power of two
costs `n log2(n)` operations. At 1536, seven Walsh stages and eleven additions
or subtractions per Paley output cost `1536 × 18` operations.

| n | Backend | ns/transform | GB/s | Gop/s |
|---|---|---|---|---|""")
    for (n, mode), row in sorted(rows.items()):
        ops = n * (18 if n == 1536 else n.bit_length()-1)
        print(f"| {n} | {mode} | {decimal(row.median, row.reps)} | "
              f"{decimal(8*n*row.reps, row.median)} | {decimal(ops*row.reps, row.median)} |")
    print("\n## AVX-512F speedup\n")
    if (KERNELS[0], "avx512f") in rows:
        print("| n | Over scalar C | Over Python |\n|---|---|---|")
        for n in KERNELS:
            avx = rows[n, "avx512f"]
            print(f"| {n} | {speedup(rows[n, 'scalar'], avx)}× | "
                  f"{speedup(rows[n, 'python'], avx)}× |")
    else:
        print("AVX-512F was unavailable in this run.")
    print("""
## Raw wall times

The five batch totals are integer nanoseconds in measurement order. Each
batch repeats the transform the stated number of times. All backends agreed
on the weighted sum `sum((i+1) * output[i])` after every batch.

| n | Backend | Repetitions | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 | Weighted sum |
|---|---|---|---|---|---|---|---|---|""")
    for (n, mode), row in sorted(rows.items()):
        batch_text = " | ".join(map(str, row.batches))
        print(f"| {n} | {mode} | {row.reps} | {batch_text} | {row.checksum} |")


if __name__ == "__main__":
    os.environ.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    report(collect())
