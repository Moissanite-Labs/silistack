"""Measure one warmup and five single-thread trials per implementation."""

import os
from pathlib import Path
import resource
import subprocess
import sys


def ratio(n, d):
    """Rounded to three decimal places using only integer arithmetic."""
    scaled = (2000 * n + d) // (2 * d)
    return f"{scaled // 1000}.{scaled % 1000:03d}"


def collect(command, expected, results):
    output = subprocess.check_output([*command, "--benchmark"], text=True)
    for line in output.splitlines():
        mode, *fields = line.split()
        length, dim, checksum, *times = map(int, fields)
        shape = length, dim
        key = shape, mode
        if len(times) != 5 or min(times) <= 0 or key in results:
            raise ValueError("invalid benchmark samples")
        if expected.get(shape) != checksum:
            raise ValueError(f"{mode} benchmark output disagrees with certificate")
        results[key] = times


def main():
    if os.environ.get("OMP_NUM_THREADS") != "1" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("please use make benchmark")
    # Keep both children on the same logical CPU.
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    expected = {}
    for line in Path("data/certificates.txt").read_text("ascii").splitlines():
        if line.startswith("KERNEL "):
            _, length, dim, seed, witness, residual = line.split()
            if seed != "17" or not witness.endswith("/1") or residual != "0":
                raise ValueError("unexpected kernel record")
            expected[int(length), int(dim)] = int(witness[:-2])
    if len(expected) != 8:
        raise ValueError("missing kernel records")
    feature = subprocess.check_output(["build/verify", "--features"]).strip()
    modes = ["python", "scalar"]
    if feature == b"avx512f":
        modes.append("avx512f")
    results = {}
    collect(["build/verify"], expected, results)
    collect([sys.executable, "-I", "-B", "-W", "error", "python/verify.py"], expected, results)
    if set(results) != {(s, mode) for s in expected for mode in modes}:
        raise ValueError("incomplete timings")
    header = ("L D mode ns1 ns2 ns3 ns4 ns5 median_ns Mtokens/s logical_GB/s "
              "relative_to_scalar relative_to_python")
    rows = [header.replace(" ", "\t")]
    for shape in expected:
        length, dim = shape
        logical = length * (8 * dim + 1)
        med = {mode: sorted(results[shape, mode])[2] for mode in modes}
        for mode in modes:
            ns = med[mode]
            row = [length, dim, mode, *results[shape, mode], ns,
                   ratio(length * 1000, ns), ratio(logical, ns),
                   ratio(med["scalar"], ns), ratio(med["python"], ns)]
            rows.append("\t".join(map(str, row)))
    report = "\n".join(rows) + "\n"
    Path("build/benchmark.tsv").write_text(report, "ascii")
    print(report, end="")
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"CPU {cpu}  benchmark child peak RSS {rss} KiB")
    if rss >= 250 * 1024:
        raise ValueError("benchmark exceeds RSS budget")


if __name__ == "__main__":
    main()
