"""Single-vector throughput with input construction and merging outside timing."""

import argparse
import resource
import sys
from ctypes import c_int64
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.native import ISAS, OK, Problem, library, matvec


def peak_mib():
    # The process high-water mark excludes memory inherited before exec.
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024
        except OSError:
            pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)


def elapsed(job, iterations):
    start = perf_counter_ns()
    for _ in range(iterations):
        job()
    return perf_counter_ns() - start


def medians(jobs):
    # Estimate a 20 ms batch for each implementation, then rotate run order.
    names = list(jobs)
    counts = {}
    samples = {name: [] for name in names}
    for name, job in jobs.items():
        count = 1
        while (duration := elapsed(job, count)) < 5_000_000:
            count *= 2
        counts[name] = max(1, round(count * 20_000_000 / duration))
    for _ in range(7):
        for name in names:
            count = counts[name]
            samples[name].append(elapsed(jobs[name], count) / count)
        names = names[1:] + names[:1]
    return {name: median(times) for name, times in samples.items()}


def checked(function, *args):
    status = function(*args)
    if status != OK:
        raise RuntimeError(f"{function.__name__} returned {status}")


def benchmark(lib, m, n, r, measure):
    problem = Problem.sample(m, n, r, seed=4507)
    _, _, _, w, a, b, x = problem.pack()
    expected = problem.fused()
    matrix = problem.merged()
    if matvec(matrix, problem.x) != expected:
        raise ValueError("integer evaluations disagree")
    dense = (c_int64 * (m * n))()
    scratch = (c_int64 * r)()
    checked(lib.lora_merge, m, n, r, w, a, b, dense)
    checked(lib.lora_verify, m, n, r, w, a, b, x, (c_int64 * m)(*expected))

    jobs = {("Python", "fused"): problem.fused,
            ("Python", "dense"): partial(matvec, matrix, problem.x)}
    for isa, name in enumerate(ISAS):
        if not lib.lora_available(isa):
            continue
        fused_y, dense_y = (c_int64 * m)(), (c_int64 * m)()
        fused = partial(checked, lib.lora_fused, isa, m, n, r, w, a, b, x, fused_y, scratch)
        merged = partial(checked, lib.lora_dense, isa, m, n, dense, x, dense_y)
        fused()
        merged()
        if fused_y[:] != expected or dense_y[:] != expected:
            raise ValueError(f"{name} failed preflight verification")
        jobs[name, "fused"] = fused
        jobs[name, "dense"] = merged

    if not measure:
        print(f"verified benchmark m={m} n={n} r={r} paths={len(jobs) // 2}")
        return
    times = medians(jobs)
    print(f"m={m} n={n} r={r}  median of 7 batches")
    print("path       fused/s   dense/s   fused_us   dense_us  vs_python  vs_scalar  vs_dense")
    for name in ("Python", *ISAS):
        if (name, "fused") in times:
            fused_ns, dense_ns = times[name, "fused"], times[name, "dense"]
            print(f"{name:8} {1e9/fused_ns:9.1f} {1e9/dense_ns:9.1f}"
                  f" {fused_ns/1e3:10.2f} {dense_ns/1e3:10.2f}"
                  f" {times['Python', 'fused']/fused_ns:9.2f}x"
                  f" {times['scalar', 'fused']/fused_ns:9.2f}x {dense_ns/fused_ns:8.2f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measure", action="store_true",
                        help="time the implementations after verifying their outputs")
    args = parser.parse_args()
    kernels = library()
    benchmark(kernels, 129, 257, 8, args.measure)
    benchmark(kernels, 512, 1024, 16, args.measure)
    if args.measure:
        print(f"peak_rss_mib={peak_mib():.2f}")
