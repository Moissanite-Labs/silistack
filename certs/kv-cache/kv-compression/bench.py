"""Single-thread, warm-buffer throughput including one native call per batch."""

import argparse
import csv
import math
import resource
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import oracle
from src.native import Batch, ISAS, Native

SHAPES = ((128, 31), (1024, 64), (4096, 127), (16384, 128), (16384, 257))


def time_batch(fn, trials, floor_ns):
    repeats = 1
    while True:
        start = perf_counter_ns()
        for _ in range(repeats):
            fn()
        elapsed = perf_counter_ns() - start
        if elapsed >= floor_ns:
            break
        repeats *= 2
    samples = []
    for _ in range(trials):
        start = perf_counter_ns()
        for _ in range(repeats):
            fn()
        samples.append((perf_counter_ns() - start) / repeats)
    return median(samples)


def measure(native, bits, length, rank):
    args = oracle.sample(bits, length, rank)
    gold = oracle.scores(*args)
    batch = Batch(native.lib, *args)
    times = {"python": time_batch(lambda: oracle.scores(*args), 3, 1_000_000)}
    for isa in native.paths:
        if ISAS[isa] == "auto":
            continue
        batch.poison()
        if list(batch.run(isa)) != gold:
            raise RuntimeError("score mismatch before timing")
        times[ISAS[isa]] = time_batch(lambda: batch.run(isa), 7, 8_000_000)
        if list(batch.out) != gold:
            raise RuntimeError("score mismatch after timing")
    for path, ns in times.items():
        yield [bits, length, rank, path, f"{ns:.2f}", f"{length*1000/ns:.4f}",
               f"{len(args[2])/ns:.4f}", f"{times['python']/ns:.3f}",
               f"{times['scalar']/ns:.3f}"]


COLUMNS = ["bits", "length", "rank", "path", "ns_per_batch", "mtokens_s",
           "cache_gb_s", "vs_python", "vs_scalar"]


def verify_snapshot():
    """Check the stored arithmetic and shape coverage without timing a new run."""
    path = Path(__file__).resolve().parent / "data" / "benchmark.csv"
    with path.open(encoding="ascii", newline="") as stream:
        rows = list(csv.reader(stream))
    if rows.pop(0) != COLUMNS:
        raise ValueError("invalid benchmark header")
    expected = {(bits, length, rank, name) for bits in (2, 4, 8) for length, rank in SHAPES
                for name in ("python", "scalar", "avx2", "avx512f")}
    results = {}
    for bits, length, rank, name, ns, mt, gb, py, scalar in rows:
        key = (int(bits), int(length), int(rank), name)
        values = list(map(float, (ns, mt, gb, py, scalar)))
        if key in results or any(not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("invalid benchmark sample")
        results[key] = values
    if results.keys() != expected:
        raise ValueError("incomplete benchmark coverage")
    for (bits, length, rank, name), (ns, *metrics) in results.items():
        baseline = [results[bits, length, rank, b][0] for b in ("python", "scalar")]
        numerators = [length*1000, length*((bits*rank+7)//8), *baseline]
        for i, (got, numerator) in enumerate(zip(metrics, numerators, strict=True)):
            # Propagate rounding of both timings through the quotient.
            tolerance = (0.00005 if i < 2 else 0.0005) + (got+1)*0.005/ns
            if abs(got - numerator/ns) > tolerance:
                raise ValueError(f"inconsistent timing for {name}")
    print(f"benchmark_rows={len(rows)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="measure a new sample and print CSV")
    if not parser.parse_args().run:
        verify_snapshot()
        return
    native = Native()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    for length, rank in SHAPES:
        for bits in (2, 4, 8):
            writer.writerows(measure(native, bits, length, rank))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"peak_rss_kib={peak}", file=sys.stderr)


if __name__ == "__main__":
    main()
