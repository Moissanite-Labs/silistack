"""Single-process warm GEMV timings. Count two dense-equivalent operations per entry."""

import argparse
from functools import partial
import os
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native
import ternary


def elapsed(fn, batch):
    start = perf_counter_ns()
    for _ in range(batch):
        fn()
    return perf_counter_ns() - start


def measure(calls, repeats):
    batches = {}
    for name, fn in calls.items():
        fn()
        size = 1
        while elapsed(fn, size) < 10_000_000:
            size *= 2
        batches[name] = size
    samples = {name: [] for name in calls}
    order = list(calls)
    for _ in range(repeats):
        for name in order:
            batch = batches[name]
            samples[name].append(elapsed(calls[name], batch) / batch)
        order = order[1:] + order[:1]
    return {name: median(values) for name, values in samples.items()}


def benchmark(rows, cols, percent, repeats):
    lib = native.library()
    matrix, scales, x = ternary.example(rows, cols, percent, seed=801)
    packed = ternary.pack(matrix)
    expected = ternary.oracle(matrix, scales, x)
    product = native.Product(lib, packed, scales, x)
    size = rows * cols
    blocks = (cols + 63) // 64

    def dense():
        return [sum(w * v * scales[i*blocks + j//64]
                    for j, (w, v) in enumerate(zip(row, x)))
                for i, row in enumerate(matrix)]

    if dense() != expected:
        raise ArithmeticError("invalid benchmark fixture")
    calls = {"python": dense}
    for path, name in native.PATHS.items():
        if lib.ternary_paths() & path:
            if list(product.run(path)) != expected:
                raise ArithmeticError(name)
            calls[name] = partial(product.run, path)
    if repeats == 0:
        print(f"benchmark fixture verified for {', '.join(calls)}")
        return
    times = measure(calls, repeats)

    nonzero = sum(v.bit_count() for v in packed.masks)
    payload = len(packed.masks) + len(packed.signs)
    print(f"rows={rows} cols={cols} nnz={nonzero} payload_B={payload} "
          f"scale_B={2*len(scales)} samples={repeats}")
    print("path               us      GOPS        GEMV/s   vsPython   vsScalar")
    for name, ns in times.items():
        print(f"{name:13} {ns/1000:9.3f} {2*size/ns:9.4f} {1e9/ns:13.2f} "
              f"{times['python']/ns:10.2f} {times['scalar']/ns:10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", action="store_true", help="measure four activity levels")
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    if args.time:
        for activity in (10, 33, 58, 100):
            benchmark(256, 2048, activity, 9)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"peak_RSS_KiB={peak // 1024 if sys.platform == 'darwin' else peak}")
    else:
        benchmark(3, 65, 58, 0)
