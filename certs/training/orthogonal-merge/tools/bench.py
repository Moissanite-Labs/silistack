"""Single-thread throughput on prepacked inputs, with verification outside timing."""

import ctypes as ct
import random
import resource
import sys
from fractions import Fraction
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fixed import INT_MAX, INT_MIN, Native, apply, cayley_q30, fuse

# Keep run-dependent timings on the diagnostic stream, as with time(1).
timing = partial(print, file=sys.stderr)
BLOCKS = 32771
SAMPLES = 7
BATCH = 256


def sample(call, batch):
    start = perf_counter_ns()
    for _ in range(batch):
        if call():
            raise ArithmeticError("kernel failed")
    return (perf_counter_ns() - start) / (batch * BLOCKS)


def measure(native, oracle, kernel, verify, rows):
    # Keep each implementation's input representation and output storage warm.
    expected = [oracle(*row) for row in rows]
    result = [None] * BLOCKS

    def python_call():
        for i, row in enumerate(rows):
            result[i] = oracle(*row)

    array = ct.c_int32 * BLOCKS
    inputs = [array(*column) for column in zip(*rows)]
    args_by_path = {isa: (isa, BLOCKS, *inputs, array(), array()) for isa in native.paths}
    jobs = [("Python", python_call, 1)]
    jobs.extend((isa, partial(kernel, *args), BATCH) for isa, args in args_by_path.items())
    samples = {path: [] for path, _, _ in jobs}
    for _, call, batch in jobs:
        sample(call, min(batch, 10))
    for _ in range(SAMPLES):
        for path, call, batch in jobs:
            samples[path].append(sample(call, batch))
        jobs = jobs[1:] + jobs[:1]

    if result != expected:
        raise ArithmeticError("inconsistent reference result")
    for args in args_by_path.values():
        if verify(*args) or list(zip(*args[-2:])) != expected:
            raise ArithmeticError("native output differs from reference")

    reference = median(samples["Python"])
    times = {isa: median(samples[isa]) for isa in native.paths}
    timing(f"{oracle.__name__:6} {'Python':10} {reference:10.2f} {'-':>10} {'-':>10}")
    for isa, t in times.items():
        timing(f"{oracle.__name__:6} {native.paths[isa]:10} {t:10.2f}"
              f" {reference / t:9.2f}x {times[1] / t:9.2f}x")


def main():
    rng = random.Random(834)
    pool = [cayley_q30(Fraction(i, 64)) for i in range(-128, 129)]
    left = rng.choices(pool, k=BLOCKS)
    native = Native()
    lib = native.lib
    timing(f"{BLOCKS} blocks, median of {SAMPLES} samples, {BATCH} native calls per sample")
    timing("op     path         ns/block     Python     scalar")
    apply_rows = [(*pair, rng.randint(INT_MIN, INT_MAX), rng.randint(INT_MIN, INT_MAX))
                  for pair in left]
    measure(native, apply, lib.om_apply, lib.om_verify, apply_rows)
    fuse_rows = [(*pair, *rng.choice(pool)) for pair in left]
    measure(native, fuse, lib.om_fuse, lib.om_verify_fuse, fuse_rows)
    print(f"Verified apply and fuse on {BLOCKS} blocks via {', '.join(native.paths.values())}")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    timing(f"peak RSS {rss / (1024**2 if sys.platform == 'darwin' else 1024):.2f} MiB")


if __name__ == "__main__":
    main()
