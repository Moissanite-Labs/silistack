"""Single-process warm-buffer benchmarks. Every timed path is checked first."""

from functools import partial
from pathlib import Path
import random
import resource
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from certs import fixed


def measure(fn):
    """Return median seconds per call over five batches of at least ~10 ms."""
    count = 1
    while True:
        start = perf_counter_ns()
        for _ in range(count):
            fn()
        elapsed = perf_counter_ns() - start
        if elapsed >= 10_000_000:
            break
        count *= 2
    times = []
    for _ in range(5):
        start = perf_counter_ns()
        for _ in range(count):
            fn()
        times.append((perf_counter_ns() - start) / count)
    return median(times) / 1e9


def benchmark(lib, kernel, n, *args):
    oracle = partial(getattr(fixed, kernel), *args)
    expected = oracle()
    tasks = {}
    for isa, mode in enumerate(fixed.MODES[:-1]):
        if lib.cert_supported(isa):
            call = fixed.prepare(lib, isa, kernel, *args)
            call()
            if call.result() != expected:
                raise ArithmeticError(f"{kernel} mismatch on {mode}")
            tasks[mode] = call
    timings = {"python": measure(oracle)}
    for mode, call in tasks.items():
        timings[mode] = measure(call)
    for mode, duration in timings.items():
        print(f"{kernel:10s} {mode:10s} {n:7d} {n / (1e6 * duration):10.2f}"
              f" {timings['python'] / duration:10.2f} {timings['scalar'] / duration:10.3f}")


def main():
    lib = fixed.load_library()
    stream = random.Random(9781)
    n = 65539
    print("kernel     mode         entries   Mentry/s  vs_python  vs_scalar")
    benchmark(lib, "spectral", n, [stream.randint(-2048, 2048) for _ in range(n)])
    benchmark(lib, "matrix", 96 * 96, 96, 96, [stream.randint(-88, 88) for _ in range(96 * 96)])
    inputs = [[stream.randint(-65536, 65536) for _ in range(n)] for _ in range(3)]
    benchmark(lib, "lion", n, *inputs, 5, 922, 1014)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    print(f"peak_rss_mib={mib:.2f}")


if __name__ == "__main__":
    main()
