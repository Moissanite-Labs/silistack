"""Time repeated complete sweeps, checking each batch against a K record."""

import os
import platform
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import kernel

CASES = tuple((n, d, b) for n, d in kernel.SHAPES for b in (16, 32, 64, 128))
RUNS = 5


def read_states(path):
    states = {}
    for line in path.read_bytes().splitlines():
        if line.startswith(b"K "):
            n, d, *state = map(int, line.split()[1:])
            if (n, d) in states:
                raise ValueError("duplicate K state")
            states[n, d] = tuple(state)
    if set(states) != set(kernel.SHAPES):
        raise ValueError("unexpected K shapes")
    return states


def measure_c(executable, states):
    out = subprocess.check_output([executable], text=True).splitlines()
    runs, repeats, vector, compiler = out[0].split(maxsplit=3)
    if int(runs) != RUNS or int(repeats) <= 0 or vector not in ("0", "1"):
        raise ValueError("invalid benchmark parameters")
    modes = ("scalar", "avx512f") if vector == "1" else ("scalar",)
    times = {mode: {case: [] for case in CASES} for mode in modes}
    for line in out[1:]:
        run, mode, *numbers = line.split()
        n, d, b, elapsed, *state = map(int, numbers)
        series = times[mode][n, d, b]
        if int(run) != len(series) or elapsed <= 0 or tuple(state) != states[n, d]:
            raise ValueError("C benchmark mismatch")
        series.append(elapsed)
    for mode in modes:
        for series in times[mode].values():
            if len(series) != RUNS + 1:
                raise ValueError("missing benchmark run")
            series.pop(0)  # Drop warmup.
    return times, int(repeats), compiler


def measure_python(states):
    rows = {shape: kernel.fixture(*shape) for shape in kernel.SHAPES}
    times = {case: [] for case in CASES}
    for run in range(RUNS + 1):
        for n, d, b in CASES:
            scores, values = rows[n, d]
            start = perf_counter_ns()
            answer = kernel.tiled(scores, values, b)
            elapsed = perf_counter_ns() - start
            if elapsed <= 0 or answer != states[n, d]:
                raise ValueError("Python benchmark mismatch")
            if run:
                times[n, d, b].append(elapsed)
    return times


def median(xs):
    return sorted(xs)[RUNS // 2]


def rounded(ratio, digits=2):
    scale = 10 ** digits
    whole, frac = divmod(round(scale * ratio), scale)
    return f"{whole}.{frac:0{digits}d}"


def report(times, repeats, compiler, cpu):
    info = Path("/proc/cpuinfo")
    model = platform.machine()
    if info.exists():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                model = line.partition(":")[2].strip()
                break
    print("# Fixed-point row timings\n")
    print(f"{model}, {platform.system()} {platform.release()}, logical CPU {cpu}.")
    print(f"C compiler `{compiler}`, {platform.python_implementation()} {platform.python_version()}.")
    print('`OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""`.\n')
    print("Each sweep covers six K records and four tile sizes. Each C batch calls the")
    print(f"kernel {repeats} times on the same data. Each Python batch calls it once.")
    print("The table gives the median of five wall-clock batch times after a warmup")
    print("sweep. Each batch ends with an exact state check outside the timer.")
    print("Each sweep time sums the measured intervals. C alternates backend order.")
    print("The scalar path uses portable C with compiler optimizations enabled.\n")
    print("Logical throughput counts N × (d + 1) input bytes per call under the")
    print("packed C layout. This excludes output and internal traffic. Python stores")
    print("integers as objects. These repeated-input timings include dispatch and")
    print("rescaling, excluding data generation, comparisons and certificate parsing.")
    print("They measure one fixed-point attention row with supplied logits.\n")
    totals = {mode: tuple(map(sum, zip(*series.values()))) for mode, series in times.items()}
    counts = {mode: 1 if mode == "python" else repeats for mode in times}
    if "avx512f" in times:
        for base in ("scalar", "python"):
            ratios = [Fraction(t * repeats, simd * counts[base])
                      for t, simd in zip(totals[base], totals["avx512f"])]
            name = "Python" if base == "python" else "scalar C"
            print(f"Median per-sweep AVX-512F speedup vs {name} was **{rounded(median(ratios))}×**.")
    else:
        print("AVX-512F unavailable on this host.")
    print("\n## Full sweeps in ns before dividing by calls per batch\n")
    print("| Mode | Calls per case | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for mode, values in totals.items():
        print("| " + " | ".join(map(str, (mode, counts[mode], *values))) + " |")
    print("\n## Median batch times and logical throughput\n")
    print("| N | d | B | " + "".join(f"{mode} ns | GB/s | " for mode in times).rstrip())
    print("|---:|---:|---:|" + "---:|---:|" * len(times))
    for n, d, b in CASES:
        row = [str(n), str(d), str(b)]
        for mode, series in times.items():
            ns = median(series[n, d, b])
            rate = Fraction(n * (d + 1) * counts[mode], ns)
            row.extend((str(ns), rounded(rate, 4)))
        print("| " + " | ".join(row) + " |")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: run.py BENCHMARK CERTIFICATES")
    os.environ.update(OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    cpu = "unbound"
    if hasattr(os, "sched_getaffinity"):
        cpu = max(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
    states = read_states(Path(sys.argv[2]))
    times, repeats, compiler = measure_c(sys.argv[1], states)
    times["python"] = measure_python(states)
    report(times, repeats, compiler, cpu)


if __name__ == "__main__":
    main()
