"""Thin ctypes binding, checked batch replay and optional single-thread benchmark."""

import ctypes as ct
import json
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixed

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("scalar", "avx2", "avx512f", "auto")
I32, I64 = ct.c_int32, ct.c_int64


def load():
    subprocess.run(["make", "-s", "-C", str(ROOT), "build/librope.so"], check=True)
    lib = ct.CDLL(str(ROOT / "build/librope.so"))
    args = [ct.c_size_t, ct.c_size_t] + [ct.POINTER(I32)] * 6 + [ct.POINTER(I64)]
    lib.rope_run.argtypes = [ct.c_int] + args
    lib.rope_verify.argtypes = args
    lib.rope_supported.argtypes = [ct.c_int]
    return lib


class Batch:
    """Own disjoint input and output buffers for rows of a single width."""

    def __init__(self, rows):
        self.count = len(rows)
        if not self.count:
            raise ValueError("empty batch")
        self.d = len(rows[0][0])
        if any(len(row) != 4 or any(len(x) != self.d for x in row) for row in rows):
            raise ValueError("inconsistent row shape")
        array = I32 * (self.d * self.count)
        inputs = []
        for column in zip(*rows):
            values = [n for row in column for n in row]
            if any(type(n) is not int or not -(1 << 31) <= n < (1 << 31) for n in values):
                raise ValueError("not representable as int32")
            inputs.append(array(*values))
        self.rq, self.rk, self.scores = array(), array(), (I64 * self.count)()
        self.args = (self.d, self.count, *inputs, self.rq, self.rk, self.scores)

    def outputs(self):
        d = self.d
        return [(tuple(self.rq[i*d:(i+1)*d]), tuple(self.rk[i*d:(i+1)*d]), score)
                for i, score in enumerate(self.scores)]

    def checked(self, lib, isa, expected):
        status = lib.rope_run(isa, *self.args)
        if status:
            raise RuntimeError(f"kernel returned {status}")
        if lib.rope_verify(*self.args) or self.outputs() != expected:
            raise ArithmeticError(f"kernel discrepancy for {NAMES[isa]} at d={self.d}")


def fixtures():
    groups = {}
    with (ROOT / "data" / "records.jsonl").open(encoding="ascii") as stream:
        for line in stream:
            r = json.loads(line)
            if r["kind"] != "fixed":
                continue
            row = tuple(tuple(r[key]) for key in ("q", "k", "cm", "cn"))
            expected = tuple(r["rq"]), tuple(r["rk"]), r["score"]
            if fixed.score(*row) != expected:
                raise ArithmeticError("oracle disagrees with recorded result")
            groups.setdefault(len(row[0]), []).append(row)
    return groups


def available(lib):
    return [isa for isa in range(4) if lib.rope_supported(isa)]


def replay(lib, groups):
    paths = available(lib)
    for rows in groups.values():
        batch = Batch(rows)
        expected = [fixed.score(*row) for row in rows]
        for isa in paths:
            batch.checked(lib, isa, expected)
    return dict(rows=sum(map(len, groups.values())), paths=[NAMES[i] for i in paths],
                coordinate_mismatches=0, score_mismatches=0)


def elapsed(call, repeats, rows):
    samples = []
    call()
    for _ in range(7):
        start = perf_counter_ns()
        for _ in range(repeats):
            call()
        samples.append((perf_counter_ns() - start) / (repeats * rows))
    return median(samples)


def benchmark(lib, groups):
    """Time the same hot inputs including range checks, excluding table setup."""
    for d, group in groups.items():
        rows = group * 20
        batch = Batch(rows)

        def reference():
            return [fixed.score(*row) for row in rows]

        expected = reference()
        times = {"python": elapsed(reference, 1, len(rows))}
        for isa in available(lib):
            if NAMES[isa] == "auto":
                continue
            batch.checked(lib, isa, expected)

            def run(path=isa):
                if lib.rope_run(path, *batch.args):
                    raise RuntimeError("kernel failure during benchmark")

            times[NAMES[isa]] = elapsed(run, 512, len(rows))
            if batch.outputs() != expected or lib.rope_verify(*batch.args):
                raise ArithmeticError("benchmark result mismatch")
        print(json.dumps(dict(d=d, rows=len(rows), ns_per_row=times,
                              vs_python={k: times["python"]/t for k, t in times.items()},
                              vs_scalar={k: times["scalar"]/t for k, t in times.items()})))
    # Normalize ru_maxrss to KiB on systems that report bytes.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({"peak_rss_kib": peak//1024 if sys.platform == "darwin" else peak}))


if __name__ == "__main__":
    library = load()
    cases = fixtures()
    print(json.dumps(replay(library, cases)))
    if sys.argv[1:] == ["--bench"]:
        benchmark(library, cases)
    elif sys.argv[1:]:
        sys.exit("usage: native.py [--bench]")
