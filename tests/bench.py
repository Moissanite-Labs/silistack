"""One thread, warm inputs, median per-call wall time. Timings are observations."""

import argparse
from hashlib import shake_256
from functools import partial
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from statistics import median
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bpe
import dfa
from native import Kernels, NAMES
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_native import classify


def measure(call):
    def elapsed(repeats):
        start = perf_counter_ns()
        for _ in range(repeats):
            call()
        return perf_counter_ns() - start

    loops = 1
    while elapsed(loops) < 10_000_000:
        loops *= 2
    return median(elapsed(loops) / loops for _ in range(5))


def compare(name, units, count, oracle, implementations, unpack, *, timed):
    expected = oracle()
    for label, call in implementations:
        if unpack(call()) != expected:
            raise RuntimeError(f"parity failure in {name} for {label}")
    if not timed:
        print(name, "parity", count, "units", *(label for label, _ in implementations))
        return
    times = [("python", measure(oracle))]
    times.extend((label, measure(call)) for label, call in implementations)
    for label, ns in times:
        relative = "-" if label == "python" else f"{times[1][1]/ns:.2f}x"
        print(f"{name:12} {label:9} {count * 1000 / ns:10.2f} {units:10}"
              f" {times[0][1]/ns:8.2f}x {relative:>8}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", action="store_true", help="measure speed after parity checks")
    timed = parser.parse_args().time
    report = partial(compare, timed=timed)
    lib = Kernels()
    if timed:
        print("kernel       path            rate unit         vs python vs scalar")
    model = bpe.example()
    n = 131075
    structured = (b" the abc\x00\xff\x00 01234567 aaaaaaaa\r\n" * 5000)[:n]
    binary = shake_256(b"binary stream").digest(n)
    for name, data in (("bpe-mixed", structured), ("bpe-binary", binary)):
        calls = [(NAMES[p], lib.prepare_encode(p, data, model.pairs)) for p in lib.paths]
        report(name, "MB/s", len(data), lambda: model.encode(data), calls,
               lambda result: result[0][:result[1]])

    lookup = classify(bytes(range(256)))
    calls = [(NAMES[p], lib.prepare_scan(p, binary)) for p in lib.paths]
    report("scan", "MB/s", n, lambda: binary.translate(lookup), calls, bytes)

    machine = dfa.grammars()["json_number"]
    vocab = tuple(str(i).encode() for i in range(4099))

    def lift():
        cert = machine.certificate(vocab)
        del cert["distance"]
        return cert

    report("lift", "Mtokens/s", len(machine.table) * len(vocab), lift,
           [("scalar", lib.prepare_dfa(machine, vocab))], lib.unpack_dfa)

    rng = Random(247)
    a = [rng.getrandbits(64) for _ in range(16387)]
    b = [rng.getrandbits(64) for _ in a]
    calls = [(NAMES[p], lib.prepare_and(p, a, b)) for p in lib.paths]
    report("and", "MB/s", 8 * len(a), lambda: [x & y for x, y in zip(a, b)], calls, list)
    if timed:
        print(f"Peak RSS {getrusage(RUSAGE_SELF).ru_maxrss} KiB on Linux")


if __name__ == "__main__":
    main()
