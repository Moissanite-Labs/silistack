"""Compare the native ABI with independently computed integer outputs."""

import subprocess
import sys
from ctypes import CDLL, POINTER, c_int, c_int32, c_int64
from itertools import islice, permutations
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixed
import rounding
from projection import RANKS, flatten

LIBRARY = Path(__file__).resolve().parents[1] / "build" / "libtp.so"
BACKENDS = {-1: "auto", 0: "scalar", 1: "avx2", 2: "avx512f"}
SCHEDULES = {0: "flat", 1: "tree", 2: "ring"}


def load():
    if not LIBRARY.is_file():
        subprocess.run(["make", "build/libtp.so"], cwd=LIBRARY.parents[1], check=True)
    lib = CDLL(str(LIBRARY))
    matrices = [POINTER(c_int32)] * 3 + [POINTER(c_int64)]
    lib.tp_supported.argtypes = [c_int]
    lib.tp_project.argtypes = [c_int] * 7 + [POINTER(c_int)] + matrices
    lib.tp_verify.argtypes = [c_int] * 5 + matrices
    lib.tp_reduce.argtypes = [c_int] * 4 + [POINTER(c_int64)]
    return lib


def _array(ctype, values):
    array = (ctype * len(values))(*values)
    if array[:] != values:
        raise OverflowError("input truncated by native integer conversion")
    return array


def _ok(status, operation):
    if status:
        raise ArithmeticError(f"{operation} returned status {status}")


def _projections(lib, paths):
    count = 0
    for case in fixed.records():
        x, w1, w2 = case["x"], case["w1"], case["w2"]
        shape = len(x), len(w1), len(w2), len(w2[0])
        inputs = [_array(c_int32, flatten(matrix)) for matrix in (x, w1, w2)]
        for widths in case["widths"]:
            p = len(widths)
            layout = _array(c_int, widths)
            expected = flatten(case["output"]) * p
            for isa, schedule in paths:
                out = (c_int64 * len(expected))()
                _ok(lib.tp_project(isa, schedule, p, *shape, layout, *inputs, out),
                    f"{BACKENDS[isa]} {SCHEDULES[schedule]} projection")
                _ok(lib.tp_verify(p, *shape, *inputs, out), "dense native verifier")
                if out[:] != expected:
                    raise ArithmeticError("projection differs from integer oracle")
                count += 1
    return count


def _orders(lib, paths):
    # Pack different permutations into independent lanes to amortize ABI calls.
    count = 0
    for p in RANKS:
        columns = [rounding.fixed_partials(terms, p, 4, 64)
                   for fmt in rounding.PRECISION for terms in rounding.logits(fmt)]
        orders = permutations(range(p))
        while batch := list(islice(orders, 512)):
            lanes = [col[order[r]] for r in range(p) for order in batch for col in columns]
            n = len(batch) * len(columns)
            inputs = _array(c_int64, lanes)
            expected = [16, 8, 16, 8] * len(batch) * p
            for isa, schedule in paths:
                out = type(inputs).from_buffer_copy(inputs)
                _ok(lib.tp_reduce(isa, schedule, p, n, out), "native all-reduce")
                if out[:] != expected:
                    raise ArithmeticError("fixed-point order changed a result bit")
                count += n
    return count


def check():
    lib = load()
    active = [isa for isa in BACKENDS if lib.tp_supported(isa)]
    if -1 not in active or 0 not in active:
        raise RuntimeError("missing mandatory scalar or automatic dispatch")
    paths = [(isa, schedule) for isa in active for schedule in SCHEDULES]
    return dict(backends=[BACKENDS[i] for i in active], projections=_projections(lib, paths),
                reduction_lanes=_orders(lib, paths), bit_difference=0)


if __name__ == "__main__":
    print(check())
