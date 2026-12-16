"""Checked transfer of small rational claims to the independent C verifier."""

import ctypes as ct
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import fixed


class Ratio(ct.Structure):
    _fields_ = [("num", ct.c_int64), ("den", ct.c_int64)]


def ratio(x):
    if max(abs(x.numerator), x.denominator) >= 1 << 63:
        raise ValueError("ratio outside the native verifier range")
    return Ratio(x.numerator, x.denominator)


def pack(a, n, p):
    if not (1 <= n <= 6 and 1 <= p <= 6 and len(a) == n and all(len(r) == p for r in a)):
        raise ValueError("invalid native matrix shape")
    return (Ratio * (n * p))(*(ratio(x) for r in a for x in r))


class Replay:
    def __init__(self):
        path = Path(__file__).resolve().parents[1] / "build" / "libcert.so"
        self.lib = ct.CDLL(str(path))
        ptr = ct.POINTER(Ratio)
        self.lib.om_group.argtypes = [ct.c_size_t] * 2 + [ptr] * 6 + [Ratio]
        self.lib.om_pair.argtypes = [ct.c_size_t] + [ptr] * 6 + [Ratio]
        self.lib.om_polar.argtypes = [ct.c_size_t] + [ptr] * 4
        for fn in (self.lib.om_group, self.lib.om_pair, self.lib.om_polar):
            fn.restype = ct.c_int
        self.blocks = fixed.Native()

    def group(self, a, q, x, w, qw, gram, norm2):
        n, p = len(a), len(w[0])
        return self.lib.om_group(n, p, pack(a, n, n), pack(q, n, n), pack(x, n, 1),
                                 pack(w, n, p), pack(qw, n, p), pack(gram, p, p),
                                 ratio(norm2)) == 1

    def pair(self, a, b, q, r, avg, defect, gap2):
        n = len(a)
        args = [pack(m, n, n) for m in (a, b, q, r, avg, defect)]
        return self.lib.om_pair(n, *args, ratio(gap2)) == 1

    def polar(self, m, u, s, better=None):
        n = len(m)
        v = None if better is None else pack(better, n, n)
        return self.lib.om_polar(n, pack(m, n, n), pack(u, n, n), pack(s, n, n), v) == 1
