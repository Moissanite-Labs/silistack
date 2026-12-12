"""Narrow binding for the C kernels. Inputs own their buffers for the call."""

import ctypes as C
from itertools import accumulate
from pathlib import Path

U8, U32, U64, Size = C.c_uint8, C.c_uint32, C.c_uint64, C.c_size_t
P8, P32, P64, PSize = map(C.POINTER, (U8, U32, U64, Size))
NAMES = ("scalar", "avx2", "avx512f")
BUILD = Path(__file__).resolve().parents[1] / "build"


def _buffer(data):
    if type(data) is not bytes:
        raise ValueError("expected bytes")
    return (U8 * len(data)).from_buffer_copy(data)


def _words(kind, values):
    if any(type(v) is not int or not 0 <= v < 1 << (8 * C.sizeof(kind)) for v in values):
        raise ValueError("value out of range")
    return (kind * len(values))(*values)


def _check(code):
    if code == 1:
        raise ValueError("invalid kernel argument")
    if code == 2:
        raise RuntimeError("unsupported instruction set")
    if code == 3:
        raise MemoryError("kernel allocation failed")
    if code:
        raise RuntimeError(f"unexpected kernel status {code}")


class Kernels:
    def __init__(self, path=BUILD / "kernels.so"):
        lib = self.lib = C.CDLL(str(path))
        lib.tc_available.argtypes = [C.c_int]
        lib.tc_scan.argtypes = [C.c_int, P8, Size, P8]
        lib.tc_encode.argtypes = [C.c_int, P8, Size, P32, Size, P32, PSize]
        lib.tc_dfa.argtypes = [P32, Size, P8, P8, PSize, Size, P8, P32, P64]
        lib.tc_and.argtypes = [C.c_int, P64, P64, Size, P64]
        self.paths = tuple(i for i in range(len(NAMES)) if lib.tc_available(i))

    def prepare_scan(self, path, data):
        raw, out = _buffer(data), (U8 * len(data))()

        def run():
            _check(self.lib.tc_scan(path, raw, len(raw), out))
            return out
        return run

    def scan(self, path, data):
        return bytes(self.prepare_scan(path, data)())

    def prepare_encode(self, path, data, pairs):
        raw = _buffer(data)
        ranks = _words(U32, [v for a, b in pairs for v in (a, b)])
        out, size = (U32 * len(raw))(), Size()

        def run():
            _check(self.lib.tc_encode(path, raw, len(raw), ranks, len(ranks) // 2, out, size))
            if size.value > len(out):
                raise RuntimeError("out-of-range result length")
            return out, size.value
        return run

    def encode(self, path, data, pairs):
        out, size = self.prepare_encode(path, data, pairs)()
        return out[:size]

    def prepare_and(self, path, a, b):
        if len(a) != len(b):
            raise ValueError("bitsets have different lengths")
        left, right, out = _words(U64, a), _words(U64, b), (U64 * len(a))()

        def run():
            _check(self.lib.tc_and(path, left, right, len(left), out))
            return out
        return run

    def intersect(self, path, a, b):
        return list(self.prepare_and(path, a, b)())

    def prepare_dfa(self, machine, vocab):
        states = len(machine.table)
        if any(len(row) != 256 for row in machine.table):
            raise ValueError("expected 256 columns")
        table = _words(U32, [q for row in machine.table for q in row])
        finals = (U8 * states)(*(i in machine.finals for i in range(states)))
        vocab = tuple(vocab)
        if any(type(t) is not bytes for t in vocab) or len(set(vocab)) != len(vocab):
            raise ValueError("expected distinct byte strings")
        size = len(vocab)
        offsets = (Size * (size + 1))(*accumulate(map(len, vocab), initial=0))
        raw = _buffer(b"".join(vocab))
        width = (size + 63) // 64
        live = (U8 * states)()
        lift = (U32 * (size * states))()
        words = (U64 * (width * states))()

        def run():
            _check(self.lib.tc_dfa(table, states, finals, raw, offsets, size, live, lift, words))
            return live, lift, words
        return run

    @staticmethod
    def unpack_dfa(outputs):
        live, lift, words = outputs
        states = len(live)
        size = len(lift) // states
        width = len(words) // states
        return {"live": list(live),
                "lift": [lift[i * size:(i + 1) * size] for i in range(states)],
                "masks": [sum(words[i * width + j] << (64 * j) for j in range(width))
                          for i in range(states)]}

    def dfa(self, machine, vocab):
        return self.unpack_dfa(self.prepare_dfa(machine, vocab)())
