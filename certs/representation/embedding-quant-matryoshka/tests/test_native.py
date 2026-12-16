"""Cross-check packed native scores against independent integer dot products."""

import ctypes as ct
from pathlib import Path
from random import Random
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
PATHS = ("auto", "scalar", "AVX2", "AVX-512F")
U8, I8, I64 = ct.c_uint8, ct.c_int8, ct.c_int64


def _library():
    if not (ROOT / "build" / "libeq.so").exists():
        subprocess.run(["make", "build/libeq.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(ROOT / "build" / "libeq.so"))
    lib.eq_supported.argtypes = [ct.c_int]
    lib.eq_best.argtypes = []
    lib.eq_supported.restype = lib.eq_best.restype = ct.c_int
    for fn, dtype in ((lib.eq_binary, U8), (lib.eq_asymmetric, I8)):
        fn.argtypes = [ct.c_int, ct.c_size_t, ct.c_size_t, ct.POINTER(dtype),
                       ct.POINTER(U8), ct.POINTER(I64)]
        fn.restype = ct.c_int
    return lib


def _signs(bits, d):
    return [1 if c == "1" else -1 for c in format(bits, f"0{d}b")[::-1]]


def _corpus(d, n):
    rng = Random(d * 10000 + n)
    stride = (d + 7) // 8
    mask = (1 << d) - 1
    padding = ((1 << (8 * stride)) - 1) ^ mask
    query = rng.getrandbits(d)
    binary = _signs(query, d)
    asymmetric = [-128, 127, 0, -1, 1][:d]
    asymmetric.extend(rng.randrange(-128, 128) for _ in range(d - len(asymmetric)))

    rows = [query, mask ^ query, mask, 0] if n >= 4 else []
    rows.extend(rng.getrandbits(d) for _ in range(n - len(rows)))
    expected_binary, expected_asym = [], []
    packed = bytearray()
    for i, row in enumerate(rows):
        signs = _signs(row, d)
        expected_binary.append(sum(a * b for a, b in zip(binary, signs, strict=True)))
        expected_asym.append(sum(a * b for a, b in zip(asymmetric, signs, strict=True)))
        # The first document agrees with the query only on valid coordinates.
        packed.extend((row | (padding if i % 2 else 0)).to_bytes(stride, "little"))
    bits = (query | padding).to_bytes(stride, "little")
    return (d, (U8 * len(packed)).from_buffer(packed),
            (U8 * stride).from_buffer_copy(bits), (I8 * d)(*asymmetric),
            expected_binary, expected_asym)


def _wide_corpus():
    # Each complete byte contributes four pairs of 128 + 127. The last
    # three coordinates cross a byte boundary and the sum exceeds int32.
    blocks = 2**21 + 2**14
    d = 8 * blocks + 3
    query = b"\xaa" * (blocks + 1)
    docs = query + b"\x55" * (blocks + 1)
    signed = (I8 * d).from_buffer_copy(b"\x80\x7f" * (d // 2) + b"\x80")
    score = blocks * 4 * (128 + 127) + 128 + 127 + 128
    return (d, (U8 * len(docs)).from_buffer_copy(docs),
            (U8 * len(query)).from_buffer_copy(query), signed,
            [d, -d], [score, -score])


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = _library()
        cls.paths = [i for i in range(len(PATHS)) if cls.lib.eq_supported(i)]

    def test_dispatch(self):
        self.assertEqual(self.paths[:2], [0, 1])
        self.assertEqual(self.lib.eq_best(), max(self.paths))
        for isa in range(-1, len(PATHS) + 1):
            self.assertEqual(self.lib.eq_supported(isa), int(isa in self.paths))
            for fn in (self.lib.eq_binary, self.lib.eq_asymmetric):
                status = fn(isa, 8, 0, None, None, None)
                self.assertEqual(status, 0 if isa in self.paths else -1)

    def test_rejection_preserves_output(self):
        for fn, q in ((self.lib.eq_binary, U8(255)), (self.lib.eq_asymmetric, I8(-128))):
            doc, score = U8(1), I64(42)
            for d, n, query, docs in ((0, 1, q, doc), (1, 1, None, doc),
                                      (1, 1, q, None), (1, ct.c_size_t(-1).value, q, doc)):
                self.assertEqual(fn(0, d, n, query, docs, score), -1)
                self.assertEqual(score.value, 42)
            self.assertEqual(fn(0, 1, 1, q, doc, None), -1)

    def _check_scores(self, d, docs, bits, signed, binary, asymmetric):
        for isa in self.paths:
            for fn, q, expected in ((self.lib.eq_binary, bits, binary),
                                    (self.lib.eq_asymmetric, signed, asymmetric)):
                n = len(expected)
                out = (I64 * n)(*([2**60] * n))
                context = (PATHS[isa], fn.__name__, d, n)
                self.assertEqual(fn(isa, d, n, q, docs, out), 0, context)
                for i, score in enumerate(expected):
                    self.assertEqual(out[i], score, (context, i))
        return len(binary) + len(asymmetric)

    def test_exact_scores(self):
        dimensions = list(range(1, 66)) + [65537]
        for boundary in (128, 256, 512, 1024, 3584, 4096):
            dimensions.extend((boundary - 1, boundary, boundary + 1))
        shapes = [(d, 17) for d in dimensions]
        shapes.extend(((4095, 1), (73, 2), (1023, 3), (512, 257), (256, 4097)))
        count = sum(self._check_scores(*_corpus(d, n)) for d, n in shapes)
        count += self._check_scores(*_wide_corpus())
        detail = " ".join(f"{PATHS[i]}={count}" for i in self.paths)
        print(f"Exact native scores {detail} total={count * len(self.paths)}")


if __name__ == "__main__":
    unittest.main()
