"""Compare the public C ABI with independently evaluated integer certificates."""

import ctypes as ct
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attention import make_batch, certify
from traces import replay

PATHS = ("scalar", "avx2", "avx512f", "auto")
I, N, P = ct.c_int, ct.c_size_t, ct.c_void_p
I64 = ct.c_int64


def library():
    path = ROOT / "build/libkv.so"
    if not path.exists() or any((ROOT / "csrc" / f).stat().st_mtime_ns > path.stat().st_mtime_ns
                                for f in ("kv.c", "kv.h")):
        subprocess.run(["make", "--quiet", "build/libkv.so"], cwd=ROOT, check=True)
    lib = ct.CDLL(str(path))
    lib.kv_supported.argtypes = [I]
    lib.kv_supported.restype = I
    lib.kv_attention.argtypes = [I, I, N, N, N, N, N, ct.POINTER(ct.c_uint32),
                                 P, P, P, ct.POINTER(I64), ct.POINTER(I64)]
    lib.kv_attention.restype = I
    lib.kv_copy.argtypes = [I, P, P, N]
    lib.kv_copy.restype = I
    return lib


def layouts(batch, req):
    """Present the very same logical input three ways, padding unused slots."""
    size = batch["B"] * batch["H"] * batch["D"]
    yield "batch", batch["M"], req["table"], batch["k"], batch["v"]
    n = len(req["table"])
    for label, order in (("dense", list(range(n))), ("reverse", list(reversed(range(n))))):
        buffers = []
        for key in ("k", "v"):
            data = [37] * (size * n)
            for b, page in enumerate(order):
                chunk = req[key][b * size:(b + 1) * size]
                data[page * size:page * size + len(chunk)] = chunk
            buffers.append(data)
        yield label, n, order, *buffers


class Native(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = library()
        cls.paths = [isa for isa in range(len(PATHS)) if cls.lib.kv_supported(isa)]

    def test_batches(self):
        queries = 0
        for bits in (8, 16):
            elem = ct.c_int8 if bits == 8 else ct.c_int16
            for B in (4, 8, 16, 32):
                for seed in range(4):
                    batch = make_batch(seed, B, bits)
                    H, D = batch["H"], batch["D"]
                    expected = certify(batch)["requests"]
                    for index, req in enumerate(batch["requests"]):
                        L = req["L"]
                        q = (elem * (H * D))(*req["q"])
                        for label, M, table, keys, values in layouts(batch, req):
                            pages = (ct.c_uint32 * len(table))(*table)
                            k = (elem * len(keys))(*keys)
                            v = (elem * len(values))(*values)
                            for isa in self.paths:
                                with self.subTest(bits=bits, B=B, seed=seed, req=index,
                                                  layout=label, path=PATHS[isa]):
                                    scores = (I64 * (L * H))()
                                    out = (I64 * (H * D))()
                                    rc = self.lib.kv_attention(isa, bits, B, M, L, H, D,
                                                               pages, q, k, v, scores, out)
                                    self.assertEqual(rc, 0)
                                    self.assertEqual(list(scores), expected[index]["scores"])
                                    self.assertEqual(list(out), expected[index]["out"])
                                    queries += 1
        self.assertEqual(queries, 32 * 4 * 3 * len(self.paths))

    def test_dispatch_and_full_width(self):
        self.assertIn(0, self.paths)
        self.assertIn(3, self.paths)
        self.assertFalse(self.lib.kv_supported(4))
        pages = (ct.c_uint32 * 2)(1, 0)
        for bits in (8, 16):
            lowest = -(1 << (bits - 1))
            elem = ct.c_int8 if bits == 8 else ct.c_int16
            for D in (1, 7, 8, 15, 16, 17, 31, 32, 33, 127, 128, 129):
                data = (elem * (8 * D))(*([lowest] * (8 * D)))
                for isa in self.paths:
                    out, scores = (I64 * D)(), (I64 * 5)()
                    rc = self.lib.kv_attention(isa, bits, 4, 2, 5, 1, D, pages,
                                               data, data, data, scores, out)
                    self.assertEqual(rc, 0)
                    self.assertEqual(list(scores), [D * lowest ** 2] * 5)
                    self.assertEqual(list(out), [5 * D * lowest ** 3] * D)

    def test_live_tenants(self):
        """Every byte packs one unsigned key and one signed 4-bit value."""
        queries = copies = 0
        for B in (4, 8, 16, 32):
            for seed in (0, 1):
                prior = None
                for row in replay(B, seed):
                    state = row["state"]
                    M = state["M"]
                    raw = bytes.fromhex("".join(state["pages"]))
                    k = (ct.c_int8 * (M * B))(*(x >> 4 for x in raw))
                    v = (ct.c_int8 * (M * B))(*((x + 8) % 16 - 8 for x in raw))
                    for isa in self.paths:
                        if row["copy"]:
                            source, target = row["copy"]
                            _, name, token = row["event"]
                            old = bytes.fromhex(prior["pages"][source])
                            dst = (ct.c_ubyte * B)()
                            self.assertEqual(self.lib.kv_copy(isa, dst, old, B), 0)
                            self.assertEqual(bytes(dst), old)
                            dst[len(bytes.fromhex(prior["tokens"][name])) % B] = token
                            self.assertEqual(bytes(dst).hex(), state["pages"][target])
                            copies += 1
                        for name, table in state["tables"].items():
                            seq = bytes.fromhex(state["tokens"][name])
                            pages = (ct.c_uint32 * len(table))(*table)
                            out, scores = (I64 * 1)(), (I64 * len(seq))()
                            q = (ct.c_int8 * 1)(1)
                            rc = self.lib.kv_attention(isa, 8, B, M, len(seq), 1, 1,
                                                       pages, q, k, v, scores, out)
                            self.assertEqual(rc, 0)
                            self.assertEqual(list(scores), [x // 16 for x in seq])
                            expected = sum((x >> 4) * ((x & 7) - (x & 8)) for x in seq)
                            self.assertEqual(out[0], expected)
                            queries += 1
                    prior = state
        self.assertEqual(queries, 8 * 71 * len(self.paths))
        self.assertEqual(copies, 8 * 3 * len(self.paths))

    def test_copy_canaries(self):
        for isa in self.paths:
            for n in (0, 1, 4, 8, 16, 31, 32, 33, 63, 64, 65, 127, 256, 4096):
                raw = bytes((i * 131 + 17) % 256 for i in range(n + 5))
                src = ct.create_string_buffer(raw, len(raw))
                dst = ct.create_string_buffer(b"~" * (n + 5), n + 5)
                self.assertEqual(self.lib.kv_copy(isa, ct.byref(dst, 2), ct.byref(src, 1), n), 0)
                self.assertEqual(bytes(dst), b"~~" + raw[1:n + 1] + b"~~~")
                self.assertEqual(bytes(src), raw)


if __name__ == "__main__":
    unittest.main()
