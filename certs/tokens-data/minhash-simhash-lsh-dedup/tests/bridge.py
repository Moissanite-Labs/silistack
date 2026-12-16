"""Compare the three compiled paths with actual permutation and polygon signatures.

Run after the native test has checked processor support.
"""

import ctypes as c
from itertools import groupby, permutations, product
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORD = c.c_uint64


def signature(element):
    return c.CFUNCTYPE(c.c_int, c.POINTER(element), c.POINTER(element), c.c_size_t,
                       c.c_uint, c.c_uint, c.POINTER(WORD), c.POINTER(WORD))


class Kernels(c.Structure):
    _fields_ = [("name", c.c_char_p), ("min32", signature(c.c_uint32)),
                ("min64", signature(WORD)), ("sim", signature(WORD))]


def check(paths, op, length, r, left, right, counts, bands):
    n = len(counts)
    for path in paths:
        got = (WORD * n)()
        mask = (WORD * len(bands))()
        status = getattr(path, op)(left, right, n, length, r, got, mask)
        if status or list(got) != counts or list(mask) != bands:
            raise ValueError(f"{path.name!r} {op} mismatch at length={length}, r={r}")
    return n


def minhash(paths, matrices, best):
    total = 0
    for n, length, widths in [(4, 24, [1, 2, 3, 4, 6, 8, 12, 24]),
                              (5, best[0] * best[1], [best[1]])]:
        # All 24 orders on four tokens, then a fixed 42-row retrieval fixture.
        orders = list(permutations(range(n)))
        ranks = [orders[7 * i % len(orders)] for i in range(length)]
        signatures = [[min(perm[j] for j in range(n) if mask >> j & 1) for perm in ranks]
                      for mask in range(1, 1 << n)]
        pairs = list(product(signatures, repeat=2))
        counts = [sum(a == b for a, b in zip(x, y)) for x, y in pairs]
        if n == 4 and counts != [h for row in matrices["4"]["hits"] for h in row]:
            raise ValueError("signature fixture disagrees with collision matrix")
        for element, op, shift in [(c.c_uint32, "min32", 29), (WORD, "min64", 61)]:
            def pack(index):
                values = [rank << shift for pair in pairs for rank in pair[index]]
                return (element * len(values))(*values)

            left, right = pack(0), pack(1)
            for r in widths:
                bands = [sum(1 << (end - 1) for end in range(r, length + 1, r)
                             if x[end - r:end] == y[end - r:end]) for x, y in pairs]
                total += check(paths, op, length, r, left, right, counts, bands)
    return total


def mask_sweep(paths, curves):
    """Realise every enumerated binary match pattern with both hash widths."""
    small = [row for row in curves if "accepted_by_weight" in row]

    def length(row):
        return row["b"] * row["r"]

    total = 0
    for rows, group in groupby(sorted(small, key=length), key=length):
        cases = list(group)
        patterns = range(1 << rows)
        counts = [mask.bit_count() for mask in patterns]
        for element, op in [(c.c_uint32, "min32"), (WORD, "min64")]:
            array = element * (rows * len(patterns))
            left = array()
            high = 1 << (8 * c.sizeof(element) - 1)
            right = array(*(0 if mask >> j & 1 else high
                            for mask in patterns for j in range(rows)))
            for row in cases:
                r = row["r"]
                ends = [(((1 << r) - 1) << j, 1 << (j + r - 1)) for j in range(0, rows, r)]
                bands = [sum(end for band, end in ends if mask & band == band)
                         for mask in patterns]
                bins = [0] * (rows + 1)
                for weight, accepted in zip(counts, bands):
                    if accepted:
                        bins[weight] += 1
                if bins != row["accepted_by_weight"]:
                    raise ValueError("band mask histogram differs from certificate")
                total += check(paths, op, rows, r, left, right, counts, bands)
    return total


def words(value, bits):
    return [(value >> i) & (2**64 - 1) for i in range(0, bits, 64)]


def simhash(paths, polygons):
    total = 0
    for n, bits, widths in [(64, 64, [1, 8, 64]), (128, 256, [4, 32, 128, 256])]:
        base = [int(x, 16) for x in polygons[str(n)]["signatures"]]
        # For 256 bits, follow the first sweep with a second, rotated sweep.
        values = base if bits == n else [x + (base[(i + 17) % n] << n) for i, x in enumerate(base)]
        packed = [words(x, bits) for x in values]
        left = (WORD * (n * n * bits // 64))(*(w for x in packed for w in x * n))
        right = (WORD * len(left))(*([w for x in packed for w in x] * n))
        counts = [2 * min(abs(i - j), n - abs(i - j)) * (bits // n)
                  for i, j in product(range(n), repeat=2)]
        for r in widths:
            bands = []
            for x, y in product(values, repeat=2):
                mask = sum(1 << (i + r - 1) for i in range(0, bits, r)
                           if ((x ^ y) >> i) % (1 << r) == 0)
                bands.extend(words(mask, bits))
            total += check(paths, "sim", bits, r, left, right, counts, bands)
    return total


def read(name):
    return json.loads((ROOT / "certificates" / f"{name}.json").read_bytes())


def main():
    library = c.CDLL(str(ROOT / "native" / "build" / "kernels.so"))
    paths = [Kernels.in_dll(library, name) for name in ("scalar", "avx2", "avx512f")]
    banding = read("banding")
    best = banding["design"]["feasible"][0]
    matches = minhash(paths, read("minhash")["universes"], best)
    masks = mask_sweep(paths, banding["curves"])
    distances = simhash(paths, read("geometry")["polygons"])
    print(f"Certificate fixtures per path: {matches} MinHash, {masks} mask and {distances} SimHash comparisons")


if __name__ == "__main__":
    main()
