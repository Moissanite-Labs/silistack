"""Exercise the C ABI against independent exact oracles. Run --bench for timings."""

import argparse
import ctypes as ct
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
import subprocess
from time import perf_counter_ns

I32, U32, U64 = ct.c_int32, ct.c_uint32, ct.c_uint64
MAX = 2**32 - 1
ISA = ("auto", "scalar", "AVX2", "AVX-512F")
VOCABS = (1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 513, 4097)
SIZES = (1, 2, 7, 63, 64, 65, 127, 128, 129, 193, 255, 256, 257, 449, 511, 512, 513, 1025)


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def load():
    root = Path(__file__).resolve().parents[1]
    library = root / "build" / "libspec.so"
    if not library.is_file():
        # Direct isolated runs on a fresh checkout need the same build as Make.
        subprocess.run(["make", "-s", "build/libspec.so"], cwd=root, check=True)
    lib = ct.CDLL(str(library))
    i, u, w = (ct.POINTER(kind) for kind in (I32, U32, U64))
    lib.st_available.argtypes = [ct.c_int]
    lib.st_mass.argtypes = [ct.c_int, U32, U32, u, u, u, u, w, w]
    lib.st_accept.argtypes = [ct.c_int, U32, u, u, u, u]
    lib.st_draw.argtypes = [U32, u, u, u, U64, U64, u, u]
    lib.st_masks.argtypes = [ct.c_int, U32, U32, i, w]
    for fn in (lib.st_available, lib.st_mass, lib.st_accept, lib.st_draw, lib.st_masks):
        fn.restype = ct.c_int
    return lib


def array(kind, values):
    return (kind * len(values))(*values)


def mass_buffers(p, q, batch):
    row = U32 * len(p)
    totals = U64 * batch
    return row(*p), row(*q), row(), row(), totals(), totals()


def distributions(batch, n):
    """Vary scale within a batch and put unsigned edge cases in vector lanes."""
    rng = Random(5449)

    def partition():
        cuts = [0, *sorted(rng.randrange(MAX + 1) for _ in range(n - 1)), MAX]
        return [b - a for a, b in zip(cuts, cuts[1:])]

    for j in range(batch):
        if j == 0:
            # Two unrelated weak compositions of the same integer.
            yield partition(), partition()
        elif j == 1:
            yield [MAX] * n, [MAX] * n
        elif j == 2:
            yield [MAX] + [0] * (n - 1), [0] * (n - 1) + [MAX]
        elif j == 3 and n > 1:
            m = n // 2
            yield [MAX] * m + [0] * (n - m), [0] * (n - m) + [MAX] * m
        elif j == 4:
            yield [0] * (n - 1) + [1], [1] + [0] * (n - 1)
        elif j == 5:
            p = [2**31] * n
            q = p.copy()
            q[0] -= 1
            q[-1] += 1
            yield p, q
        else:
            p = [rng.getrandbits(32) for _ in range(n)]
            q = p.copy()
            rng.shuffle(q)
            yield p, q


def scaled(scale, probability):
    mass = scale * probability
    check(mass.denominator == 1, "nonintegral mass")
    return mass.numerator


def exact_mass(rows):
    """Derive both row totals by total variation and check each output marginal."""
    overlap, residual, accepted, rejected = [], [], [], []
    for p, q in rows:
        scale = sum(p)
        check(scale == sum(q) > 0, "invalid reference scale")
        tv = Fraction(sum(abs(x - y) for x, y in zip(p, q)), 2 * scale)
        accepted.append(scaled(scale, 1 - tv))
        rejected.append(scaled(scale, tv))
        for x, y in zip(p, q):
            joint = Fraction(y, scale) * min(1, Fraction(x, y)) if y else 0
            conditional = Fraction(max(0, x - y), rejected[-1]) if tv else 0
            check(joint + tv * conditional == Fraction(x, scale), "reference marginal")
            overlap.append(scaled(scale, joint))
            residual.append(scaled(rejected[-1], conditional))
    return tuple(bytes(array(t, a)) for t, a in zip(
        (U32, U32, U64, U64), (overlap, residual, accepted, rejected)))


def compare_mass(lib, paths, rows):
    batch, n = len(rows), len(rows[0][0])
    p = [x for row, _ in rows for x in row]
    q = [x for _, row in rows for x in row]
    buffers = mass_buffers(p, q, batch)
    expected = exact_mass(rows)
    for isa in paths:
        for buf in buffers[2:]:
            ct.memset(buf, 0xa5, ct.sizeof(buf))
        case = (ISA[isa], batch, n)
        check(lib.st_mass(isa, batch, n, *buffers) == 0, ("mass status", case))
        for name, buf, truth in zip(("overlap", "residual", "accepted", "rejected"),
                                    buffers[2:], expected):
            check(bytes(buf) == truth, ("mass bits", case, name))
        check(list(buffers[0]) == p and list(buffers[1]) == q, ("input changed", case))


def verify_accept(lib, paths, count):
    """Compare exact rational thresholds at ties and across the signed boundary."""
    edge = [(MAX, 2**31, 2**31 - 1), (MAX, 2**31, 2**31),
            (MAX, MAX, MAX - 1), (MAX, 1, MAX - 1), (MAX, 0, 0)]
    cases = edge + [(q, p, t) for q in range(1, 6)
                    for p in range(q + 2) for t in range(q)]
    proposals = [cases[i % len(cases)] for i in range(count)]
    truth = [int(Fraction(t, q) < min(1, Fraction(p, q))) for q, p, t in proposals]
    inputs = (array(U32, [q for q, _, _ in proposals]),
              array(U32, [min(p, q) for q, p, _ in proposals]),
              array(U32, [t for _, _, t in proposals]))
    for isa in paths:
        kept = array(U32, [MAX] * count)
        check(lib.st_accept(isa, count, *inputs, kept) == 0, ("accept status", isa, count))
        check(bytes(kept) == bytes(array(U32, truth)), ("accept bits", isa, count))


def verify_draws(lib, p, q):
    """Exhaust the independent ticket spaces and count the resulting law."""
    drafts = [(i, j < p[i]) for i, mass in enumerate(q) for j in range(mass)]
    fallback = [i for i, mass in enumerate(p) for _ in range(mass - q[i])] or [None]
    # Build the sampler inputs directly, without calling the native mass kernel.
    arrays = (array(U32, q), array(U32, [min(x, y) for x, y in zip(p, q)]),
              array(U32, [max(x - y, 0) for x, y in zip(p, q)]))
    counts = [0] * len(p)
    for ticket, (proposed, keep) in enumerate(drafts):
        for index, replacement in enumerate(fallback):
            token, accepted = U32(MAX), U32(MAX)
            status = lib.st_draw(len(p), *arrays, ticket, index, token, accepted)
            expected = proposed if keep else replacement
            check((status, token.value, accepted.value) == (0, expected, int(keep)),
                  ("draw", p, q, ticket, index))
            counts[token.value] += 1
    check(counts == [x * len(fallback) for x in p], ("draw law", p, q))
    return sum(counts)


def forest(batch, n):
    rng = Random(3037)
    parents, words = [], []
    for j in range(batch):
        branch = (lambda i: rng.randrange(i), lambda i: i - 1, lambda i: 0,
                  lambda i: (i - 1) // 2, lambda i: i // 3)[j]
        tree = [-1] + [branch(i) for i in range(1, n)]
        parents.extend(tree)
        # Reconstruct each whole path independently of all prior mask rows.
        for node in range(n):
            bits = 0
            while node >= 0:
                bits |= 1 << node
                node = tree[node]
            words.extend((bits >> shift) & (2**64 - 1) for shift in range(0, n, 64))
    return parents, words


def verify_masks(lib, paths, batch, n):
    parents, words = forest(batch, n)
    args = array(I32, parents), array(U64, words)
    stride = 64 * ((n + 63) // 64)
    end = (batch * n - 1) * stride
    # Root, final self, ancestor, padding, and interior bits in different words.
    flips = {0, end + n - 1, end, end + stride - 1, end + n // 2, (end // 2) + 1}
    for isa in paths:
        case = (ISA[isa], batch, n)
        check(lib.st_masks(isa, batch, n, *args) == 0, ("tree", case))
        for bit in sorted(flips):
            index, offset = divmod(bit, 64)
            args[1][index] ^= 1 << offset
            check(lib.st_masks(isa, batch, n, *args) == -1, ("mask corruption", case, bit))
            args[1][index] ^= 1 << offset
        check(list(args[0]) == parents and list(args[1]) == words, ("tree changed", case))
    return len(flips)


def verify_wide_draws(lib):
    """Cross both 32-bit boundaries in the two cumulative sums."""
    args = (array(U32, [MAX, MAX, 1, 0, 0]), array(U32, [0, 0, 1, 0, 0]),
            array(U32, [0, 0, 0, MAX, MAX]))
    cases = ((0, MAX - 1, 3, 0), (MAX, MAX, 4, 0),
             (2 * MAX - 1, 2 * MAX - 1, 4, 0), (2 * MAX, 0, 2, 1))
    for ticket, fallback, expected, keep in cases:
        token, accepted = U32(MAX), U32(MAX)
        status = lib.st_draw(5, *args, ticket, fallback, token, accepted)
        check((status, token.value, accepted.value) == (0, expected, keep), "wide draw")
    return len(cases)


def invalid_inputs(lib, paths):
    mass = mass_buffers([1, 0], [1, 0], 1)
    tree = array(I32, [-1, 0]), array(U64, [1, 3])
    accept = (array(U32, [1]), array(U32, [1]), array(U32, [0]), U32())
    for isa in (2, 3, 99):
        if isa not in paths:
            check(lib.st_available(isa) == 0, "invalid availability")
            check(lib.st_mass(isa, 1, 2, *mass) == -2, "unsupported mass")
            check(lib.st_accept(isa, 1, *accept) == -2, "unsupported accept")
            check(lib.st_masks(isa, 1, 2, *tree) == -2, "unsupported masks")

    bad_mass = [(0, 2, *mass), (1, 0, *mass), (1, 2, None, *mass[1:]),
                (1, 2, *mass_buffers([0, 0], [0, 0], 1)),
                (2, 2, *mass_buffers([1, 1, MAX, MAX], [2, 0, 0, MAX - 1], 2))]
    bad_tree = [(0, 2, *tree), (1, 0, *tree), (1, 2, tree[0], None)]
    bad_accept = [(0, *accept), (1, *accept[:3], None)]
    for index, values in product((0, 8, 16), ((0, 0, 0), (1, MAX, 0), (MAX, 1, MAX))):
        q, k, t = [MAX] * 17, [1] * 17, [0] * 17
        q[index], k[index], t[index] = values
        bad_accept.append((17, array(U32, q), array(U32, k), array(U32, t), (U32 * 17)()))
    for parents in ([0, 0], [-1, -1], [-1, 1], [-1, 2]):
        bad_tree.append((1, 2, array(I32, parents), tree[1]))
    for isa in paths:
        for i, args in enumerate(bad_mass):
            check(lib.st_mass(isa, *args) == -1, ("invalid mass", isa, i))
        for i, args in enumerate(bad_accept):
            check(lib.st_accept(isa, *args) == -1, ("invalid accept", isa, i))
        for i, args in enumerate(bad_tree):
            check(lib.st_masks(isa, *args) == -1, ("invalid tree", isa, i))

    # Zero scale, excessive overlap, overlapping deficit and surplus, overflow,
    # unequal sums, out-of-domain proposal and fallback tickets.
    bad_draw = [
        ([0], [0], [0], 0, 0),
        ([1, 1], [2, 0], [0, 0], 0, 0),
        ([1, 0], [0, 0], [1, 0], 0, 0),
        ([MAX, 1], [MAX, 0], [1, 0], 0, 0),
        ([1, 0], [0, 0], [0, 2], 0, 0),
        ([1], [1], [0], 1, 0),
        ([1], [1], [0], 0, 1),
        ([1, 0], [0, 0], [0, 1], 0, 1),
    ]
    for j, (q, overlap, residual, ticket, fallback) in enumerate(bad_draw):
        arrays = [array(U32, row) for row in (q, overlap, residual)]
        check(lib.st_draw(len(q), *arrays, ticket, fallback, U32(), U32()) == -1,
              ("invalid draw", j))
    return len(bad_mass) + len(bad_tree) + len(bad_accept) + len(bad_draw)


def verify(lib, paths):
    triples = [(x, y, 4 - x - y) for x in range(5) for y in range(5 - x)]
    small = list(product(triples, repeat=2))
    compare_mass(lib, paths, small)
    draws = sum(verify_draws(lib, p, q) for p, q in small)
    wide = verify_wide_draws(lib)
    rows, trees, flips = len(small), 0, 0
    for count in VOCABS:
        verify_accept(lib, paths, count)
    for batch, vocab in product((1, 3, 9), VOCABS):
        compare_mass(lib, paths, list(distributions(batch, vocab)))
        rows += batch
    for batch, nodes in product((1, 3, 5), SIZES):
        flips += verify_masks(lib, paths, batch, nodes)
        trees += batch
    invalid = invalid_inputs(lib, paths)
    print("native", ",".join(ISA[i] for i in paths),
          f"mass_rows={rows} decisions={sum(VOCABS)} trees={trees} bit_differences=0",
          f"enumerated_draws={draws} wide_draws={wide}",
          f"mask_flips_rejected={flips} invalid_inputs_rejected={invalid}")


def integer_mass(batch, n, p, q, overlap, residual, accepted, rejected):
    """Time integer work only. Reference fractions are outside the benchmark."""
    for row in range(batch):
        a = b = kept = 0
        for i in range(row * n, (row + 1) * n):
            x, y = p[i], q[i]
            m = x if x <= y else y
            overlap[i], residual[i] = m, x - m
            a += x
            b += y
            kept += m
        if a != b or not a:
            return -1
        accepted[row], rejected[row] = kept, a - kept
    return 0


def integer_accept(count, q, overlap, offset, kept):
    for i in range(count):
        mass, limit, ticket = q[i], overlap[i], offset[i]
        if not mass or limit > mass or ticket >= mass:
            return -1
        kept[i] = 1 if ticket < limit else 0
    return 0


def integer_masks(batch, n, parents, words):
    width = (n + 63) // 64
    for root in range(0, batch * n, n):
        for i in range(n):
            parent = parents[root + i]
            if (i == 0 and parent != -1) or (i > 0 and not 0 <= parent < i):
                return -1
            for j in range(width):
                prior = words[(root + parent) * width + j] if i else 0
                own = 1 << (i % 64) if i // 64 == j else 0
                if words[(root + i) * width + j] != prior | own:
                    return -1
    return 0


def rate(fn, args, count):
    """Warm up, calibrate the repetitions and return median units per second."""
    start = perf_counter_ns()
    check(fn(*args) == 0, "benchmark warmup")
    loops = max(1, 25_000_000 // max(1, perf_counter_ns() - start))
    times = []
    for _ in range(7):
        start = perf_counter_ns()
        for _ in range(loops):
            status = fn(*args)
        times.append(perf_counter_ns() - start)
        check(status == 0, "benchmark status")
    return count * loops * 1e9 / median(times)


def benchmark(lib, paths):
    batch, n = 16, 8192
    rng = Random(1559)
    p = [max(1, rng.getrandbits(32)) for _ in range(batch * n)]
    q = []
    for i in range(0, len(p), n):
        chunk = p[i:i + n]
        rng.shuffle(chunk)
        q.extend(chunk)
    py_mass = (batch, n, p, q, [0] * len(p), [0] * len(p), [0] * batch, [0] * batch)
    c_mass = (batch, n, *mass_buffers(p, q, batch))
    overlap = [min(x, y) for x, y in zip(p, q)]
    offsets = [rng.randrange(y) for y in q]
    py_accept = (len(q), q, overlap, offsets, [0] * len(q))
    c_accept = (len(q), array(U32, q), array(U32, overlap), array(U32, offsets), (U32 * len(q))())
    trees, size = 4, 1024
    parents, words = forest(trees, size)
    py_tree = (trees, size, parents, words)
    c_tree = (trees, size, array(I32, parents), array(U64, words))
    for label, python, native, py_args, c_args, count in (
        ("mass cells", integer_mass, lib.st_mass, py_mass, c_mass, len(p)),
        ("decisions", integer_accept, lib.st_accept, py_accept, c_accept, len(q)),
        ("mask words", integer_masks, lib.st_masks, py_tree, c_tree, len(words)),
    ):
        rates = {"Python": rate(python, py_args, count)}
        for isa in paths:
            if isa:
                rates[ISA[isa]] = rate(native, (isa, *c_args), count)
                # Outputs follow the four input arguments. Mask checks return status only.
                check(all(list(got) == ref for got, ref in zip(c_args[4:], py_args[4:])),
                      ("benchmark mismatch", label, isa))
        for label_isa, speed in rates.items():
            print(f"{label:10s} {label_isa:9s} {speed / 1e6:10.2f} M/s"
                  f" {speed / rates['scalar']:.3f}x scalar {speed / rates['Python']:.2f}x Python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="time the native and integer kernels")
    args = parser.parse_args()
    lib = load()
    paths = [i for i in range(len(ISA)) if lib.st_available(i) == 1]
    check(paths[:2] == [0, 1], "missing default or scalar path")
    (benchmark if args.bench else verify)(lib, paths)


if __name__ == "__main__":
    main()
