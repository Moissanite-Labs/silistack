"""Check the certificates independently of their producer, using exact arithmetic."""

import argparse
import hashlib
import json
import math
from copy import deepcopy
from fractions import Fraction as F
from itertools import pairwise
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FILES = ("lattice", "ties", "blocks", "rotations", "binary32")
WIDTH = {"exact16": 16, "exact32": 32, "mx32": 32, "nv16": 16,
         "near16": 16, "ceil16": 16}


class Rejection(ValueError):
    """A claimed identity, bound or encoding failed."""


def check(condition, message):
    if not condition:
        raise Rejection(message)


def rational(text):
    check(type(text) is str, "expected a rational string")
    x = F(text)
    check(text == str(x), "noncanonical fraction")
    return x


def keys(row, names):
    check(type(row) is dict and set(row) == set(names.split()), "unexpected fields")


def read_data():
    check({p.stem for p in DATA.glob("*.jsonl")} == set(FILES), "dataset inventory")
    rows = {}
    sums = []
    for name in sorted(FILES):
        path = DATA / (name + ".jsonl")
        raw = path.read_bytes()
        sums.append(f"{hashlib.sha256(raw).hexdigest()}  data/{path.name}\n")
        rows[name] = []
        for line in raw.splitlines(keepends=True):
            row = json.loads(line)
            canonical = json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            check(canonical.encode("ascii") == line, f"noncanonical JSON in {path.name}")
            rows[name].append(row)
    check((DATA / "SHA256SUMS").read_bytes() == "".join(sums).encode(), "SHA256SUMS")
    return rows


# Twice the magnitudes. Adding adjacent entries gives thresholds in quarters.
TWICE = (0, 1, 2, 3, 4, 6, 8, 12)
CUTS = tuple(a + b for a, b in pairwise(TWICE))


def value(code):
    return F(TWICE[code & 7], -2 if code & 8 else 2)


def encode(x, scale=F(1)):
    """No division, even at a tie. Scale zero is an explicit erasure policy."""
    if not scale:
        return 0
    lhs = 4 * abs(x.numerator) * scale.denominator
    unit = x.denominator * scale.numerator
    index = 0
    for i, cut in enumerate(CUTS):
        rhs = cut * unit
        if lhs < rhs or (lhs == rhs and i % 2 == 0):
            break
        index += 1
    return index | (8 if x < 0 else 0)


def scales():
    # Walk the grid by gaps, including the complete subnormal interval.
    grid = [F(0)]
    for i in range(126):
        gap = F(2) ** (max(1, i // 8) - 10)
        grid.append(grid[-1] + gap)
    return tuple(grid)


E4 = scales()
E8 = tuple(F(2) ** k for k in range(-127, 128))


def lattice(rows):
    expected = {}
    for code in range(16):
        magnitude = code & 7
        exp, mant = divmod(magnitude, 2)
        v = F(mant, 2) if not exp else F(2 + mant, 2) * 2 ** (exp - 1)
        check(v == abs(value(code)) and value(code ^ 8) == -value(code), "E2M1 fields")
        expected["e2m1", code] = "-0" if code == 8 else str(value(code))
    for name, grid in (("e4m3", E4), ("e8m0", E8)):
        for code, v in enumerate(grid):
            expected[name, code] = str(v)
        expected[name, len(grid)] = "nan"
    for row in rows:
        keys(row, "format code value")
        key = row["format"], row["code"]
        check(type(key[1]) is int and key in expected, "duplicate or invalid code")
        check(expected.pop(key) == row["value"], f"decoding {key}")
    check(not expected, "missing codes")


def tie_probes(rows):
    mids = tuple(F(c, 4) for c in CUTS)
    check(CUTS == (1, 3, 5, 7, 10, 14, 20), "midpoints")
    expected = (0, 2, 2, 4, 4, 6, 6)
    probes = {}
    for row in rows:
        keys(row, "x code")
        x, q = rational(row["x"]), row["code"]
        check(x not in probes and type(q) is int and q == encode(x), "probe code")
        probes[x] = q
    check(len(probes) == 47 and probes.get(0) == 0, "probe inventory")
    for sign in (1, -1):
        bit = 8 if sign == -1 else 0
        for i, m in enumerate(mids):
            q = probes.get(sign * m)
            check(q == bit + expected[i] and q % 2 == 0, "non-even tie")
            for side in (-1, 1):
                near = sign * (m + side * F(1, 2**80))
                check(probes.get(near) == bit + i + (side > 0), "missing tie flank")
        check(probes.get(sign * 7) == bit + 7, "saturation")
        check(probes.get(sign * F(1, 2**80)) == bit, "rounded zero sign")


def gap_proofs():
    # On [a,b], the distance to the nearer endpoint peaks at the midpoint.
    # Dividing by x gives 1-a/x on the left and b/x-1 on the right.
    gaps = [b - a for a, b in pairwise(map(value, range(8)))]
    check(gaps == [F(1, 2)] * 4 + [1, 1, 2], "E2M1 spacings")
    check(max(gaps[:2]) / 2 == F(1, 4), "absolute envelope")
    rel = [(b - a) / (a + b) for a, b in pairwise(map(value, range(2, 8)))]
    check(rel == [F(1, 5), F(1, 7), F(1, 5), F(1, 7), F(1, 5)], "relative envelope")
    check((E4[1], E4[8], E4[-1]) == (F(1, 512), F(1, 64), 448), "scale limits")
    for i in range(8, 120, 8):
        check(E4[i + 8] == 2 * E4[i], "eight bins per full octave")
    cells = list(pairwise(E4[8:]))
    check(max(b / a for a, b in cells) == F(9, 8), "upward scale ratio")
    check(max((b - a) / (a + b) for a, b in cells) == F(1, 17), "nearest scale error")
    check(all(b == 2 * a for a, b in pairwise(E8)), "power-of-two overhead")
    for i, (a, b) in enumerate(pairwise(E8)):
        check(cell(E8, i, a, True) == a, "exact power of two")
        t = a + a / 2**80
        check(cell(E8, i + 1, t, True) == b and 2 - F(1, 2**79) < b/t < 2,
              "near-double scale")
    check(cell(E8, 254, E8[-1], True) == E8[-1], "largest power of two")


def cell(grid, i, target, upward=False):
    """Certify membership in the claimed code's interval, including endpoints."""
    check(type(i) is int and 0 <= i < len(grid), "finite scale code")
    check(0 <= target <= grid[-1], "scale out of range")
    if upward:
        check(target <= grid[i] and (not i or grid[i - 1] < target), "ceiling cell")
    else:
        for j in (i - 1, i + 1):
            if 0 <= j < len(grid):
                margin = abs(target - grid[j]) - abs(target - grid[i])
                check(margin > 0 or (margin == 0 and i % 2 == 0), "nearest cell")
    return grid[i]


def check_scale(block, policy, target):
    i = block["code"]
    check(rational(block["ideal"]) == target, "ideal scale")
    if policy.startswith("exact"):
        check(i is None, "unrounded scale code")
        stored = target
    elif policy == "mx32":
        stored = cell(E8, i, target, True)
        if target >= E8[0]:
            check(target <= stored < 2 * target, "E8M0 overhead")
    else:
        stored = cell(E4, i, target, policy == "ceil16")
        if target >= E4[8]:
            if policy == "ceil16":
                check(target <= stored < F(9, 8) * target, "E4M3 ceiling")
            else:
                check(17 * abs(target - stored) <= target, "E4M3 nearest")
        if policy == "nv16":
            check((stored == 0) == (target <= F(1, 1024)), "scale underflow")
            check((stored >= E4[8]) == (target >= F(15, 1024)), "normal rounding")
    check(rational(block["scale"]) == stored, "stored scale")
    return stored


def measure(row, errors):
    check(rational(row["linf"]) == max(errors), "maximum error")
    check(rational(row["mse"]) * len(errors) == sum(e * e for e in errors), "MSE")


def envelope(x, d, s, error):
    """Compare with the ideal-scale quantizer AND bound the new grid directly."""
    best = abs(x - d * value(encode(x, d)))
    check(abs(error - best) <= 6 * abs(s - d), "distance between scaled grids")
    a = abs(x)
    if a > 6 * s:
        check(error == a - 6 * s, "clipping residual")
    else:
        if a >= s:
            check(5 * error <= a, "relative normal error")
        check(error <= (s / 4 if a <= 2*s else s / 2 if a <= 4*s else s), "half gap")
    check(error <= max(s, 6 * (d - s)), "block error envelope")


def native_line(x, scale, packed):
    # Scale inputs and the effective scale together to a primitive integer vector.
    operands = [scale, *x]
    unit = math.lcm(*(v.denominator for v in operands))
    nums = [v.numerator * (unit // v.denominator) for v in operands]
    divisor = math.gcd(*nums) or 1
    reduced = [n // divisor for n in nums]
    check(max(map(abs, reduced)) <= 2**20, "native integer range")
    return " ".join(map(str, [len(x), *reduced, packed])) + "\n"


def tensor(row, vectors=None):
    keys(row, "name policy global x blocks linf mse")
    policy = row["policy"]
    check(policy in WIDTH and type(row["name"]) is str, "tensor labels")
    size = WIDTH[policy]
    x = list(map(rational, row["x"]))
    check(len(x) > 0 and len(x) == size * len(row["blocks"]), "tensor shape")
    g = rational(row["global"])
    peak = max(map(abs, x))
    check(g == (peak / 2688 if policy == "nv16" and peak else 1), "global scale")
    decoded, errors = [], []
    for b, block in enumerate(row["blocks"]):
        keys(block, "code ideal scale packed mse linf")
        chunk = x[b * size:(b + 1) * size]
        d = max(map(abs, chunk)) / 6
        target = d / g
        s = g * check_scale(block, policy, target)
        packed = block["packed"]
        check(len(packed) == size and all(c in "0123456789abcdef" for c in packed),
              "packed storage")
        bits = int.from_bytes(bytes.fromhex(packed), "little")
        for i, a in enumerate(chunk):
            nibble = (bits >> (4 * i)) & 15
            check(nibble == encode(a, s), "packed code")
            decoded.append(s * value(nibble))
            errors.append(abs(a - decoded[-1]))
            envelope(a, d, s, errors[-1])
        residuals = errors[-size:]
        measure(block, residuals)
        if policy in ("near16", "nv16") and target >= E4[8]:
            # The peak can always use code ±6. All other errors are at most 18d/17.
            limit = (36 + (size - 1) * 324) * d * d
            check(289 * sum(e*e for e in residuals) <= limit, "normal-scale MSE")
        if vectors is not None:
            vectors.append(native_line(chunk, s, packed))
    measure(row, errors)
    return decoded


def witnesses(rows, vectors):
    cases = {}
    for row in rows:
        k = row["name"], row["policy"]
        check(k not in cases, "duplicate tensor")
        cases[k] = row
        decoded = tensor(row, vectors)
        if k == ("collapse", "exact16"):
            check(row["x"] == ["48"] + ["1"] * 15, "outlier block")
            check(decoded == [48] + [0] * 15 and row["mse"] == "15/16", "erasure")
            check(encode(F(1), F(4)) == 0 and encode(F(1), F(3)) == 1,
                  "unit erasure boundary")
            # Retaining a unit requires s < 4, hence the peak loses more than 24.
            boundary = 2 / value(1)
            loss = F(48) - boundary * value(7)
            check(boundary == 4 and loss**2 / 16 == 36, "clipping cost")
            clipped = [2 * value(encode(rational(a), F(2))) for a in row["x"]]
            check(clipped == [12] + [1] * 15, "clipping witness")
    names = {("collapse", "exact16"), ("range", "nv16"), ("normal", "nv16"),
             ("scale-ties", "near16")}
    for policy in ("nv16", "mx32"):
        names.add(("zero", policy))
        check(cases["zero", policy]["x"] == ["0"] * 32, "zero tensor")
        for j in range(32):
            label = f"batch-{j:02d}"
            names.add((label, policy))
            x = cases[label, policy]["x"]
            check(len(x) == 64 and x == cases[label, "mx32"]["x"], "paired tensor")
    for policy in WIDTH:
        names.update({("resolution", policy), ("isolation", policy)})
        check(cases["isolation", policy]["x"] == ["48"] + ["1"] * 31, "split input")
        resolution = (["3075/512"] + ["1/2"] * 15) * 2
        check(cases["resolution", policy]["x"] == resolution, "scale comparison")
    check(set(cases) == names, "tensor inventory")

    isolation = ("15/32", "31/32", "31/32", "23/49")
    for policy, mse in zip(("exact16", "exact32", "mx32", "nv16"), isolation):
        row = cases["isolation", policy]
        check((row["mse"], row["linf"]) == (mse, "1"), "isolation losses")
    comparison = {
        "mx32": ("2", "983049/4194304", "1/2"),
        "near16": ("1", "9/4194304", "3/512"),
        "ceil16": ("9/8", "160521/4194304", "381/512"),
        "nv16": ("448", "15/67108864", "1/2048"),
    }
    for policy, losses in comparison.items():
        row = cases["resolution", policy]
        check((row["blocks"][0]["scale"], row["mse"], row["linf"]) == losses,
              "resolution losses")
    check(F(9, 8) / F(1025, 1024) > F(17, 16), "ceiling obstruction")

    ties = cases["scale-ties", "near16"]["blocks"]
    check([rational(b["ideal"]) for b in ties] == [(a+b)/2 for a, b in pairwise(E4)],
          "scale tie coverage")
    check(all(b["code"] % 2 == 0 for b in ties), "scale tie parity")
    normal = cases["normal", "nv16"]
    check(normal["global"] == "25/672" and
          all(rational(b["ideal"]) >= E4[8] for b in normal["blocks"]), "normal tensor")
    extreme = cases["range", "nv16"]
    check(rational(extreme["x"][0]) / 6 == 896 > E4[-1], "unscaled overflow")
    check([b["code"] for b in extreme["blocks"]] == [126, 8, 1, 0, 0, 0],
          "range witnesses")
    check([b["ideal"] for b in extreme["blocks"][-3:]] == ["1/1024", "1/4096", "0"],
          "underflow targets")
    # Even without the global scale, the tiny block rounds its scale to zero.
    # The zero entries would request 0/0 under an unguarded division.
    tiny = list(map(rational, extreme["x"][-32:-16]))
    check(tiny == [F(3, 1024)] + [0] * 15, "strict underflow block")
    naive = cell(E4, 0, max(tiny) / 6)
    check(naive == 0 and tiny.count(naive) == 15, "invalid zero over zero operands")
    check(all(encode(x, naive) == 0 for x in tiny), "zero-scale guard")
    check(extreme["x"][-16:] == ["0"] * 16 and extreme["blocks"][-1]["mse"] == "0",
          "lossless zero block")


# Entrywise construction, independent of any butterfly implementation.
H = [[1 - 2 * ((i & j).bit_count() % 2) for j in range(16)] for i in range(16)]


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def rotate(x):
    return [dot(row, x) / 4 for row in H]


ROTATIONS = {
    # Peak, background, original MSE, MSE after inverse rotation
    "spike": (48, 0, 0, 0),
    "dense": (33, 1, F(15, 16), 0),
    "negative": (48, -1, F(15, 16), F(1, 2304)),
    "adverse": (48, 1, F(15, 16), F(375, 256)),
}


def rotation(row, vectors=None):
    keys(row, "name x y before after restored")
    name = row["name"]
    peak, background, before, after = ROTATIONS[name]
    x, y = [list(map(rational, row[k])) for k in ("x", "y")]
    check(x == [peak] + [background] * 15 and y == rotate(x), "rotation input/output")
    check(rotate(y) == x and dot(x, x) == dot(y, y), "orthogonal inverse")
    # Equal energy makes the ratio of crest factors exactly the peak ratio.
    check(max(map(abs, y)) < peak, "crest reduction")
    check((4 * max(map(abs, y)) == peak) == (name == "spike"), "fourfold peak")
    for phase, coords in (("before", "x"), ("after", "y")):
        r = row[phase]
        check(r["name"] == name and r["policy"] == "exact16" and r["x"] == row[coords],
              "rotation linkage")
    tensor(row["before"], vectors)
    restored = rotate(tensor(row["after"], vectors))
    check(restored == list(map(rational, row["restored"])), "restored coordinates")
    delta = [a - b for a, b in zip(restored, x)]
    check(dot(delta, delta) == 16 * after, "inverse-rotation MSE")
    check(rational(row["before"]["mse"]) == before and rational(row["after"]["mse"]) == after,
          "rotation losses")


def dyadic(bits):
    """Decode a nonnegative finite binary32 word exactly, including subnormals."""
    e, f = divmod(bits, 2**23)
    if e == 0:
        return F(f, 2**149)
    return (2**23 + f) * F(2) ** (e - 150)


def binary_cell(text, x):
    """Verify a nonzero result by its two neighbors, without computing RN32."""
    n = int(text, 16)
    check(text == f"{n:08x}" and n >> 31 == (x < 0), "binary32 sign or syntax")
    i = n & 0x7fffffff
    check(0 < i < 0x7f7fffff, "need finite positive neighbors")
    v = dyadic(i)
    lo, hi = v + dyadic(i - 1), v + dyadic(i + 1)
    twice = 2 * abs(x)
    check(lo < twice < hi or (i % 2 == 0 and twice in (lo, hi)), "binary32 rounding")
    return -v if x < 0 else v


def flip(row):
    keys(row, "x scale exact_code x_bits scale_bits quotient_bits rounded_code")
    x, s = rational(row["x"]), rational(row["scale"])
    check(s > 0 and (s.denominator & (s.denominator - 1)) != 0, "need non-dyadic scale")
    cross = 4 * x / s
    check(abs(cross) in CUTS, "exact midpoint")
    exact = encode(x, s)
    check(type(row["exact_code"]) is int and exact == row["exact_code"] and exact % 2 == 0,
          "cross-product tie")
    xp = binary_cell(row["x_bits"], x)
    sp = binary_cell(row["scale_bits"], s)
    q = binary_cell(row["quotient_bits"], xp / sp)
    i = int(row["quotient_bits"], 16) & 0x7fffffff
    check(abs(x / s) in (dyadic(i - 1), dyadic(i + 1)), "one ULP displacement")
    check(type(row["rounded_code"]) is int and encode(q) == row["rounded_code"]
          and abs(encode(q) - exact) == 1, "tie flip")
    return cross


def mutations(data):
    """Attack the semantic checks directly, bypassing the file digest."""
    def named(file, name):
        return next(r for r in data[file] if r["name"] == name)

    collapse = named("blocks", "collapse")
    extreme = named("blocks", "range")
    ties = named("blocks", "scale-ties")
    dense = named("rotations", "dense")
    binary = data["binary32"][0]
    last = next(i for i, r in enumerate(data["ties"]) if r["x"] == "5")
    cases = [
        (lattice, data["lattice"], (8, "value"), "0"),
        (lattice, data["lattice"], (1, "value"), "1/4"),
        (lattice, data["lattice"], (15, "code"), 14),
        (lattice, data["lattice"], (142, "value"), "480"),
        (lattice, data["lattice"], (399, "value"), "0"),
        (tie_probes, data["ties"], (last, "code"), 7),
        (tie_probes, data["ties"], (last + 1, "code"), 6),
        (tensor, collapse, ("x", 0), "47"),
        (tensor, collapse, ("x", 1), "2/2"),
        (tensor, collapse, ("blocks", 0, "packed"), "7000000000000000"),
        (tensor, collapse, ("blocks", 0, "ideal"), "9"),
        (tensor, collapse, ("blocks", 0, "mse"), "0"),
        (tensor, collapse, ("linf",), "0"),
        (tensor, collapse, ("mse",), "7/8"),
        (tensor, collapse, ("blocks",), []),
        (tensor, extreme, ("global",), "1"),
        (tensor, extreme, ("blocks", 0, "code"), 127),
        (tensor, extreme, ("blocks", 1, "scale"), "1/128"),
        (tensor, extreme, ("blocks", 3, "code"), 1),
        (tensor, extreme, ("blocks", 4, "packed"), "0700000000000000"),
        (tensor, ties, ("blocks", 1, "code"), 1),
        (tensor, named("blocks", "batch-00"), ("blocks", 0, "code"), 255),
        (rotation, dense, ("y", 1), "-8"),
        (rotation, dense, ("after", "x", 0), "11"),
        (rotation, dense, ("restored", 0), "32"),
        (flip, binary, ("x_bits",), "00200000"),
        (flip, binary, ("scale_bits",), "00800004"),
        (flip, binary, ("quotient_bits",), "3e800000"),
        (flip, binary, ("exact_code",), 1),
        (flip, binary, ("rounded_code",), 0),
    ]
    for verify, original, path, bad in cases:
        mutant = deepcopy(original)
        obj = mutant
        for k in path[:-1]:
            obj = obj[k]
        check(obj[path[-1]] != bad, "ineffective mutation")
        obj[path[-1]] = bad
        try:
            verify(mutant)
        except Rejection:
            continue
        raise Rejection(f"accepted mutation in {verify.__name__} at {path}")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="write integer blocks for native checks")
    args = parser.parse_args()
    data = read_data()
    gap_proofs()
    lattice(data["lattice"])
    tie_probes(data["ties"])
    vectors = []
    witnesses(data["blocks"], vectors)
    blocks = len(vectors)
    coords = sum(len(r["x"]) for r in data["blocks"])
    for i, a in enumerate(H):
        for j, b in enumerate(H):
            check(dot(a, b) == 16 * (i == j), "Gram matrix")
    check(sorted(r["name"] for r in data["rotations"]) == sorted(ROTATIONS), "rotation set")
    for row in data["rotations"]:
        rotation(row, vectors)
    observed = sorted(flip(row) for row in data["binary32"])
    check(observed == sorted(sign * t for sign in (-1, 1) for t in CUTS), "flip coverage")
    rejected = mutations(data)
    if args.export:
        args.export.write_bytes("".join(vectors).encode("ascii"))
    print(f"PASS rows={sum(map(len, data.values()))} codes={len(data['lattice'])} "
          f"even_ties=14/14 scale_ties=126/126 flips={len(observed)} "
          f"tensors={len(data['blocks'])} blocks={blocks} coordinates={coords} "
          f"rotations={len(data['rotations'])} native_vectors={len(vectors)} "
          f"mutations_rejected={rejected}")


if __name__ == "__main__":
    main()
