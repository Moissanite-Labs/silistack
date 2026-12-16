"""Verify the packed certificates without importing either reference generator."""

import argparse
import json
import subprocess
from copy import deepcopy
from fractions import Fraction
from itertools import product
from pathlib import Path


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def correct(raw, row_sum, column_sum, za, z, size):
    return raw - z * row_sum - za * column_sum + size * za * z


def coefficients(kernel):
    # Both sides are bilinear in (u, za) and (q, z). For each basis pair
    # the direct product counts the overlap of their centered supports.
    checked = 0
    for size in range(1, 129):
        for i, j in product(range(size + 1), repeat=2):
            za, z = int(i == size), int(j == size)
            raw = int(i == j < size)
            direct = size if za and z else (-1 if za or z else int(i == j))
            require(kernel(raw, 1 - za, 1 - z, za, z, size) == direct, "bilinear coefficient")
            checked += 1
    return checked


def faulty_kernels():
    # Independently remove each monomial or count a padded slot as data.
    mutants = (
        lambda d, r, c, a, z, t: -z*r - a*c + t*a*z,
        lambda d, r, c, a, z, t: d - a*c + t*a*z,
        lambda d, r, c, a, z, t: d - z*r + t*a*z,
        lambda d, r, c, a, z, t: d - z*r - a*c,
        lambda d, r, c, a, z, t: d - z*r - a*c + (t + t % 2)*a*z,
    )
    for kernel in mutants:
        try:
            coefficients(kernel)
        except ValueError:
            continue
        raise ValueError("undetected kernel mutation")
    return len(mutants)


def signed(q):
    # Convert offset binary to four-bit two's complement, then sign extend.
    bits = q ^ 8
    return bits if bits < 8 else bits - 16


def unpack(text, k):
    require(type(text) is str and len(text) == 2 * ((k + 1) // 2), "packed size")
    data = bytes.fromhex(text)
    require(data.hex() == text, "noncanonical bytes")
    if k % 2:
        require(data[-1] < 16, "dirty padding")
    return [(data[i // 2] >> (4 * (i % 2))) & 15 for i in range(k)]


def packing():
    for q, zero in product(range(16), repeat=2):
        require(signed(q) == q - 8 and signed(q) + 8 == q, "signed inverse")
        require(signed(q) - signed(zero) == q - zero, "shifted zero point")
    for hi, lo in product(range(16), repeat=2):
        byte = (hi << 4) | (lo & 15)
        require(unpack(f"{byte:02x}", 2) == [lo, hi], "byte inverse")
        if hi == 0:
            require(unpack(f"{byte:02x}", 1) == [lo], "last nibble")
    # Exercise all supported lengths and check the reverse direction.
    for k in range(1, 1025):
        data = bytearray((41 * i + k) % 256 for i in range((k + 1) // 2))
        if k % 2:
            data[-1] &= 15
        col = unpack(data.hex(), k)
        require(sum(q << (4 * i) for i, q in enumerate(col)) == int.from_bytes(data, "little"),
                "packed column inverse")


def integer(x, low, high):
    require(type(x) is int and low <= x <= high, "integer range")
    return x


def vector(xs, count):
    require(type(xs) is list and len(xs) == count, "dimension")
    return xs


def rational(pair):
    n, d = vector(pair, 2)
    require(type(n) is int and type(d) is int and d > 0, "rational type")
    x = Fraction(n, d)
    require(x.denominator == d, "unreduced rational")
    return x


def check_case(r):
    keys = "bits g k mode u za packed z scales den sa partials outer dense"
    require(set(r) == set(keys.split()), "record fields")
    bits, g, k = r["bits"], r["g"], integer(r["k"], 1, 1024)
    require(type(bits) is int and bits in (8, 16), "activation width")
    require(type(g) is int and g in (32, 64, 128), "group size")
    h = (k + g - 1) // g
    rows, packed = r["u"], r["packed"]
    m, n = integer(len(rows), 1, 16), integer(len(packed), 1, 16)
    half = 1 << (bits - 1)
    za = integer(r["za"], -half, half - 1)
    for row in vector(rows, m):
        for u in vector(row, k):
            integer(u, -half, half - 1)
    cols = [unpack(s, k) for s in vector(packed, n)]
    for key, lower, upper in (("z", 0, 15), ("scales", 1, 1_000_000)):
        for params in vector(r[key], n):
            for x in vector(params, h):
                integer(x, lower, upper)
    symmetric = za == 0 and all(x == 8 for zs in r["z"] for x in zs)
    require(r["mode"] == ("symmetric" if symmetric else "asymmetric"), "quantizer mode")
    for key in ("partials", "outer", "dense"):
        for row in vector(r[key], m):
            vector(row, n)
    sa = rational(r["sa"])
    require(sa > 0 and type(r["den"]) is int and r["den"] > 0, "scales")

    # Reuse group sums across all output cells. No centering inside the raw dot.
    spans = [range(a, min(a + g, k)) for a in range(0, k, g)]
    row_sums = [[sum(row[t] for t in span) for span in spans] for row in rows]
    col_sums = [[sum(col[t] for t in span) for span in spans] for col in cols]
    wide = 0
    for i, j in product(range(m), range(n)):
        expected = vector(r["partials"][i][j], h)
        total = 0
        for b, span in enumerate(spans):
            z = r["z"][j][b]
            raw = sum(rows[i][t] * cols[j][t] for t in span)
            dot = correct(raw, row_sums[i][b], col_sums[j][b], za, z, len(span))
            require(dot == integer(expected[b], -(2**31), 2**31 - 1), "group residual")
            shifted = sum((rows[i][t] - za) * (signed(cols[j][t]) - signed(z)) for t in span)
            require(dot == shifted, "signed residual")
            total += dot * r["scales"][j][b]
            integer(total, -(2**63), 2**63 - 1)
        require(total == integer(r["outer"][i][j], -(2**63), 2**63 - 1), "outer residual")
        require(total * sa / r["den"] - rational(r["dense"][i][j]) == 0, "dense residual")
        wide += not -(2**31) <= total < 2**31
    return m * n * h, m * n, wide


def mutations(r):
    # Inputs are asymmetric K=G+1 records. Every change must invalidate a
    # previously accepted certificate even without a digest or regeneration.
    changes = [
        (("packed", 0), "01" + r["packed"][0][2:]),
        (("packed", 0), "10" + r["packed"][0][2:]),
        (("packed", 0), r["packed"][0][:-2] + "10"),
        (("u", 0, 0), 0), (("za",), 0), (("z", 0, 0), 14),
        (("scales", 0, 0), 1), (("sa", 0), r["sa"][0] + 1),
        (("den",), r["den"] + 1), (("mode",), "symmetric"),
        (("partials", 0, 0, 0), 0), (("outer", 0, 0), 0),
        (("dense", 0, 0, 0), 0), (("z", 0), [15]),
        (("u", 0, 0), True), (("scales", 0, 0), 0),
        (("z", 0, 0), 16), (("za",), 1 << (r["bits"] - 1)),
    ]
    for path, value in changes:
        changed = deepcopy(r)
        parent = changed
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        try:
            check_case(changed)
        except ValueError:
            continue
        raise ValueError(f"undetected mutation at {path}")
    return len(changes)


def load():
    records = []
    expected = {(b, g, mode, k) for b, g, mode in
                product((8, 16), (32, 64, 128), ("symmetric", "asymmetric"))
                for k in (1, g - 1, g, g + 1, 2*g, 2*g + 17, 3*g + 5)}
    partials = outputs = wide = rejected = 0
    lines = (Path(__file__).parent / "data/gemm.jsonl").read_text("ascii").splitlines()
    for index, line in enumerate(lines, 1):
        r = json.loads(line)
        try:
            p, o, w = check_case(r)
        except ValueError as error:
            raise ValueError(f"gemm.jsonl line {index}: {error}") from error
        key = (r["bits"], r["g"], r["mode"], r["k"])
        require(key in expected, "duplicate or unexpected case")
        expected.remove(key)
        partials += p
        outputs += o
        wide += w
        if r["mode"] == "asymmetric" and r["k"] == r["g"] + 1:
            rejected += mutations(r)
        records.append(r)
    require(not expected and wide > 0, "coverage")
    print(f"gemm={len(records)} partials={partials} totals={outputs} outside_int32={wide} "
          f"residual=0 mutations_rejected={rejected}", flush=True)
    return records


def flatten(value):
    if isinstance(value, list):
        for item in value:
            yield from flatten(item)
    else:
        yield str(value)


def native_case(r):
    header = [len(r["u"]), len(r["packed"]), r["k"], r["g"], r["za"]]
    packed = [list(bytes.fromhex(s)) for s in r["packed"]]
    return " ".join(flatten([header, r["u"], packed, r["z"], r["scales"],
                             r["partials"], r["outer"]]))


def native(exe, records):
    cases = [native_case(r) for r in records if r["bits"] == 8]
    stream = "\n".join([str(len(cases)), *cases, ""])
    subprocess.run([exe], input=stream, text=True, check=True)

    # A minimal valid centered product (-128 - 1) * (15 - 2) and scale 3.
    control = "1 1 1 1 32 1 -128 15 2 3 -1677 -5031"
    subprocess.run([exe], input=control, text=True, stdout=subprocess.DEVNULL, check=True)
    bad = ["", control[:-2], control + "x", control + " 9", control.rsplit(" ", 1)[0]]
    for index, value in enumerate(("0", "17", "0", "1025", "48", "128", "-129",
                                   "31", "16", "0", "-1678", "9223372036854775808")):
        fields = control.split()
        fields[index] = value
        bad.append(" ".join(fields))
    for sample in bad:
        result = subprocess.run([exe], input=sample, text=True, capture_output=True, check=False)
        require(result.returncode == 1 and "native error:" in result.stderr
                and "Sanitizer" not in result.stderr and "runtime error:" not in result.stderr,
                f"unexpected native response to {sample!r}: {result.stderr}")
    print(f"native_malformed_rejected={len(bad)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", metavar="PROGRAM", help="also run the compiled W4A8 verifier")
    args = parser.parse_args()
    packing()
    print(f"nibbles=16 bytes=256 lengths=1024 bilinear_coefficients={coefficients(correct)} "
          f"kernel_mutants={faulty_kernels()}")
    data = load()
    if args.native:
        native(args.native, data)
