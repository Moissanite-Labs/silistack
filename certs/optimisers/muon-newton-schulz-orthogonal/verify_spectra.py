"""Check polynomial identities, exact Bernstein expansions and integer orbit bounds."""

import json
from fractions import Fraction as F
from math import comb
from pathlib import Path

# Ascending powers, including the zero coefficients.
P = [0, F(3, 2), 0, F(-1, 2)]
H = [0, F(15, 8), 0, F(-5, 4), 0, F(3, 8)]
M = [0, F(6889, 2000), 0, F(-191, 40), 0, F(4063, 2000)]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def multiply(*factors):
    out = [F(1)]
    for factor in factors:
        tmp = [0] * (len(out) + len(factor) - 1)
        for i, a in enumerate(out):
            for j, b in enumerate(factor):
                tmp[i+j] += a*b
        out = tmp
    return out


def complement(p):
    return [1 - p[0]] + [-x for x in p[1:]]


def identities():
    d, e = [1, -1], [1, 0, -1]
    require(complement(P) == multiply(d, d, [1, F(1, 2)]), "cubic error")
    require(complement(multiply(P, P)) == multiply(e, e, [1, 0, F(-1, 4)]),
            "squared cubic error")
    require(complement(H) == multiply(d, d, d, [1, F(9, 8), F(3, 8)]), "quintic error")
    for p, lift in ((P, [F(1, 2)]), (H, [F(7, 8), 0, F(-3, 8)])):
        delta = p[:]
        delta[1] -= 1
        require(delta == multiply([0, 1], e, lift), "monotone lift polynomial")
    require(sum(P) == sum(H) == 1 and sum(M) == F(701, 1000), "unit values")
    for p in (P, H, M):
        require(all(x == 0 for x in p[::2]), "oddness")
    # y=t^2, next y = y(3-y)^2/4. Compare its increment coefficient by coefficient.
    step = multiply([0, F(1, 4)], [3, -1], [3, -1])
    step[1] -= 1
    require(step == multiply([0, F(1, 4)], [-1, 1], [-5, 1]), "escape threshold")
    # Rational column matrices with irrational singular values sqrt(3) and sqrt(5).
    for x, factor in (((1, 1, 1), 0), ((1, 2), -1)):
        gram = [[a*b for b in x] for a in x]
        image = [F(3*a - sum(b*c for b, c in zip(row, x)), 2) for a, row in zip(x, gram)]
        require(image == [factor*a for a in x], "boundary column")
    threshold = F(BANDS["small"][1], 1000)
    require(M[1] + M[3]*threshold**2 > 3 and M[5] > 0, "small-input growth")
    require(3**3 * F(1, 100) >= threshold, "three-step entry")
    require(0 < P[1]**5 / 10000 < M[1]**5 / 10000 < 1, "small-mode domain")
    require(M[3] + M[5] < 0 and 484 < M[1]**5 < 485, "slope ceiling")
    require(F(3, 2)**5 / 10000 == F(243, 320000), "conditioning")


def reject(check, bad):
    try:
        check(bad)
    except ValueError:
        return 1
    raise RuntimeError("accepted a corrupted certificate")


def check_point(row, t):
    require(row.keys() == {"point", "images"} and row["point"] == str(t), "point coverage")
    # Use error forms for the classical maps and a cleared denominator for Muon.
    n, d = t.numerator, t.denominator
    values = [1 - (1-t)**2 * (2+t) / 2,
              1 - (1-t)**3 * (8+9*t+3*t*t) / 8,
              F(6889*n*d**4 - 9550*n**3*d**2 + 4063*n**5, 2000*d**5)]
    require(row["images"] == list(map(str, values)), "point image")
    y = t*t
    if 0 < t and y < 3 and t != 1:
        require(0 < values[0] < 1 and 0 < 1-values[0]**2 < (1-y)**2, "cubic basin")
    if 0 < t < 1:
        require(t < values[0] and t < values[1] < 1, "monotone lift")
    return values[0]


def points(rows):
    extras = {F(9, 5), F(1, 100), F(1, 10000), F(27, 125), F(65, 16)}
    grid = sorted({F(i, 64) for i in range(-160, 161)} | extras | {-x for x in extras})
    cubic = {}
    rejected = 0
    for row, t in zip(rows, grid, strict=True):
        cubic[t] = check_point(row, t)
        for i in range(3):
            images = row["images"][:]
            images[i] = str(F(images[i]) + 1)
            rejected += reject(lambda r: check_point(r, t), dict(row, images=images))
        rejected += reject(lambda r: check_point(r, t), dict(row, point=str(t+1)))
    require(all(cubic[t] == t for t in (-1, 0, 1)), "fixed points")
    require(cubic[F(9, 5)] == -F(27, 125) and cubic[2] == -1, "sign reversal")
    require(cubic[F(5, 2)] == -F(65, 16) and cubic[-F(65, 16)] == F(224705, 8192) > 27,
            "escaping orbit")
    return rejected


# Endpoints below are thousandths. Prove complete coverage, independent of subdivision.
BANDS = {"small": (0, 270, 0, 1203), "invariant": (270, 1203, 681, 1203),
         "up": (681, 760, 1036, 1136), "down": (1036, 1136, 681, 760)}


def check_piece(row, start):
    require(row.keys() == {"band", "left", "right", "controls"}, "piece schema")
    name = row["band"]
    require(name in BANDS, "unknown band")
    _, end, lo, hi = BANDS[name]
    l, r = row["left"], row["right"]
    require(type(l) is type(r) is int and start == l < r <= end, "interval coverage")
    b = [F(x) for x in row["controls"]]
    require(len(b) == 6 and list(map(str, b)) == row["controls"], "control encoding")
    require(lo <= min(b)*1000 <= max(b)*1000 <= hi, "Bernstein hull")
    # Expand in the original variable t, clearing the common (r-l)^5 denominator.
    actual = [0] * 6
    for j, weight in enumerate(b):
        factors = [[-l, 1000]]*j + [[r, -1000]]*(5-j)
        for i, c in enumerate(multiply(*factors)):
            actual[i] += weight * comb(5, j) * c
    require(actual == [c*(r-l)**5 for c in M], "Bernstein residual")


def bands(rows):
    cursor = {k: v[0] for k, v in BANDS.items()}
    rejected = 0
    for row in rows:
        name = row["band"]
        start = cursor[name]
        check_piece(row, start)
        rejected += reject(lambda r: check_piece(r, start), dict(row, band=""))
        for j in range(6):
            b = row["controls"][:]
            b[j] = str(F(b[j]) + F(1, 10**12))
            rejected += reject(lambda r: check_piece(r, start), dict(row, controls=b))
        for field in ("left", "right"):
            rejected += reject(lambda r: check_piece(r, start), dict(row, **{field: row[field]+1}))
        cursor[name] = row["right"]
    require(all(cursor[k] == v[1] for k, v in BANDS.items()), "incomplete band")
    return rejected


SCALE = 10**18
CASES = [("cubic", "1/100", 13), ("muon", "1/100", 5), ("muon", "1", 5),
         ("cubic", "conditioned", 5), ("muon", "conditioned", 5)]


def check_orbit(row, case):
    name, seed, count = case
    require(row.keys() == {"orbit", "seed", "boxes"} and
            (row["orbit"], row["seed"]) == (name, seed), "orbit coverage")
    boxes, d = row["boxes"], SCALE
    require(len(boxes) == count + 1, "orbit length")
    for l, h in boxes:
        require(type(l) is type(h) is int and 0 < l <= h, "positive integer box")
    l, h = boxes[0]
    if seed == "conditioned":
        require(h == l+1 and 100000001*l*l < d*d < 100000001*h*h, "normalized seed")
    else:
        require(l == h == d*F(seed), "rational seed")

    def scaled(x, y):
        # Positive terms use x, negative term uses y. Return numerator and denominator.
        if name == "cubic":
            return 3*x*d*d - y**3, 2*d*d
        return 6889*x*d**4 - 9550*y**3*d*d + 4063*x**5, 2000*d**4

    for low, high in boxes[1:]:
        a, den = scaled(l, h)
        b, _ = scaled(h, l)
        require(low*den <= a < (low+1)*den and (high-1)*den < b <= high*den, "orbit step")
        l, h = low, high
    if seed == "conditioned":
        ceiling = P[1] if name == "cubic" else M[1]
        require(h < ceiling**5 * boxes[0][0], "slowdown upper bound")
        if name == "muon":
            require(l > 484 * boxes[0][1], "realized gain")
    elif name == "cubic":
        require(all(10*y < 7*d for _, y in boxes[:11]) and 10*boxes[11][0] > 7*d,
                "first cubic crossing")
        require(10*boxes[12][1] < 9*d < 10*boxes[13][0], "higher tolerance crossing")
    else:
        require(681*d < 1000*l <= 1000*h < 700*d, "five-step counterexample")
        if seed == "1/100":
            require(698917*d < 10**6*l <= 10**6*h < 698918*d, "tight enclosure")


def orbits(rows):
    rejected = 0
    for row, case in zip(rows, CASES, strict=True):
        check_orbit(row, case)
        for i in range(len(row["boxes"])):
            for j in range(2):
                boxes = [pair[:] for pair in row["boxes"]]
                boxes[i][j] += 1
                rejected += reject(lambda r: check_orbit(r, case), dict(row, boxes=boxes))
        for key in ("orbit", "seed"):
            rejected += reject(lambda r: check_orbit(r, case), dict(row, **{key: ""}))
    return rejected


def main():
    identities()
    rows = []
    path = Path(__file__).resolve().parent / "data" / "spectra.jsonl"
    for line in path.read_bytes().decode("ascii").splitlines(keepends=True):
        row = json.loads(line)
        require(type(row) is dict and line == json.dumps(row, sort_keys=True, separators=(",", ":"))
                + "\n", "noncanonical spectrum row")
        rows.append(row)
    samples, pieces, traces = ([row for row in rows if k in row] for k in ("point", "band", "orbit"))
    require(rows == samples + pieces + traces, "unexpected record or order")
    rejected = points(samples) + bands(pieces) + orbits(traces)
    print(f"PASS points={len(samples)} Bernstein_pieces={len(pieces)} orbits={len(traces)} "
          f"polynomial_residual=0 mutations_rejected={rejected}")


if __name__ == "__main__":
    main()
