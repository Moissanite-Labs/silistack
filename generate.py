"""Construct rational certificates in orthonormal coordinates."""

import argparse
from fractions import Fraction as F
import json
from pathlib import Path


def householder(vector):
    """Return the columns of the reflection normal to vector."""
    scale = F(2, sum(x * x for x in vector))
    return [[int(i == j) - scale * x * y for i, x in enumerate(vector)]
            for j, y in enumerate(vector)]


def rows(columns):
    return [list(row) for row in zip(*columns, strict=True)]


def combination(*terms):
    return [sum(weight * column[i] for weight, column in terms)
            for i in range(len(terms[0][1]))]


def triangle(t, sign):
    # The other leg has unit length.
    return F(sign * (t * t - 1), 2 * t), F(t * t + 1, 2 * t)


def geometry(case, height, width, rank):
    frame = householder([1] * height)
    rotation = householder(range(1, rank + 1))
    b = [combination(*zip(column, frame[:rank], strict=True)) for column in rotation]
    columns = {key: [] for key in ("w0", "a", "unit", "merged", "g", "dv")}
    vectors = {key: [] for key in ("c0", "c", "m", "dm", "delta_m", "delta_d", "x")}
    for j in range(width):
        # Only the first rank coordinates change. Repeated transverse axes
        # meet a different triangle, so columns can span the entire space.
        h = j % (height - rank)
        k = h % rank
        e, f = frame[k], frame[rank + h]
        third = frame[rank + (h + 1) % (height - rank)]
        t0, t = j + 2, j + 3 + case % 3
        if j % 2:
            t0, t = t, t0
        p0, q0 = triangle(t0, 1)
        p, q = triangle(t, -1 if (case + j) % 4 == 0 else 1)
        scale = F(2 + (case + j) % 5, 3 + j % 3)
        c0, c = scale * q0, scale * q
        m = (-1 if (case + j) % 5 == 1 else 1) * F(j + 3, 2 + case % 5)
        columns["w0"].append(combination((scale * p0, e), (scale, f)))
        columns["a"].append([scale * (p - p0) * col[k] for col in rotation])
        u = combination((p / q, e), (1 / q, f))
        columns["unit"].append(u)
        columns["merged"].append([m * value for value in u])

        # Prescribe the gradient in a moving frame so its radial coefficient
        # and perpendicular component are known before any projection.
        perpendicular = combination((1 / q, e), (-p / q, f))
        alpha = F(0) if j % 4 == 1 else F(1 - 2 * j, 2 + case % 3)
        beta = F(0) if j % 4 == 0 else F(j + 2, 5)
        gamma = F(0) if j % 4 == 0 else F(case + 1, j + 3)
        tangent = combination((beta, perpendicular), (gamma, third))
        columns["g"].append(combination((alpha, u), (1, tangent)))
        columns["dv"].append([m * value / c for value in tangent])
        vectors["dm"].append(alpha)
        vectors["c0"].append(c0)
        vectors["c"].append(c)
        vectors["m"].append(m)
        vectors["delta_m"].append(c - c0)
        vectors["delta_d"].append(1 - (1 + p * p0) / (q * q0))
        vectors["x"].append(F((-1) ** j * (case + 1), j + 2))

    # Form the output from unit directions with the input scaled by m.
    factors = [x * m for x, m in zip(vectors["x"], vectors["m"], strict=True)]
    out = combination(*zip(factors, columns["unit"], strict=True))
    return dict(vectors, b=rows(b), out=out,
                **{key: rows(value) for key, value in columns.items()})


def scaling(d):
    frame = householder(range(1, d + 1))
    if d == 2:
        lengths, s = [F(1), F(1)], [F(2), F(1, 2)]
    else:
        offsets = [F((-1) ** j * (j + 1), d + 1) for j in range(d)]
        s = [1 + delta for delta in offsets]
        # In dimension four all singular values tie.
        lengths = [1 / abs(delta) if d == 4 else F(2 + (j + d // 2) % d, d + 1)
                   for j, delta in enumerate(offsets)]
    w0 = rows([[c * v for v in col] for c, col in zip(lengths, frame, strict=True)])
    costs = sorted((c * (ratio - 1)) ** 2 for c, ratio in zip(lengths, s, strict=True))
    return dict(w0=w0, s=s, errors=[sum(costs[:d - r], F(0)) for r in range(d + 1)])


def write(path, records):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":"), default=str))
            stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "data")
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    shapes = [(7, 6), (8, 9), (9, 9), (10, 8), (12, 12), (14, 13)]
    write(directory / "geometry.jsonl",
          (geometry(3 * index + r - 1, height, width, r)
           for index, (height, width) in enumerate(shapes) for r in (1, 2, 3)))
    write(directory / "scaling.jsonl", (scaling(d) for d in range(2, 10)))


if __name__ == "__main__":
    main()
