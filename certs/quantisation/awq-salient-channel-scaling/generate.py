"""Deterministic fixtures. The verifier never imports this module."""

from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def encode(value):
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return str(value)


def quantize(row, bits, width):
    steps, codes, recon = [], [], []
    for base in range(0, len(row), width):
        block = row[base:base + width]
        step = max(map(abs, block)) / (2 ** (bits - 1) - 1)
        steps.append(step)
        for weight in block:
            code = round(weight / step) if step else 0
            codes.append(code)
            recon.append(code * step)
    return steps, codes, recon


def matmul(w, x):
    return [[sum(u * v for u, v in zip(row, col)) for col in zip(*x)]
            for row in w]


def matrix(name, w, x, s, bits=4, width=None):
    w = [list(map(F, row)) for row in w]
    x = [list(map(F, row)) for row in x]
    s = list(map(F, s))
    width = width or len(s)
    sw = [[v * c for v, c in zip(row, s)] for row in w]
    sx = [[v / c for v in row] for row, c in zip(x, s)]
    steps, codes, recon = zip(*(quantize(row, bits, width) for row in sw))
    y, yhat = matmul(w, x), matmul(recon, sx)
    loss = sum((a - b) ** 2 for r, h in zip(y, yhat) for a, b in zip(r, h))
    channel, cap = [], []
    for j, series in enumerate(sx):
        energy = sum(v * v for v in series)
        channel.append(energy * sum((a[j] - b[j]) ** 2 for a, b in zip(sw, recon)))
        cap.append(energy * sum(row[j // width] ** 2 for row in steps) / 4)
    return dict(name=name, bits=bits, width=width, w=encode(w), x=encode(x), s=encode(s),
                y=encode(y), steps=encode(steps), codes=codes, yhat=encode(yhat),
                loss=str(loss), channel=encode(channel), cap=encode(cap))


def matrices():
    # Paired cases keep the original activations fixed as the scale changes.
    for label, row, scales in [
        ("grid", [1, 7], [1, F(3, 2)]),
        ("sharp", [F(1, 2), 7], [1, 3]),
        ("expand", [1, 7, F(3, 2)], [1, 7, F(21, 2)]),
    ]:
        x = [[32, -32], [1, 1], [-1, 1]][:len(row)]
        for i, scale in enumerate(scales):
            yield matrix(f"{label}-{i}", [row], x, [scale] + [1] * (len(row) - 1))
    for scale in (1, 4, 7):
        yield matrix(f"conflict-{scale}", [[1, 4], [4, 4]], [[16, 16], [1, -1]], [scale, 1])
    for scale in (1, 4, 7):
        yield matrix(f"forced-{scale}", [[1, 4, 0], [4, 4, F(4, 7)]],
                     [[16]*4, [1, -1, 1, -1], [1, 1, -1, -1]], [scale, 1, 1])
    for scale in (1, 4):
        yield matrix(f"uniform-{scale}", [[1, 4]], [[1, 1], [1, -1]], [scale, 1])
    yield matrix("zero", [[0, 0, 0], [0, 0, -1]], [[1], [2], [3]], [1, 2, 3], 3, 2)
    for i in range(96):
        n, m, tokens = 2 + i % 8, 1 + i % 3, 1 + i % 5
        w = [[F((k * k + 11 * k + 17 * j + 13 * i) % 41 - 20, 2 + (i + k + j) % 9)
              for k in range(n)] for j in range(m)]
        x = [[F((7 * k + 5 * t + i) % 17 - 8, 1 + (k + t) % 5)
              for t in range(tokens)] for k in range(n)]
        s = [F(1 + (5 * k + 3 * i) % 13, 1 + (7 * k + i) % 8) for k in range(n)]
        yield matrix(f"rational-{i}", w, x, s, (3, 4, 8)[i % 3], 1 + (i // 3) % n)


def groups():
    for row, powers, scale, bits in product(
        ([3, 14, 21, 0], [1, -7, -14, 0], [-5, 0, 1, -3], [4, 4, 4, 4],
         [3, 0, 0, 0], [1, -4, 2, 0, -3, 0, 0, 1]),
        ((256, 3), (1, 1024), (1, 0), (0, 1)),
        (1, F(3, 2), 2, 4, 7, 12), (3, 4, 8)
    ):
        w, scale = list(map(F, row)), F(scale)
        whole, q, _ = quantize(w, bits, len(w))
        split, subq, _ = quantize(w, bits, len(w) // 2)
        opt = max(map(abs, w)) / abs(w[0])

        def proxy(t):
            step = quantize([t * w[0], *w[1:]], bits, len(w))[0][0]
            return step ** 2 * (powers[0] / t ** 2 + powers[1]) / 12

        yield dict(w=encode(w), bits=bits, A=powers[0], B=powers[1], s=str(scale),
                   whole=str(whole[0]), split=encode(split), q=q, subq=subq,
                   kink=str(opt), trial=str(proxy(scale)), boundary=str(proxy(opt)))


def grid_certificate(weights):
    # Each row of X has constant magnitude a_j and the sign of Walsh row j.
    # Orthogonality gives SSE = 32 sum_j (a_j e_j)^2.
    roots = [4] + [1] * 16
    a = [u**4 for u in roots]
    grid = []
    for k in range(5):
        s = [F(u, 2)**k for u in roots]
        scaled = [w * z for w, z in zip(weights, s)]
        delta = max(map(abs, scaled)) / 7
        q = [round(v / delta) for v in scaled]
        gains = [x / z for x, z in zip(a, s)]
        sse = 32 * sum(((v - delta * c) * g)**2
                       for v, c, g in zip(scaled, q, gains))
        proxy = delta**2 * sum(g**2 for g in gains) / 12
        grid.append(dict(alpha=str(F(k, 4)), s=list(map(str, s)), q=q,
                         delta=str(delta), sse=str(sse), proxy=str(proxy)))
    winners = {}
    for metric in ("sse", "proxy"):
        best = min(F(row[metric]) for row in grid)
        winners[metric] = [row["alpha"] for row in grid if F(row[metric]) == best]
    return dict(w=weights, a=a, grid=grid, winners=winners)


def grid_cases():
    # Every grid point wins on some member of this family.
    for r in range(5):
        yield grid_certificate([1] + [4**r] * 16)
    for peak in (21, 111):
        yield grid_certificate([1] + [peak, -1] * 8)
    yield grid_certificate([1] + [14] * 16)


def range_cases():
    yield {
        "kind": "binary16", "w": "2047/256", "x": "1/2048", "s": 16384,
        "scaled_w": "131008", "scaled_x": "1/33554432", "wx": "2047/524288",
        "lo": "1/16777216", "hi": "8192",
        "clamped_w": "65504", "clamped_x": "1/16777216",
    }
    for bits in (3, 4, 8):
        q = 2 ** (bits - 1) - 1
        for lo, hi in ((-3, 3), (-3, 0), (0, 3), (-1, 3), (-3, 2)):
            matched = F(hi - lo, 2 * q)
            full = F(hi - lo, 2 * q + 1)
            yield {
                "kind": "span", "bits": bits, "low": lo, "high": hi,
                "q": q, "sym": str(F(max(-lo, hi), q)),
                "next_ratio": str(F(q, 2 * q + 1)),
                "matched": str(matched), "full": str(full),
                "z_matched": round(-lo / matched), "z_full": round(-lo / full),
            }


def artifacts():
    sources = {"matrices": matrices(), "groups": groups(),
               "power": grid_cases(), "edges": range_cases()}
    sums = []
    for stem, rows in sorted(sources.items()):
        name = f"data/{stem}.jsonl"
        payload = "".join(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False) + "\n" for row in rows).encode("ascii")
        sums.append(f"{sha256(payload).hexdigest()}  {name}\n")
        yield name, payload
    yield "SHA256SUMS", "".join(sums).encode("ascii")


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("usage: generate.py [--check]")
    for name, payload in artifacts():
        path = ROOT / name
        if sys.argv[1:]:
            if path.read_bytes() != payload:
                raise SystemExit(f"regeneration mismatch in {name}")
        else:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(payload)
    print("Regeneration matched" if sys.argv[1:] else "Wrote data and SHA256SUMS")


if __name__ == "__main__":
    main()
