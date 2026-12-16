"""Produce deterministic exact token-routing certificates using only the standard library."""

import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from math import comb
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"


def positions(n):
    return range(1, n + 1)


def route(r, c):
    # A stable descending sort preserves ascending position within a tie.
    ranked = sorted(positions(len(r)), key=lambda i: r[i - 1], reverse=True)
    return sorted(ranked[:c])


def attention(x, s, *, causal):
    a = []
    for i in s:
        raw = [1 + (x[i - 1] - x[j - 1]) ** 2 if not causal or j <= i else Q(0) for j in s]
        total = sum(raw)
        a.append([w / total for w in raw])
    return a


def apply_block(x, r, s):
    """Compute compact attention and scatter gated scalar updates."""
    a = attention(x, s, causal=True)
    f, out = [], x.copy()
    for i, row in zip(s, a):
        f.append(1 + sum(w * x[j - 1] for w, j in zip(row, s)))
        out[i - 1] += r[i - 1] * f[-1]
    return a, f, out


def blocks():
    for n in range(1, 10):
        scores = [
            [Q(n + 1 - 2 * i, 3) for i in positions(n)],
            [Q((-1) ** i * i, n + 2) for i in positions(n)],
            [Q(i % 3, 5) for i in positions(n)],
            [Q(0)] * n,
        ]
        for case, r in enumerate(scores):
            x = [Q((-1) ** (i + case) * i, i + case + 1) for i in positions(n)]
            u = [Q((-1) ** i * (i + case), n + 1) for i in positions(n)]
            for c in positions(n):
                s = route(r, c)
                a, f, out = apply_block(x, r, s)
                grad = [Q(0)] * n
                ungated = x.copy()
                for j, value in zip(s, f):
                    grad[j - 1] = u[j - 1] * value
                    ungated[j - 1] += value
                yield dict(x=x, r=r, c=c, s=s, a=a, f=f, out=out, u=u, grad=grad,
                           ungated=ungated, ungated_grad=[Q(0)] * n)


def costs():
    for t in (8, 32, 128, 1024):
        capacities = sorted({1, t // 8, t // 4, t // 2, t})
        grid = product(capacities, (16, 128), (2, 4), ((4, 4), (6, 2)), (1, 12, 48))
        for c, d, expansion, (alpha, beta), layers_in in grid:
            ff = expansion * d
            mod = alpha * c * d * ff + beta * c ** 2 * d
            dense = alpha * t * d * ff + beta * t ** 2 * d
            layers, slack = divmod(layers_in * dense, mod)
            rho = Q(c, t)
            shapes = [[c, d], [c, c], [c, ff], [c, d]]
            workspace_bytes = 4 * sum(rows * cols for rows, cols in shapes)
            yield dict(t=t, c=c, d=d, ff=ff, alpha=alpha, beta=beta, l=layers_in,
                       dense=dense, mod=mod, ratio=Q(mod, dense), rho=rho,
                       attention=rho ** 2, ffn=rho, layers=layers,
                       shapes=shapes, workspace_bytes=workspace_bytes,
                       extra=layers - layers_in, slack=slack)


def leakage():
    # Put the marginal selected score at t. Promote the unique last-place
    # score to first place while keeping the entire preceding sequence.
    for n in range(2, 10):
        for c, t in product(positions(n - 1), repeat=2):
            x = [Q(j, n + 1) for j in positions(n - 1)] + [Q(-1, n + 1)]
            x.insert(t - 1, x.pop(n - c - 1))
            future = Q(n, n + 1)
            changed = x[:-1] + [future]
            s = route(x, c)
            changed_s = route(changed, c)
            yield dict(x=x, r=x, c=c, t=t, future=future, s=s, changed_s=changed_s,
                       tau=min(x[i - 1] for i in s),
                       changed_tau=min(changed[i - 1] for i in changed_s),
                       out=apply_block(x, x, s)[2],
                       score_out=apply_block(x, changed, changed_s)[2],
                       changed_out=apply_block(changed, changed, changed_s)[2])


def threshold():
    def select(values, theta):
        return [i for i in positions(len(values)) if values[i - 1] > theta]

    for n in range(2, 8):
        for t in positions(n - 1):
            low = [Q(-i, 3) for i in positions(n)]
            high = [Q(i, 2) for i in positions(n)]
            mixed = [Q(1, 4) + (i % 3 - 1) for i in positions(n)]
            variants = [
                (low, Q(0), high[t:]),
                (high, Q(0), low[t:]),
                (mixed, Q(1, 4), [v * 64 for v in high[t:]]),
                (mixed, Q(1, 4), [v * 64 for v in low[t:]]),
            ]
            for x, theta, future in variants:
                changed = x[:t] + future
                s, changed_s = select(x, theta), select(changed, theta)
                out = apply_block(x, x, s)[2]
                changed_out = apply_block(changed, changed, changed_s)[2]
                for c in positions(n):
                    capped, changed_capped = s[:c], changed_s[:c]
                    yield dict(x=x, future=future, c=c, t=t, theta=theta, s=s,
                               changed_s=changed_s, out=out, changed_out=changed_out,
                               capped=capped, changed_capped=changed_capped,
                               capped_out=apply_block(x, x, capped)[2],
                               changed_capped_out=apply_block(changed, changed, changed_capped)[2])


def alternatives(x, r, c, other):
    """Hold gates fixed, changing only which positions participate."""
    s = route(r, c)
    a, _, out = apply_block(x, r, s)
    other_a, _, other_out = apply_block(x, r, other)
    return dict(x=x, r=r, c=c, s=s, other=other, a=a, other_a=other_a,
                out=out, other_out=other_out)


def ties():
    for m in range(2, 9):
        x = [Q(i, m + 2) for i in positions(m + 1)]
        r = [Q(2, 3)] * m + [Q(4, 3)]
        for k in positions(m - 1):
            other = list(range(m - k + 1, m + 2))
            yield dict(m=m, k=k, ways=comb(m, k), **alternatives(x, r, k + 1, other))


def depth():
    # Here f(z) = 1 + z. Dense layers update every position with gate 1.
    def stack(x, r, s, layers, interleave):
        y = x.copy()
        counts = [0] * len(y)
        for layer in positions(layers):
            dense = interleave and layer % 2 == 0
            for i in (positions(len(y)) if dense else s):
                gate = 1 if dense else r[i - 1]
                y[i - 1] += gate * (1 + y[i - 1])
                counts[i - 1] += 1
        return counts, y

    for n in range(2, 9):
        x = [Q(i, n) for i in positions(n)]
        r = [Q(n - i + 1, n + 1) for i in positions(n)]
        for c, layers in product(positions(n - 1), (1, 2, 3, 7, 12, 17)):
            s = route(r, c)
            counts, out = stack(x, r, s, layers, False)
            mixed_depth, mixed_out = stack(x, r, s, layers, True)
            yield dict(x=x, r=r, c=c, l=layers, s=s, depth=counts, mixed_depth=mixed_depth,
                       out=out, mixed_out=mixed_out)


def binary32(q):
    """Encode positive normal inputs by integer nearest-even division."""
    exponent = q.numerator.bit_length() - q.denominator.bit_length()
    if q < Q(2) ** exponent:
        exponent -= 1
    if not -126 <= exponent <= 127:
        raise ValueError("expected a positive normal input")
    scaled = q / Q(2) ** (exponent - 23)
    significand, rest = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rest
    if twice > scaled.denominator or (twice == scaled.denominator and significand % 2):
        significand += 1
    if significand == 1 << 24:
        significand >>= 1
        exponent += 1
    if exponent > 127:
        raise OverflowError("rounded value is infinite")
    bits = ((exponent + 127) << 23) | (significand - (1 << 23))
    return bits, significand * Q(2) ** (exponent - 23)


def rounding():
    offsets = [(Q(1, 8), Q(1, 4)), (Q(0), Q(1, 2)), (Q(3, 2), Q(9, 4)),
               (Q(7, 4), Q(5, 2)), (Q(13, 8), Q(19, 8)), (Q(1, 3), Q(5, 12))]
    for c, exponent, (lo, hi) in product((2, 3, 5), (-3, -1, 0, 1, 2, 5), offsets):
        base = Q(2) ** exponent
        ulp = base / (1 << 23)
        # Exactly one of positions 2 and 3 can join the higher-scoring anchors.
        r = [base / 2, base + lo * ulp, base + hi * ulp]
        r.extend(base * (8 + i) / 8 for i in positions(c - 1))
        x = [Q(i, 8) for i in positions(len(r))]
        bits, rounded = zip(*(binary32(q) for q in r))
        pair = alternatives(x, r, c, route(rounded, c))
        yield dict(bits=bits, rounded=rounded,
                   full_a=attention(x, pair["s"], causal=False),
                   other_full_a=attention(x, pair["other"], causal=False), **pair)


def encode(value):
    if isinstance(value, Q):
        return str(value)
    raise TypeError("unexpected non-JSON value")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare regenerated bytes in memory")
    check = parser.parse_args().check
    files = {}
    for generate in (blocks, costs, leakage, threshold, ties, depth, rounding):
        rows = (json.dumps(row, default=encode, sort_keys=True, separators=(",", ":"))
                for row in generate())
        files[generate.__name__ + ".jsonl"] = "".join(line + "\n" for line in rows).encode("ascii")
    files["SHA256SUMS"] = "".join(
        f"{sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    ).encode("ascii")
    if check:
        if {p.name for p in DATA.glob("*.jsonl")} != files.keys() - {"SHA256SUMS"}:
            raise SystemExit("unexpected dataset file list")
        for name, contents in files.items():
            if (DATA / name).read_bytes() != contents:
                raise SystemExit(f"regeneration mismatch for {name}")
    else:
        DATA.mkdir(exist_ok=True)
        for name, contents in files.items():
            (DATA / name).write_bytes(contents)
    print("regeneration OK" if check else "generated data and checksums")


if __name__ == "__main__":
    main()
