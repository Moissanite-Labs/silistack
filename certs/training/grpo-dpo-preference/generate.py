"""Write deterministic exact post-training certificates and their SHA-256 manifest."""

import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


def dpo_rows():
    # The first two score pairs differ by a common offset, giving a
    # zero margin even when the two policies disagree on both scores.
    pairs = (
        (Q(-1), Q(-2)),
        (Q(-4, 3), Q(-7, 3)),
        (Q(-5, 2), Q(-9, 8)),
        (Q(-11, 10), Q(-10)),
    )
    huge = Q(2**130 + 1, 11)
    for p, q, step in product(pairs, pairs, (1, -1)):
        policy, reference = p[::step], q[::step]
        for beta, shift in product((Q(1, 10), Q(1), Q(7, 3)), (Q(0), Q(7, 13), huge, -huge)):
            win, lose = (beta * (a - b) + shift for a, b in zip(policy, reference))
            yield {
                "policy": policy,
                "reference": reference,
                "beta": beta,
                "shift": shift,
                "rewards": (win, lose),
                "margin": win - lose,
                "swapped": lose - win,
                "gradient": (beta, -beta),
                "weight": Q(1, 2) if win == lose else None,
            }


def group_inputs():
    for reward, g in product((Q(0), Q(1), Q(-2, 3)), (2, 9)):
        yield [reward] * g, list(range(1, g + 1)), g
    for base, k in product((Q(0), Q(1)), (1, 8, 24, 30, 53, 100)):
        yield [base, base + Q(1, 2**k)], [1, 1], 1
    for sign, lengths in product((Q(1), Q(-1)), ([2, 8], [8, 2], [8, 8])):
        yield [sign, -sign], lengths, 8
    for g in (3, 4):
        for rewards in product((Q(-1), Q(0), Q(1)), repeat=g):
            yield rewards, [2**i for i in range(g)], 16
    for g in (*range(2, 36), 63, 64, 65, 257):
        rewards = [Q((17 * i + g) % 31 - 15, g % 7 + 1) for i in range(g)]
        yield rewards, [1 + (i * 13) % 29 for i in range(g)], 32
    yield [Q(-(2**31)), Q(2**31 - 1)] * 8, [1] * 16, 1


def group_rows():
    for rewards, lengths, cap in group_inputs():
        g = len(rewards)
        mean = sum(rewards) / g
        centered = [r - mean for r in rewards]
        energy = sum(a * a for a in centered)
        variance = energy / g
        # Squaring avoids an irrational square root without rounding.
        grpo_sq = None
        if variance:
            grpo_sq = [(a / n) ** 2 / variance for a, n in zip(centered, lengths)]
        yield {
            "rewards": rewards,
            "lengths": lengths,
            "cap": cap,
            "mean": mean,
            "energy": energy,
            "variance": variance,
            "centered": centered,
            "grpo_sq": grpo_sq,
            "dr": [a / cap for a in centered],
        }


def ratio_inputs():
    for e, i in product((1, 2, 5, 9), range(1, 21)):
        yield Q(e, 10), Q(i, 10)
    for eps, side, offset in product((Q(1, 3), Q(1, 2**80)), (-1, 1), (-1, 0, 1)):
        yield eps, 1 + side * eps + Q(offset, 2**100)
    yield Q(1, 5), Q(1, 2**100)
    yield Q(1, 5), Q(2**100, 3)


def ppo_rows():
    for eps, ratio in ratio_inputs():
        lo, hi = 1 - eps, 1 + eps

        def clip(r):
            return min(hi, max(lo, r))

        # Exact secants in the adjacent affine pieces, including at kinks.
        h = min(d for d in (ratio, abs(ratio - lo), abs(ratio - hi)) if d) / 2
        for advantage in (Q(-2), Q(-1, 3), Q(0), Q(1, 3), Q(2)):
            raw = ratio * advantage
            before, objective, after = (
                min(r * advantage, clip(r) * advantage)
                for r in (ratio - h, ratio, ratio + h)
            )
            yield {
                "ratio": ratio,
                "eps": eps,
                "advantage": advantage,
                "clipped": clip(ratio),
                "raw": raw,
                "objective": objective,
                "left": (objective - before) / h,
                "right": (after - objective) / h,
                "active": objective < raw,
            }


def kl_rows():
    ratios = {Q(a, b) for a, b in product(range(1, 13), repeat=2)}
    for k in (16, 64, 128):
        ratios.update((1 - Q(1, 2**k), 1 + Q(1, 2**k), Q(2**k), Q(1, 2**k)))
    for ratio in sorted(ratios):
        # Midpoint and trapezoid quadrature enclose the integral of 1/x.
        left, right = sorted((Q(1), ratio))
        step = (right - left) / 16
        nodes = [left + i * step for i in range(17)]
        lower = step * sum(1 / (x + step / 2) for x in nodes[:-1])
        upper = step * (sum(1 / x for x in nodes) - (1 / left + 1 / right) / 2)
        lo, hi = (lower, upper) if ratio >= 1 else (-upper, -lower)
        yield {
            "ratio": ratio,
            "log": (lo, hi),
            "k1": (-hi, -lo),
            "k3": (ratio - 1 - hi, ratio - 1 - lo),
        }


def encode(x, p):
    """Round a nonnegative rational with eight exponent bits and precision p."""
    hidden = 1 << (p - 1)
    if not x:
        return 0, Q(0)
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if Q(2)**exponent > x:
        exponent -= 1
    exponent = max(-126, exponent)
    unit = Q(2)**exponent / hidden
    significand = round(x / unit)  # Fraction implements nearest, ties to even.
    bits = (exponent + 126) * hidden + significand
    if bits >= 255 * hidden:
        return 255 * hidden, None
    return bits, significand * unit


def precision_rows():
    for p in (8, 24):
        # A positive partial sum suffices to prove overflow of exp(89).
        term = total = Q(1)
        for i in range(1, 101):
            term *= Q(89, i)
            total += term
        yield {
            "kind": "overflow",
            "p": p,
            "logs": (Q(-1), Q(-90)),
            "exp_bits": encode(total, p)[0],
            "extreme_log": Q(-2**128),
            "magnitude_bits": encode(Q(2**128), p)[0],
        }
        tiny = Q(2)**(-126 - p)
        yield {
            "kind": "collapse",
            "p": p,
            "rewards": (Q(1), 1 + Q(2)**(-p)),
            "reward_bits": (encode(Q(1), p)[0], encode(1 + Q(2)**(-p), p)[0]),
            "eps": tiny,
            "eps_bits": encode(tiny, p)[0],
        }
        # Rewards (-s, s) have population standard deviation s.
        for s in (Q(1), Q(1, 2**16)):
            half = s / 2**p
            for eps in (half / 2, half, 2 * half, 3 * half, Q(1, 10**8)):
                eps_bits, e = encode(eps, p)
                sum_bits, d = encode(s + e, p)
                yield {
                    "kind": "drift",
                    "p": p,
                    "std": s,
                    "eps": eps,
                    "exact": s / (s + eps),
                    "eps_bits": eps_bits,
                    "sum_bits": sum_bits,
                    "coefficient_bits": encode(s / d, p)[0],
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination data directory")
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, rows in (("dpo", dpo_rows), ("groups", group_rows), ("kl", kl_rows),
                       ("ppo", ppo_rows), ("precision", precision_rows)):
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="ascii", newline="\n") as stream:
            for row in rows():
                stream.write(json.dumps(row, default=str, sort_keys=True, separators=(",", ":")) + "\n")
        manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  data/{path.name}\n")
    (output / "SHA256SUMS").write_bytes("".join(manifest).encode("ascii"))


if __name__ == "__main__":
    main()
