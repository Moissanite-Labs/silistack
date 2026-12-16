"""Generate exact truncation, repetition and cumulative rounding certificates."""

import argparse
import json
from fractions import Fraction as F
from itertools import accumulate
from pathlib import Path


def normalise(weights):
    mass = sum(weights)
    return [F(x, mass) for x in weights]


def variation(a, b):
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


def select(p, rule, param, *, reversed_input=False, include_ties=False):
    order = list(range(len(p)))
    if reversed_input:
        order.reverse()
    order.sort(key=p.__getitem__, reverse=True)
    if rule == "min_p":
        return [i for i in order if p[i] >= param * p[order[0]]]
    if rule == "top_k":
        count = int(param)
    else:
        totals = accumulate(p[i] for i in order)
        count = next(j for j, mass in enumerate(totals, 1) if mass >= param)
    if include_ties:
        return [i for i in order if p[i] >= p[order[count - 1]]]
    return order[:count]


def truncate(p, keep):
    return normalise([x if i in keep else 0 for i, x in enumerate(p)])


def describe(p, keep):
    q = truncate(p, keep)
    return dict(keep=sorted(keep), mass=str(sum(p[i] for i in keep)),
                q=list(map(str, q)), tv=str(variation(p, q)))


def grid():
    for a in range(9):
        for b in range(9 - a):
            weights = [a, b, 8 - a - b]
            p = normalise(weights)
            for rule, params in (("top_k", (1, 2, 3)),
                                 ("top_p", (F(1, 4), F(1, 2), F(3, 4), 1)),
                                 ("min_p", (0, F(1, 2), 1))):
                for param in params:
                    keep = select(p, rule, param)
                    yield dict(kind=rule, weights=weights, param=str(param),
                               **describe(p, keep))


def ties():
    p = normalise([1, 2, 1])
    for rule, param in (("top_k", 2), ("top_p", F(3, 4))):
        a = select(p, rule, param)
        b = select(p, rule, param, reversed_input=True)
        c = select(p, rule, param, include_ties=True)
        yield dict(kind="tie_" + rule, weights=[1, 2, 1], param=str(param),
                   canonical=describe(p, a), reversed=describe(p, b),
                   inclusive=describe(p, c),
                   between=str(variation(truncate(p, a), truncate(p, b))))


def compose():
    p = normalise([3, 2, 1])
    threshold = F(7, 12)

    def nucleus(q):
        return truncate(q, select(q, "top_p", threshold))

    def top_two(q):
        return truncate(q, select(q, "top_k", 2))

    def temperature(q):
        return normalise([x**2 for x in q])

    for op, param in ((top_two, 2), (temperature, F(1, 2))):
        a, b = nucleus(op(p)), op(nucleus(p))
        yield dict(kind="compose_" + op.__name__, weights=[3, 2, 1],
                   param=str(param), p=str(threshold),
                   after_op=list(map(str, op(p))), after_p=list(map(str, nucleus(p))),
                   op_then_p=list(map(str, a)), p_then_op=list(map(str, b)),
                   between=str(variation(a, b)))


def repetition():
    def probability(z):
        return normalise([F(2)**z, 1])[0]

    for z in (-2, 0, 2):
        divided = F(z, 2)
        corrected = z * 2 if z < 0 else divided
        yield dict(kind="repetition", logits=[z, 0], theta=2,
                   divided=str(divided), corrected=str(corrected),
                   original_p=str(probability(z)), divided_p=str(probability(divided)),
                   corrected_p=str(probability(corrected)))


def rounded_positive(x, bits):
    """Normal positive rationals, round to nearest with ties to even."""
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if F(2)**exponent > x:
        exponent -= 1
    step = F(2)**(exponent + 1 - bits)
    return round(x / step) * step


def cumsums():
    for bits in (24, 8):
        unit = 1 << (bits + 2)
        for sign in (1, -1):
            weights = [unit // 2] + [unit // 8 + 2 * sign] * 3
            tail = unit - sum(weights)
            weights.extend([tail] if sign > 0 else [tail // 2] * 2)
            p = normalise(weights)
            cut = F(7, 8) + F(4 * sign, unit)
            exact = list(accumulate(p))
            rounded = list(accumulate(p, lambda a, b: rounded_positive(a + b, bits)))
            yield dict(kind="cumsum", precision=bits, weights=weights, p=str(cut),
                       exact=list(map(str, exact)), rounded=list(map(str, rounded)),
                       exact_count=next(i for i, v in enumerate(exact, 1) if v >= cut),
                       rounded_count=next(i for i, v in enumerate(rounded, 1) if v >= cut))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path,
                        default=Path(__file__).with_name("data") / "sampling.jsonl")
    path = parser.parse_args().output
    with path.open("w", encoding="ascii", newline="\n") as stream:
        for rows in (grid(), ties(), compose(), repetition(), cumsums()):
            for row in rows:
                print(json.dumps(row, sort_keys=True, separators=(",", ":")), file=stream)


if __name__ == "__main__":
    main()
