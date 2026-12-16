"""Independently check exact sampling claims and inject corruptions."""

import argparse
import json
import struct
from fractions import Fraction as Q
from itertools import product
from pathlib import Path


class Rejected(ValueError):
    """A row does not certify the requested result."""


def require(ok, reason):
    if not ok:
        raise Rejected(reason)


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def check_fields(row, **expected):
    for field, target in expected.items():
        require(field in row and encode(row.pop(field)) == encode(target), field)


def winners(w, rule, param, reverse=False, inclusive=False):
    """Count outrankers or their mass, with no sort or cumulative scan."""
    keep = []
    for j, x in enumerate(w):
        ahead = [y for i, y in enumerate(w)
                 if y > x or (y == x and not inclusive and (i > j if reverse else i < j))]
        if rule == "top_k":
            good = len(ahead) < param
        elif rule == "top_p":
            good = sum(ahead) * param.denominator < sum(w) * param.numerator
        else:
            good = x * param.denominator >= max(w) * param.numerator
        if good:
            keep.append(j)
    return keep


def conditional(w, keep):
    retained = sum(w[i] for i in keep)
    require(retained > 0, "empty conditional")
    return [Q(x, retained) if i in keep else Q(0) for i, x in enumerate(w)]


def tv(left, right):
    return sum(max(Q(0), x - y) for x, y in zip(left, right, strict=True))


def check_selection(row, w, indices):
    p = [Q(x, sum(w)) for x in w]
    q = conditional(w, indices)
    mass = sum(p[i] for i in indices)
    distance = sum(abs(x - y) for x, y in zip(p, q, strict=True)) / 2
    require(sum(q) == 1 and distance == 1 - mass, "conservation")
    check_fields(row, keep=indices, q=[str(x) for x in q], mass=str(mass),
                 tv=str(distance))
    require(not row, "unexpected selection fields")
    return q


def check_filter(row, kind, weights, param):
    check_fields(row, weights=weights, param=str(param))
    keep = winners(weights, kind, param)
    if kind == "min_p":
        for factor in (Q(1, 8), Q(29, 11)):
            scaled = [factor * x for x in weights]
            require(keep == [i for i, x in enumerate(scaled) if x >= param * max(scaled)],
                    "rescaling changed the relative cutoff")
    check_selection(row, weights, keep)


def check_ties(row, kind, param):
    w = [1, 2, 1]
    check_fields(row, weights=w, param=str(param))
    rule = kind.removeprefix("tie_")
    first = winners(w, rule, param)
    last = winners(w, rule, param, reverse=True)
    all_tied = winners(w, rule, param, inclusive=True)
    require(first != last and sum(w[i] for i in first) == sum(w[i] for i in last),
            "tie permutation")
    require(len(all_tied) > len(first), "whole tie block")
    a = check_selection(row.pop("canonical"), w, first)
    b = check_selection(row.pop("reversed"), w, last)
    check_selection(row.pop("inclusive"), w, all_tied)
    require(tv(a, b) == Q(1, 3), "tie distance")
    check_fields(row, between=str(tv(a, b)))


def check_composition(row, kind, param):
    # Work in unnormalised integer counts throughout each branch.
    w = [3, 2, 1]
    cutoff = Q(7, 12)
    check_fields(row, weights=w, param=str(param), p=str(cutoff))

    def filtered(x, rule, value):
        ids = winners(x, rule, value)
        return [v if i in ids else 0 for i, v in enumerate(x)]

    def other(x):
        if kind == "compose_temperature":
            return [v * v for v in x]
        return filtered(x, "top_k", param)

    def ratios(x):
        return conditional(x, range(len(x)))

    pre = filtered(w, "top_p", cutoff)
    post = other(w)
    a = ratios(filtered(post, "top_p", cutoff))
    b = ratios(other(pre))
    require(tv(a, b) > 0, "operators commuted")
    check_fields(row, after_p=[str(v) for v in ratios(pre)],
                 after_op=[str(v) for v in ratios(post)],
                 op_then_p=[str(v) for v in a], p_then_op=[str(v) for v in b],
                 between=str(tv(a, b)))


def check_repetition(row, z):
    # With the competing logit zero, the repeated token has odds 2^z.
    def from_odds(t):
        return 1 / (1 + Q(2)**(-t))

    bad = z // 2
    good = min(bad, z * 2)
    a, b, c = (from_odds(t) for t in (z, bad, good))
    if z < 0:
        require(c < a < b, "negative penalty")
    elif z > 0:
        require(c == b < a, "positive penalty")
    else:
        require(a == b == c, "zero penalty")
    check_fields(row, logits=[z, 0], theta=2, divided=str(bad), corrected=str(good),
                 original_p=str(a), divided_p=str(b), corrected_p=str(c))


def quantise(x, precision):
    """Check exact staging before rounding via the binary interchange format."""
    require(Q(float(x)) == x, "inexact staging")
    packed = struct.pack(">f", float(x))
    if precision == 8:
        require(Q(struct.unpack(">f", packed)[0]) == x, "double rounding risk")
        hi, lo = struct.unpack(">HH", packed)
        if lo > 0x8000 or (lo == 0x8000 and hi % 2):
            hi += 1
        packed = struct.pack(">HH", hi, 0)
    return Q(struct.unpack(">f", packed)[0])


def check_scan(row, precision, weights, threshold, counts):
    cutoff = Q(threshold)
    check_fields(row, precision=precision, weights=weights, p=threshold)
    p = [Q(x, sum(weights)) for x in weights]
    require(p == sorted(p, reverse=True) and sum(p) == 1, "unordered input")
    require(all(quantise(x, precision) == x for x in [*p, cutoff]), "rounded input")
    exact = [sum(p[:i]) for i in range(1, len(p) + 1)]
    rounded = []
    state = Q(0)
    for x in p:
        state = quantise(state + x, precision)
        rounded.append(state)
    for prefix, n in zip((exact, rounded), counts, strict=True):
        require(all(x < cutoff for x in prefix[:n-1]) and prefix[n-1] > cutoff,
                "first crossing")
    require((exact[3] - cutoff) * (rounded[3] - cutoff) < 0, "strict flip")
    check_fields(row, exact=[str(x) for x in exact], rounded=[str(x) for x in rounded],
                 exact_count=counts[0], rounded_count=counts[1])


def plan():
    for w in product(range(9), repeat=3):
        if sum(w) == 8:
            for rule, values in (("top_k", ("1", "2", "3")),
                                 ("top_p", ("1/4", "1/2", "3/4", "1")),
                                 ("min_p", ("0", "1/2", "1"))):
                for value in values:
                    yield rule, check_filter, (rule, list(w), Q(value))
    yield "tie_top_k", check_ties, ("tie_top_k", Q(2))
    yield "tie_top_p", check_ties, ("tie_top_p", Q(3, 4))
    yield "compose_top_two", check_composition, ("compose_top_two", Q(2))
    yield "compose_temperature", check_composition, ("compose_temperature", Q(1, 2))
    for z in (-2, 0, 2):
        yield "repetition", check_repetition, (z,)
    yield "cumsum", check_scan, (24, [33554432, 8388610, 8388610, 8388610, 8388602],
                                  "14680065/16777216", (4, 5))
    yield "cumsum", check_scan, (24, [33554432, 8388606, 8388606, 8388606, 4194307, 4194307],
                                  "14680063/16777216", (5, 4))
    yield "cumsum", check_scan, (8, [512, 130, 130, 130, 122], "225/256", (4, 5))
    yield "cumsum", check_scan, (8, [512, 126, 126, 126, 67, 67], "223/256", (5, 4))


def check_line(line, spec):
    kind, test, args = spec
    row = json.loads(line)
    require(type(row) is dict and encode(row) + "\n" == line, "canonical JSON")
    check_fields(row, kind=kind)
    test(row, *args)
    require(not row, "unexpected fields")


def mutations(value):
    """Perturb each scalar leaf independently, including nested distributions."""
    if isinstance(value, dict):
        for key, item in value.items():
            for changed in mutations(item):
                yield {**value, key: changed}
    elif isinstance(value, list):
        for j, item in enumerate(value):
            for changed in mutations(item):
                yield [*value[:j], changed, *value[j+1:]]
    elif isinstance(value, int):
        yield value + 1
    elif value[0].isalpha():
        yield value + "_changed"
    else:
        yield str(Q(value) + Q(1, 16))


def policy_faults(row):
    """Change the decision rule while keeping the dependent fields consistent."""
    kind = row["kind"]
    if kind in ("top_k", "top_p", "min_p"):
        w, value = row["weights"], Q(row["param"])
        if kind == "top_k":
            keep = winners(w, kind, value, reverse=True)
        elif kind == "top_p":
            # Strict crossing would add one more item on equality.
            if row["mass"] != row["param"] or value == 1:
                return
            keep = winners(w, kind, value + Q(1, 16))
        else:
            keep = [i for i, x in enumerate(w) if x > value * max(w)]
        if keep and keep != row["keep"]:
            mass = Q(sum(w[i] for i in keep), sum(w))
            yield dict(row, keep=keep, mass=str(mass), tv=str(1 - mass),
                       q=[str(x) for x in conditional(w, keep)])
    elif kind.startswith("tie_"):
        yield dict(row, canonical=row["reversed"], reversed=row["canonical"])
        yield dict(row, canonical=row["inclusive"])
    elif kind.startswith("compose_"):
        yield dict(row, op_then_p=row["p_then_op"], p_then_op=row["op_then_p"])
    elif kind == "repetition" and row["logits"][0] < 0:
        yield dict(row, corrected=row["divided"], corrected_p=row["divided_p"])
    elif kind == "cumsum":
        yield dict(row, rounded=row["exact"], rounded_count=row["exact_count"])


def reject_corruption(line, spec):
    try:
        check_line(line, spec)
    except Rejected:
        return
    raise RuntimeError("accepted corrupted sampling record")


def verify(path):
    specs = list(plan())
    lines = path.read_bytes().decode("ascii").splitlines(keepends=True)
    require(len(lines) == len(specs), "wrong number of sampling records")
    faults = 0
    for number, (line, spec) in enumerate(zip(lines, specs, strict=True), 1):
        try:
            check_line(line, spec)
        except (KeyError, TypeError, ValueError) as error:
            raise Rejected(f"sampling row {number} rejected ({error})") from error
        row = json.loads(line)
        for inject in (mutations, policy_faults):
            for mutant in inject(row):
                reject_corruption(encode(mutant) + "\n", spec)
                faults += 1
    for mutant in (lines[0].replace('"mass":"1"', '"mass":"1","mass":"1"'),
                   lines[0].replace('[0,0,8]', '[false,0,8]'),
                   lines[0].rstrip(), lines[1]):
        reject_corruption(mutant, specs[0])
        faults += 1
    print(f"sampling rows={len(specs)} mutations_rejected={faults}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?",
                        default=Path(__file__).with_name("data") / "sampling.jsonl")
    try:
        verify(parser.parse_args().input)
    except (Rejected, OSError, UnicodeError) as exc:
        raise SystemExit(str(exc)) from exc
