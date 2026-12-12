"""Canonical JSON Lines records. Replay all mathematical claims on input."""

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

if __package__:
    from . import attention, probability, rounding, yield_dp
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import attention
    import probability
    import rounding
    import yield_dp


MAX_LINE = 262144
CORPUS = Path(__file__).resolve().parents[1] / "data" / "certificates.jsonl"


def _fields(obj, *names):
    if type(obj) is not dict or obj.keys() != set(names):
        raise ValueError("unexpected fields")


def _rational(s):
    if type(s) is not str or not re.fullmatch(r"[0-9]{1,30}(/[0-9]{1,30})?", s):
        raise ValueError("expected a bounded rational string")
    try:
        x = Fraction(s)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc
    if str(x) != s:
        raise ValueError("noncanonical fraction")
    return x


def _array(xs):
    if type(xs) is not list or not 1 <= len(xs) <= 64:
        raise ValueError("expected 1 to 64 entries")
    return xs


def _ints(xs):
    if any(type(x) is not int or x.bit_length() > 64 for x in _array(xs)):
        raise ValueError("expected small integers")
    return xs


def _vector(xs):
    return tuple(_rational(x) for x in _array(xs))


def _strings(xs):
    return list(map(str, xs))


def _obstruction(name):
    if name == "stale":
        return attention.stale_witness()
    if name in ("binary32", "bf16"):
        return rounding.drift(24 if name == "binary32" else 8)
    if name == "unnormalized":
        p, q = (Fraction(3, 4), Fraction(1, 4)), (Fraction(1, 4), Fraction(3, 4))
        c = probability.couple(p, q)
        wrong = tuple(m + (1 - c.beta) * max(a - b, 0) for m, a, b in zip(c.joint, p, q))
        if wrong == p or sum(wrong) == 1:
            raise ArithmeticError("missing normalization had no effect")
        return {"p": _strings(p), "q": _strings(q), "wrong": _strings(wrong),
                "total": str(sum(wrong))}
    if name == "greedy":
        p = (Fraction(3, 5), Fraction(2, 5))
        soft, greedy, emitted = [], [], []
        for a, k in ((Fraction(9, 10), 2), (Fraction(49, 100), 3)):
            q = (a, 1 - a)
            peak = tuple(int(x == max(q)) for x in q)
            soft.append(probability.couple(p, q).beta)
            greedy.append(probability.couple(p, peak).beta)
            emitted.append(probability.chain(greedy[-1], k))
        if not (soft[0] < soft[1] and greedy[0] > greedy[1] and emitted[0] > emitted[1]):
            raise ArithmeticError("missing greedy reversal")
        # Hold the second draft's scores fixed. Changing its temperature
        # between runs can outweigh the gain from one more proposal.
        switched = (probability.chain(soft[1], 2), emitted[1])
        if switched[0] <= switched[1]:
            raise ArithmeticError("missing temperature reversal")
        return {"soft": _strings(soft), "greedy": _strings(greedy),
                "yield": _strings(emitted), "switched": _strings(switched)}
    raise ValueError("unknown witness")


def _claims(kind, case):
    if kind == "coupling":
        _fields(case, "p", "q")
        c = probability.couple(_vector(case["p"]), _vector(case["q"]))
        return {"accept": _strings(c.accept), "joint": _strings(c.joint),
                "beta": str(c.beta), "tv": str(c.tv), "residual": _strings(c.residual),
                "marginal": _strings(c.marginal)}
    if kind == "chain":
        _fields(case, "alpha", "k")
        a, k = _rational(case["alpha"]), case["k"]
        if type(k) is not int or not 0 <= k <= 128:
            raise ValueError("invalid depth")
        result = probability.chain(a, k)
        expected = Fraction(1)
        for _ in range(k):
            expected = 1 + a * expected
        if result != expected:
            raise ArithmeticError("chain recurrence disagrees")
        return {"expected": str(result)}
    if kind == "allocation":
        _fields(case, "parents", "tokens", "laws", "costs", "budget")
        parents, tokens = _ints(case["parents"]), _ints(case["tokens"])
        laws = []
        for pair in _array(case["laws"]):
            if pair is None:
                laws.append(None)
            elif type(pair) is list and len(pair) == 2:
                laws.append((_vector(pair[0]), _vector(pair[1])))
            else:
                raise ValueError("invalid law")
        if type(case["budget"]) is not int or not 0 <= case["budget"] <= 256:
            raise ValueError("invalid budget")
        masses = probability.branch_masses(parents, tokens, laws)
        a = yield_dp.allocate(parents, masses, case["budget"], _ints(case["costs"]))
        return {"masses": _strings(masses), "reach": _strings(a.reach),
                "expected": str(a.expected), "optimum": str(a.optimum),
                "selected": list(a.selected), "spent": a.spent, "upper": str(a.upper)}
    if kind == "attention":
        _fields(case, "parents", "tokens", "masks")
        return attention.certify(_ints(case["parents"]), _ints(case["tokens"]),
                                 _ints(case["masks"]))
    if kind == "obstruction":
        _fields(case, "name")
        return _obstruction(case["name"])
    raise ValueError("unknown certificate kind")


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def issue(kind, case):
    line = encode({"kind": kind, "input": case, "proof": _claims(kind, case)})
    if len(line) > MAX_LINE:
        raise ValueError("record exceeds the serialized size limit")
    return line


def _reject_number(_):
    raise ValueError("noninteger JSON number")


def verify(line):
    """Reject noncanonical encodings, including duplicate keys and type swaps."""
    if type(line) is not bytes or len(line) > MAX_LINE:
        raise ValueError("invalid record size or type")
    try:
        obj = json.loads(line.decode("ascii"), parse_float=_reject_number,
                         parse_constant=_reject_number)
        _fields(obj, "kind", "input", "proof")
        if line != issue(obj["kind"], obj["input"]):
            raise ValueError("record failed replay")
        return obj["kind"]
    except (ArithmeticError, RecursionError) as exc:
        raise ValueError("invalid record") from exc


def verify_file(path):
    counts = {}
    with open(path, "rb") as stream:
        while line := stream.readline(MAX_LINE + 1):
            try:
                kind = verify(line)
            except ValueError as exc:
                raise ValueError(f"invalid record at line {sum(counts.values()) + 1}") from exc
            counts[kind] = counts.get(kind, 0) + 1
    if not counts:
        raise ValueError("empty corpus")
    return counts


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("usage: records.py [certificates.jsonl]")
    report = verify_file(sys.argv[1] if len(sys.argv) == 2 else CORPUS)
    print(f"records={sum(report.values())}", *(f"{k}={v}" for k, v in sorted(report.items())))
