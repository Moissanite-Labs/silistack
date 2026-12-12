"""Public commands for the demonstration and small user-supplied problems."""

from dataclasses import asdict
from fractions import Fraction
import json
from math import lcm
import sys

from .binary32 import stability
from .routing import (auxiliary, capacity, entropy, expert_choice, frequencies,
                      greedy, hall, solve, top_k)
from .witness import accepts, dimension_grid, findings, generate

LIMIT = 1024 * 1024


def emit(fields):
    return (" ".join(map(str, fields)) + "\n").encode("ascii")


def canonical(raw):
    if len(raw) > 2048:
        return False
    try:
        fields = tuple(map(int, raw.split()))
    except ValueError:
        return False
    return emit(fields) == raw and accepts(fields)


def _rational(x):
    if type(x) is int:
        return Fraction(x)
    if type(x) is str and "/" in x:
        value = Fraction(x)
        if str(value) == x:
            return value
    raise ValueError("use integers or reduced fractions")


def _integer(text):
    if text == "-0":
        raise ValueError("noncanonical integer")
    return int(text)


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def _reject(_):
    raise ValueError("use rational values")


def _matrix(data):
    if (type(data) is not list or not data or
            any(type(row) is not list or not row for row in data)):
        raise ValueError("missing matrix")
    if len(data) > 128 or any(len(row) > 128 for row in data):
        raise ValueError("matrix exceeds CLI limits")
    result = tuple(tuple(map(_rational, row)) for row in data)
    scale = 1
    for row in result:
        for x in row:
            scale = lcm(scale, x.denominator)
            if scale.bit_length() > 2048 or x.numerator.bit_length() > 2048:
                raise ValueError("matrix exceeds CLI bit limits")
    return result


def analyze(raw):
    """Report both the fixed graph and all-expert alternative."""
    obj = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                     parse_int=_integer, parse_float=_reject, parse_constant=_reject)
    keys = {"scores", "k", "gamma"}
    if type(obj) is not dict or set(obj) not in (keys, keys | {"probabilities"}):
        raise ValueError("unexpected keys")
    scores = _matrix(obj["scores"])
    T, E, k = len(scores), len(scores[0]), obj["k"]
    gamma = _rational(obj["gamma"])
    if (type(k) is not int or k > 8 or gamma.numerator.bit_length() > 2048
            or gamma.denominator.bit_length() > 2048):
        raise ValueError("k or capacity factor exceeds CLI limits")
    C = capacity(T, E, k, gamma)
    requests = top_k(scores, k)
    dispatch = greedy(requests, E, C)
    cut = hall(requests, E, k, C)
    choices = expert_choice(scores, C)
    degrees = [0]*T
    for column in choices:
        for t in column:
            degrees[t] += 1
    m, r = entropy(dispatch.loads)
    result = {
        "capacity": C, "requests": requests, "greedy": asdict(dispatch),
        "hall": asdict(cut), "entropy": {"M": m, "R": r},
        "expert_choice": choices, "coverage": degrees,
        "complete_deficit": max(0, T*k - E*C), "equilibrium": None,
    }
    if E*C >= T*k:
        best = solve(scores, k, C)
        result["equilibrium"] = asdict(best)
        result["independent_top_k"] = top_k(scores, k, best.bias)
    if "probabilities" in obj:
        probs = _matrix(obj["probabilities"])
        if (len(probs) != T or any(len(row) != E or min(row) < 0 or sum(row) != 1
                                   for row in probs)):
            raise ValueError("invalid probability matrix")
        masses = tuple(sum(col) / T for col in zip(*probs))
        result["auxiliary"] = auxiliary(frequencies(dispatch.loads), masses)
    return result


def report():
    data = findings()
    data["grid"] = dimension_grid()
    data["rounding"] = {
        "tie": asdict(stability([1, 1], [0, Fraction(1, 2**24)], 1)),
        "protected": asdict(stability([1, 1], [0, Fraction(1, 2**22)], 1)),
    }
    return data


def main(argv):
    if argv == ["emit"]:
        sys.stdout.buffer.write(emit(generate()))
        return 0
    if argv == ["verify"]:
        ok = canonical(sys.stdin.buffer.read(2049))
        print("ACCEPT" if ok else "REJECT")
        return 0 if ok else 1
    if argv == ["solve"]:
        try:
            raw = sys.stdin.buffer.read(LIMIT + 1)
            if len(raw) > LIMIT:
                raise ValueError("input too long")
            obj = analyze(raw)
        except (ValueError, ZeroDivisionError, RecursionError, OverflowError):
            print("REJECT")
            return 1
    elif argv in ([], ["report"]):
        obj = report()
    else:
        print("usage: run.py [report|emit|verify|solve]", file=sys.stderr)
        return 2
    print(json.dumps(obj, default=str, sort_keys=True, indent=2))
    return 0
