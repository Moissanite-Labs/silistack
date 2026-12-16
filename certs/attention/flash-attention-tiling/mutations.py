"""Test live algorithm mutations as well as malformed partition descriptors."""

from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import attention
import decode
import online


# Each edit changes one arithmetic or indexing decision. Require a differential
# mismatch on valid inputs. A syntax error or a crash is not a successful test.
EDITS = (
    ("dense", "base ** score", "base ** (-score)"),
    ("dense", "j > i", "j > i + 1"),
    ("dense", "w / z", "w / (z + 1)"),
    ("dense", "w * x for w, x in zip(row", "w + x for w, x in zip(row"),
    ("online", "old - new", "new - old"),
    ("online", "sums[i] *= scale", "sums[i] *= 1"),
    ("online", "a * scale", "a * 1"),
    ("online", "min(i + 1, right)", "min(i + 2, right)"),
    ("online", "weight * v[j][c]", "weight * v[j - 1][c]"),
    ("online", "score = offsets[i]", "score = 0"),
    ("online", "logit - new", "new - logit"),
    ("decode", "maximum - m", "m - maximum"),
    ("decode", "mass / denominator", "mass / 1"),
    ("decode", "x / denominator", "x / 1"),
    ("decode", "sum(factors)", "sum(factors) + 1"),
    ("decode", "Fraction(x) / ell", "Fraction(x) / (ell + 1)"),
    ("decode", "min(b, visible)", "b"),
)


def _algorithm_faults():
    case = next(r for r in attention.records() if len(r["q"]) == 9 and r["causal"])
    attention.verify([case])
    with TemporaryDirectory() as directory:
        for number, (name, old, new) in enumerate(EDITS):
            source = Path(getattr(attention, name).__file__).read_text(encoding="utf-8")
            if source.count(old) != 1:
                raise ValueError(f"ambiguous mutation in {name}: {old}")
            path = Path(directory) / f"mutant{number}.py"
            path.write_text(source.replace(old, new), encoding="utf-8")
            spec = spec_from_file_location(path.stem, path)
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            with patch.object(attention, name, module):
                try:
                    attention.verify([case])
                except ValueError as error:
                    if " mismatch:" in str(error):
                        continue
                    raise
                raise ValueError(f"mutation survived in {name}: {old} -> {new}")
    return len(EDITS)


def _must_fail(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError(f"accepted invalid arguments for {fn.__name__}")


def self_test():
    count = _algorithm_faults()
    base = Fraction(2)
    states = [(2, Fraction(1), (Fraction(3),)), None, (0, Fraction(1), (Fraction(-3),))]
    for bad in ((0, 2), (0, 1, 1, 2), (0, 1, 3), (0,), (), (False, 1, 2)):
        _must_fail(decode.evaluate, states, bad, base)
        count += 1
    _must_fail(decode.evaluate, [None, None], (0, 1), base)
    count += 1
    for bad in ((0, 4), (1, 1, 4), (3, 2, 4), (3,), (5,), (True, 4), ()):
        _must_fail(list, online._spans(bad, 4))
        count += 1
    for cuts in ((0,), (3, 2), (1, 1), (4,), (5,)):
        _must_fail(decode.partials, [1], [[1]] * 4, [[Fraction(1)]] * 4,
                   base, 0, 4, cuts)
        count += 1
    return count
