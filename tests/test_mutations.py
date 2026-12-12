"""Inject one arithmetic or scheduling fault into a live implementation per run."""

import inspect
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import collectives as c
import projection as tp
import rounding as fp


# Each row names one expression followed by distinct faulty replacements.
PROJECTION = [
    (tp.multiply, "x * y", "x + y", "x - y", "x * abs(y)", "abs(x) * y", "x * y + 1"),
    (tp.multiply, "zip(row, col)", "zip(row[::-1], col)", "zip(row[1:], col)",
     "zip(row[:-1], col)", "zip(row, col[1:])"),
    (tp.partials, "row[j]", "row[-j - 1]", "row[0]", "row[j - 1]", "-row[j]"),
    (tp.partials, "w2[j]", "w2[-j - 1]", "w2[0]", "w2[j - 1]", "w2[j][::-1]"),
    (tp.partials, "in groups:", "in groups[:-1]:", "in groups[1:]:", "in groups[::-1]:"),
    (tp.sum_partials, "sum(column)", "sum(column[:-1])", "sum(column[1:])",
     "sum(map(abs, column))", "sum(column) + column[0]"),
    (tp.add_bias, "v + b", "v", "v - b", "v + 2*b", "v + bias[0]"),
    (tp.partition, "offset += width", "offset += 1", "offset += width - 1"),
]

COLLECTIVE = [
    (c._exchange, "x + y", "x - y", "x", "y", "x + 2*y", "abs(x) + y"),
    (c._exchange, "sent[src] += len(payload)", "sent[dst] += len(payload)",
     "sent[src] += 1", "sent[src] += hi", "sent[src] += len(payload) * 2"),
    (c._ring, "range(p - 1)", "range(p - 2)", "range(p)", "range(1, p - 1)"),
    (c._ring, "0 if reduce else 1", "0", "1", "1 if reduce else 0", "0 if reduce else -1"),
    (c._ring, "- step) % p", "+ step) % p", ") % p", "- 2*step) % p"),
    (c._ring, "(r + 1) % p", "(r - 1) % p", "r", "(r + 2) % p"),
    (c._ring, "transfers, reduce)", "transfers, True)", "transfers, False)",
     "transfers[:-1], reduce)"),
    (c._rabenseifner, "i ^ mask", "i", "(i + mask) % q", "i ^ 1"),
    (c._rabenseifner, "peer if reduce else i", "peer", "i", "i if reduce else peer"),
    (c._rabenseifner, "mask = q // 2 if reduce else 1", "mask = 1",
     "mask = q // 4 if reduce else 1", "mask = q // 2 if reduce else 2"),
    (c._rabenseifner, "mask // 2 if reduce else mask * 2",
     "mask // 4 if reduce else mask * 2", "mask // 2 if reduce else mask * 4"),
    (c._rabenseifner, "for r in inactive], True", "for r in inactive], False",
     "for r in inactive[1:]], True"),
    (c._rabenseifner, "for r in inactive], False", "for r in inactive], True",
     "for r in inactive[1:]], False"),
    (c.check_bandwidth, "claimed <", "claimed <=", "claimed >", "claimed =="),
    (c.check_bandwidth, "2 * (p - 1)", "p - 1", "2 * p", "2 * (p - 2)"),
]

ATTENTION = [
    (c._block, "x * y", "x + y", "x - y", "x * abs(y)", "-x * y"),
    (c._block, "max(scores)", "max(map(abs, scores))", "max(scores) + 1"),
    (c._block, "1 << (m - s)", "1", "3 ** (m - s)", "1 << (m - s + 1)"),
    (c._block, "w * v", "v", "w + v", "w * abs(v)", "-w * v"),
    (c._block, "sum(weights)", "len(weights)", "sum(weights) + 1", "max(weights)"),
    (c.merge, "m - a.maximum", "0", "m - b.maximum", "m - a.maximum + 1"),
    (c.merge, "m - b.maximum", "0", "m - a.maximum", "m - b.maximum + 1"),
    (c.merge, "x * u + y * v", "x * u", "y * v", "x * u - y * v", "u + v"),
    (c.merge, "x * a.denominator + y * b.denominator", "x * a.denominator",
     "y * b.denominator", "a.denominator + b.denominator", "x * b.denominator + y * a.denominator"),
    (c.attention, "blocks[-1:] + blocks[:-1]", "blocks", "blocks[-2:] + blocks[:-2]"),
    (c.attention, "range(p):", "range(p - 1):", "range(p + 1):"),
]

ROUNDING = [
    (fp.round_finite, "bits = PRECISION[fmt]", "bits = PRECISION[fmt] - 1",
     "bits = PRECISION[fmt] + 1"),
    (fp.round_finite, "exponent -= 1", "exponent += 1", "exponent -= 0"),
    (fp.round_finite, "max(exponent, -126)", "max(exponent, -125)", "max(exponent, -127)"),
    (fp.round_finite, "2 * r >", "2 * r >=", "r >", "2 * r <"),
    (fp.round_finite, "q % 2", "q % 2 == 0", "False", "True"),
    (fp.round_finite, "q += 1", "q += 2", "q -= 1"),
    (fp.round_finite, "-q if value < 0 else q", "q", "-q", "q if value < 0 else -q"),
    (fp._blocks, "terms[i:j]", "terms[i:j][::-1]", "terms[:j]", "terms[i:]"),
    (fp._combine, "partials[1:] + partials[:1]", "partials", "partials[::-1]",
     "partials[-1:] + partials[:-1]"),
    (fp._combine, "reduce(plus, partials)", "reduce(plus, reversed(partials))",
     "reduce(plus, partials[1:] + partials[:1])"),
    (fp._combine, "plus(a, b)", "a", "b", "plus(a, a)", "plus(b, b)"),
    (fp.rounded_sum, "round_finite(a + b, fmt)", "a + b", "round_finite(a - b, fmt)",
     "round_finite(abs(a) + b, fmt)"),
    (fp.fixed_partials, "sum(block)", "sum(block[:-1])", "sum(map(abs, block))",
     "sum(block[1:])"),
    (fp._winner, "scores[0] > scores[1]", "scores[0] < scores[1]", "True", "False"),
]


def projections():
    x = tp.rational_matrix(2, 3, 1)
    a = tp.rational_matrix(3, 7, 2)
    b = tp.rational_matrix(7, 5, 3)
    groups = [[0, 1], [2], [3, 4, 5, 6]]
    parts = tp.partials(x, a, b, groups)
    return tp.partition([2, 1, 4]), parts, tp.sum_partials(parts), tp.add_bias(x, [2, -3, 1])


def collectives():
    rows = [[Fraction(7 * i - r, i + r + 1) for i in range(11)] for r in range(7)]
    accepted = []
    for value in [Fraction(5, 4), Fraction(3, 2), Fraction(7, 4)]:
        try:
            c.check_bandwidth(4, value)
        except ValueError:
            accepted.append(False)
        else:
            accepted.append(True)
    return c._ring(rows), c._rabenseifner(rows), accepted


def attention():
    return c.attention([[1], [-3], [0], [2], [1], [-2]],
                       [[1], [3], [-4], [2], [-1], [0]],
                       [[i - 2, -i] for i in range(6)], [1, 2, 1, 2])


def rounding():
    result = []
    for fmt, bits in fp.PRECISION.items():
        gap = Fraction(2, 1 << bits)
        tiny = Fraction(1, 1 << (125 + bits))
        for v in (tiny, tiny / 2, 1 + gap / 2, 1 + 3 * gap / 4, 1 + 3 * gap / 2, Fraction(-5, 3)):
            result.append(fp.round_finite(v, fmt))
        terms = fp.logits(fmt)[0]
        for p in (1, 2, 4, 8):
            result.append(fp.fixed_partials(terms, p, 4, 64))
            for schedule in fp.SCHEDULES:
                value = fp.rounded_sum(terms, fmt, p, schedule)
                result.append((value, fp._winner([value, Fraction(1, 2)])))
    return result


def mutants(sites):
    for function, old, *edits in sites:
        source = inspect.getsource(function)
        if source.count(old) != 1:
            raise RuntimeError(f"ambiguous mutation site in {function.__name__} for {old}")
        for edit in edits:
            # Compile only a named local function. Never execute record contents.
            scope = {}
            text = source.replace(old, edit)
            exec(compile(text, "<mutation>", "exec"), function.__globals__, scope)
            yield function, scope[function.__name__], old, edit


class MutationTests(unittest.TestCase):
    def test_semantic_mutants(self):
        killed = 0
        for sites, probe in [(PROJECTION, projections), (COLLECTIVE, collectives),
                             (ATTENTION, attention), (ROUNDING, rounding)]:
            baseline = probe()
            for function, mutant, old, edit in mutants(sites):
                with self.subTest(function=function.__name__, old=old, edit=edit):
                    with patch.object(inspect.getmodule(function), function.__name__, mutant):
                        self.assertNotEqual(probe(), baseline)
                    killed += 1
        self.assertEqual(killed, 148)
        print(f"semantic mutants killed={killed}")


if __name__ == "__main__":
    unittest.main()
