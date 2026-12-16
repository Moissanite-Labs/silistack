"""Run the contract suite against single, targeted source changes.

Each tuple gives one unique source fragment and alternative implementations.
Compile and import errors are campaign failures. No production file is edited.
"""

import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_certificates import Contracts

CHANGES = (
    # Numeric domains, vector arithmetic, and the prefix ladder.
    ("type(x) not in (int, Fraction)", "False", "not isinstance(x, (int, Fraction))"),
    ("not x or len(x) != len(y)", "not x", "len(x) != len(y)"),
    ("_exact(a) * _exact(b)", "_exact(a) + _exact(b)", "a * _exact(b)", "_exact(a) * b",
     "_exact(a) ** 2", "_exact(a) * abs(_exact(b))"),
    ("_exact(a) - _exact(b)", "_exact(b) - _exact(a)", "_exact(a) + _exact(b)",
     "a - _exact(b)", "_exact(a) - b"),
    ("_exact(t) ** 2", "_exact(t)", "abs(_exact(t))", "t ** 2", "_exact(t) ** 3"),
    ("16, 32, 64, 128, 256", "16, 32, 64, 256", "16, 32, 65, 128, 256"),
    ("widths[-1] != len(x)", "widths[-1] > len(x)", "widths[-1] < len(x)"),
    ("stop <= start", "stop < start", "stop <= 0", "stop >= start"),
    ("total += energy(x[start:stop])", "total = energy(x[start:stop])",
     "total += energy(x[:stop])", "total += energy(x[start:stop-1])",
     "total += energy(x[start+1:stop])"),
    ("result.append(total)", "result.insert(0, total)", "result.append(int(total))"),

    # Signs, strict inequalities, tail energies and off-by-one errors.
    ("_exact(query_tail) < 0", "False", "query_tail < 0", "_exact(query_tail) <= 0"),
    ("_exact(diff_tail) < 0", "False", "diff_tail < 0", "_exact(diff_tail) <= 0"),
    ("_exact(delta) > 0 and", "True and", "delta > 0 and", "_exact(delta) < 0 and",
     "_exact(delta) > 0 or"),
    ("delta ** 2 > query_tail * diff_tail",
     "delta ** 2 >= query_tail * diff_tail", "delta ** 2 < query_tail * diff_tail",
     "delta > query_tail * diff_tail", "delta ** 2 > query_tail + diff_tail",
     "delta ** 2 > query_tail ** 2", "delta ** 2 > diff_tail ** 2",
     "delta ** 2 > query_tail", "delta ** 2 > diff_tail",
     "float(delta ** 2) > float(query_tail * diff_tail)"),
    ("if type(d) is not int or not 1 <= d <= len(q):",
     "if not 1 <= d <= len(q):", "if not 0 <= d <= len(q):", "if not 1 <= d < len(q):"),
    ("dot(q[:d], diff[:d])", "dot(q, diff)", "dot(q[:d], x[:d])",
     "dot(q[:d], y[:d])", "dot(q[:d+1], diff[:d+1])"),
    ("qt = energy(q[d:])", "qt = energy(q[:d])", "qt = energy(q[d+1:])", "qt = energy(q)"),
    ("dt = energy(diff[d:])", "dt = energy(x[d:])", "dt = energy(y[d:])",
     "dt = energy(diff[:d])", "dt = energy(diff[d-1:])"),
    ("full = dot(q, diff)", "full = delta", "full = dot(q, x)", "full = dot(q, y)"),
    ("(full - delta) ** 2 > qt * dt", "(full - delta) ** 2 >= qt * dt",
     "(full + delta) ** 2 > qt * dt"),

    # Pair indexing, boundary tests, candidate selection and metadata checks.
    ("len(docs) < 2", "len(docs) < 1", "len(docs) <= 2"),
    ("energy(difference(x[d:], y[d:]))", "energy(x[d:])", "energy(y[d:])",
     "energy(difference(x, y))", "energy(difference(x[:d], y[:d]))"),
    ("Tails(d, len(q), energy(q[d:]), pairs)", "Tails(d, len(q), energy(q), pairs)",
     "Tails(d, d, energy(q[d:]), pairs)", "Tails(d, len(q), energy(q[d:]), pairs[::-1])"),
    ("type(k) is not int or not 1 <= k < n", "not 1 <= k < n", "not 0 <= k < n",
     "not 1 <= k <= n"),
    ("type(tails.d) is not int", "False"),
    ("type(tails.dimension) is not int", "False"),
    ("len(q) == tails.d <= tails.dimension", "len(q) <= tails.dimension", "len(q) == tails.d"),
    ("len(tails.pairs) !=", "len(tails.pairs) >", "len(tails.pairs) <"),
    ("reverse=True)[:k]", "reverse=False)[:k]", "reverse=True)[:k+1]", "reverse=True)[-k:]"),
    ("(i in chosen) == (j in chosen)", "(i in chosen) != (j in chosen)",
     "i in chosen or j in chosen", "False"),
    ("not ordered or i not in chosen", "True", "False", "not ordered and i not in chosen"),
    ("scores[i] >= scores[j]", "scores[i] < scores[j]", "True"),
    ("if i in chosen else", "if j in chosen else"),
    ("scores[a] - scores[b]", "scores[a] + scores[b]", "scores[b] - scores[a]", "scores[a]"),
    ("tails.query, dt", "tails.query, 0", "0, dt", "tails.query, tails.pairs[0]"),
    ("return None", "return winners"),

    # Encoding, masks, bitplane intersections and signed contributions.
    ("type(t) is not int or t not in alphabet", "t not in alphabet", "type(t) is not int"),
    ("if _exact(t) >= 0", "if _exact(t) > 0", "if _exact(t) <= 0", "if t >= 0"),
    ("sign_bits(u) ^ sign_bits(v)", "sign_bits(u) & sign_bits(v)",
     "sign_bits(u) | sign_bits(v)", "sign_bits(u) ^ sign_bits(u)"),
    ("len(u) - 2 * h", "len(u) + 2 * h", "len(u) - h", "2 * h - len(u)", "h"),
    ("_codes(u, (-1, 1))", "_codes(u, (-1, 0, 1))"),
    ("_codes(v, (-1, 1))", "_codes(v, (-1, 0, 1))"),
    ("if t == 1)", "if t >= 0)", "if t == -1)"),
    ("if t == -1)", "if t <= 0)", "if t == 1)"),
    ("return pos, neg", "return neg, pos", "return pos, pos"),
    ("(p & r)", "(p | r)", "(p & s)"),
    ("(n & s)", "(n ^ s)", "(n & r)"),
    ("(p & s)", "(p | s)", "(p & r)"),
    ("(n & r)", "(n ^ r)", "(n & s)"),
    ("pp + nn - pn - np", "pp - nn - pn - np", "pp + nn + pn - np",
     "pp + nn - pn + np", "pp + nn - 2 * pn", "pp + nn"),
    ("not -128 <= t <= 127", "not -127 <= t <= 127", "not -128 < t < 127",
     "not -129 <= t <= 127", "not -128 <= t <= 128"),
    ("if bits & (1 << i)", "if not bits & (1 << i)", "if bits & (1 << (i + 1))"),
    ("2 * selected - sum(q)", "selected - sum(q)", "sum(q) - 2 * selected", "selected"),
    ("sum(abs(t) for t in q)", "abs(sum(q))", "128 * len(q)", "sum(q)"),

    # Dimensions, butterfly signs, and rational normalization.
    ("size & (size - 1) or scale * scale != size", "scale * scale != size", "size & (size - 1)"),
    ("while step < size", "while step < size // 2"),
    ("= a + b, a - b", "= a - b, a + b", "= a + b, b - a", "= a + b, a + b"),
    ("Fraction(t, scale)", "Fraction(t, size)", "Fraction(t)", "Fraction(t, 2 * scale)"),
)


def variants(source):
    for old, *replacements in CHANGES:
        if source.count(old) != 1:
            raise RuntimeError(f"mutation target must occur once: {old}")
        for new in replacements:
            yield f"{old} -> {new}", source.replace(old, new)


class ContractResult(unittest.TestResult):
    def addError(self, test, err):
        # Count runtime domain and indexing failures. Infrastructure errors
        # such as missing names and failed imports must stop the campaign.
        if not issubclass(err[0], (ValueError, ArithmeticError, IndexError, TypeError)):
            raise err[1]
        super().addError(test, err)


def exercise(module):
    class Variant(Contracts):
        lib = module

    result = ContractResult()
    unittest.defaultTestLoader.loadTestsFromTestCase(Variant).run(result)
    if result.testsRun == 0:
        raise RuntimeError("empty contract suite")
    return result


def main():
    source = (ROOT / 'src/certificates.py').read_text(encoding='utf-8')
    if not exercise(Contracts.lib).wasSuccessful():
        raise RuntimeError("unmutated baseline failed")
    survivors = []
    tested = set()
    with TemporaryDirectory() as directory:
        for i, (description, body) in enumerate(variants(source)):
            if body in tested or body == source:
                raise RuntimeError(f"duplicate or empty mutation: {description}")
            tested.add(body)
            path = Path(directory) / f"variant_{i}.py"
            path.write_text(body, encoding='utf-8')
            spec = importlib.util.spec_from_file_location(path.stem, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result = exercise(module)
            if result.wasSuccessful():
                survivors.append(description)
    print(f"source mutations killed {len(tested) - len(survivors)}/{len(tested)}")
    if survivors or len(tested) < 100:
        raise SystemExit(f"insufficient coverage, survivors: {survivors}")


if __name__ == '__main__':
    main()
