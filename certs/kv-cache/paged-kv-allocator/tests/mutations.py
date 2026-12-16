"""Run the normal unit tests on explicit, single-site source mutations."""

from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_attention
import test_pool


# Each anchor is unique in the named file. Changes to source must preserve
# that property or deliberately update the catalog.
ATTENTION = (
    # Input domains and fragmentation.
    ("type(x) is int and x >= lower", "isinstance(x, int) and x >= lower"),
    ("x >= lower", "x > lower"),
    ("(4, 8, 16, 32)", "(4, 8, 16)"),
    ("bits in (8, 16)", "bits == 8"),
    ("len(values) == count", "len(values) >= count + 1"),
    ("-limit <= x < limit", "-limit < x < limit"),
    ("-limit <= x < limit", "-limit <= x <= limit"),
    ("type(x) is int and -limit", "isinstance(x, int) and -limit"),
    ("_integer(reservation, longest)", "_integer(reservation, 0)"),
    ("longest + B - 1", "longest + B"),
    ("(-length) % B", "length % B"),
    ("len(lengths) * (B - 1)", "len(lengths) * (B - 2)"),
    ("waste <= bound", "waste < bound"),
    ("reservation - sum(lengths)", "reservation + sum(lengths)"),
    # Table extent, inverse, physical stride and offset.
    ("len(table) == (length + B - 1) // B", "len(table) == (length + B) // B"),
    ("_integer(p) and p < M", "_integer(p) and p < M - 1"),
    ("page: block for block", "page: block + 1 for block"),
    ("table[t // B] * B", "table[0] * B"),
    ("* B + t % B", "* B + t // B"),
    ("divmod(addr, B)", "divmod(addr, B + 1)"),
    ("* B + offset == t", "* B - offset == t"),
    # Dense columns, paged gather, score and value reductions.
    ("j = i % width", "j = 0"),
    ("mul, q[j:j + D]", "mul, q[j:j + D - 1]"),
    ("k[i:i + D]", "v[i:i + D]"),
    ("scores[j // D::H]", "scores[0::H]"),
    ("v[j::width]", "v[j::D]"),
    ("src, dst = slot * width", "src, dst = t * width"),
    ("slot * width, t * width", "slot * width, t * D"),
    ('k[src:src + width] == request["k"][dst:dst + width]', "True"),
    ('v[src:src + width] == request["v"][dst:dst + width]', "True"),
    ("range(h * D, (h + 1) * D)", "range(0, D)"),
    ("q[j] * k[src + j]", "q[j] + k[src + j]"),
    ("k[src + j] for j", "v[src + j] for j"),
    ("scores.append(score)", "scores.append(-score)"),
    ("out[j] += score", "out[j] -= score"),
    ("score * v[src + j]", "score * v[j]"),
    ("score * v[src + j]", "score * k[src + j]"),
    ("[x.numerator, x.denominator]", "[x.denominator, x.numerator]"),
    ("scale * scale == D", "scale * scale <= D"),
    ("H * D, 1 << (bits - 1)", "H * D, 1 << (bits - 2)"),
    ("Fraction(x, scale) for x in out", "Fraction(x // scale) for x in out"),
    ("abs(y - Fraction(x, scale))", "abs(y - Fraction(x))"),
    ('len(request["table"]) * B - length', 'len(request["table"]) * B + length'),
    # Fixtures must retain their shared head and both signed extremes.
    ("high = -low - 1", "high = -low - 2"),
    ("q[:D] = keys[:D]", "q[D:2 * D] = keys[:D]"),
    ("B - seed % B", "B - (seed + 1) % B"),
    ("3 * B - 1", "3 * B"),
)

POOL = (
    # Input boundary and provenance.
    ("0 <= value <= 255", "0 < value <= 255"),
    ("0 <= value <= 255", "0 <= value < 255"),
    ("type(value) is int", "isinstance(value, int)"),
    ("type(M) is int", "isinstance(M, int)"),
    ("type(B) is int", "isinstance(B, int)"),
    ("M > 0", "M >= 0"),
    ("B in (4, 8, 16, 32)", "B in (4, 8, 16)"),
    ("[:len(self.tokens[name])]", "[:len(self.tokens[name]) + 1]"),
    ("(len(pages) + 1) * self.B", "len(pages) * self.B"),
    ("pages.append(page)", "pages.insert(0, page)"),
    ("len(set(map(id, self.pages))) == self.M", "True"),
    ("type(n) is int for n in self.refs", "isinstance(n, int) for n in self.refs"),
    # Staging, allocation and reference deltas.
    ("staged.clock += 1", "staged.clock += 2"),
    ("staged.free, staged.used = self.free.copy()", "staged.free, staged.used = self.free"),
    ("self.refs.copy(), self.last.copy()", "self.refs, self.last.copy()"),
    ("staged._index = self._index.clone()", "staged._index = self._index"),
    ("length + self.B - 1", "length + self.B"),
    ("p = min(self.free)", "p = max(self.free)"),
    ("self.free.remove(p)", "self.free.discard(max(self.free))"),
    ("self.used.add(p)", "self.used.add(0)"),
    ("self.refs[p] += change", "self.refs[p] -= change"),
    ("self.refs[p] += change", "self.refs[p] += 1"),
    ("len(chain) <= self.M * self.B, \"request", "len(chain) < self.M * self.B, \"request"),
    ("p = hits.get(end)", "p = hits.get(start)"),
    ("chunk = chain[start:end]", "chunk = chain[:self.B]"),
    ("[:len(chunk)] = chunk", "[:len(chunk)] = chunk[::-1]"),
    ("self.chains[p] = chain[:end]", "self.chains[p] = chain"),
    ("if len(chunk) == self.B:", "if len(chunk) < self.B:"),
    ("table.append(p)\n        self.tokens", "table.insert(0, p)\n        self.tokens"),
    # Views, completion hits and CoW.
    ("type(length) is int", "isinstance(length, int)"),
    ("0 <= length <= len(self.tokens[source])", "0 < length <= len(self.tokens[source])"),
    ("length <= len(self.tokens[source])", "length < len(self.tokens[source])"),
    ("self.tokens[source][:length]", "self.tokens[source][:length + 1]"),
    ("[:self._size(length)]", "[:length // self.B]"),
    ("self._share(source, dest, len(self.tokens[source]))", "self._share(source, dest, 0)"),
    ("+ bytes([token])", "+ bytes([token ^ 1])"),
    ("offset = (len(chain) - 1) % self.B", "offset = len(chain) % self.B"),
    ("if hit is not None:", "if hit is not None and hit > 0:"),
    ("self._reference(table[-1], -1)", "self._reference(table[-1], 1)"),
    ("table[-1] = hit", "table[-1] = table[-1]"),
    ("self._reference(hit, 1)", "self._reference(hit, -1)"),
    ("if offset == 0:", "if offset <= 1:"),
    ("self.refs[p] > 1 or", "self.refs[p] > 3 or"),
    ("self.refs[p] > 1 or", "self.refs[p] >= 1 or"),
    ("or len(self.chains[p]) % self.B == 0", "or False"),
    ("self.pages[p][:] = self.pages[old]", "self.pages[p][:offset] = self.pages[old][:offset]"),
    ("table[-1] = p", "table[0] = p"),
    ("self._reference(old, -1)", "self._reference(old, 0)"),
    ("self.pages[p][offset] = token", "self.pages[p][offset - 1] = token"),
    ("self._index.insert(chain, p)", "self._index.insert(chain[:-1], p)"),
    # Releases, eviction order, reclamation and radix routing.
    ("self._reference(p, -1)", "self._reference(p, 0)"),
    ("if self.refs[p] == 0", "if self.refs[p] <= 1"),
    ("(self.last[p], p)", "(-self.last[p], p)"),
    ("(self.last[p], p)", "(self.last[p], -p)"),
    ("self.used.remove(p)", "self.used.discard(self.M)"),
    ("self.free.add(p)", "self.free.add(self.M)"),
    ('self.last[p] = b"", 0', 'self.last[p] = b"", self.clock'),
    ("self.pages[p][:] = bytes(self.B)", "self.pages[p][:] = bytes([1]) * self.B"),
    ("yield offset, node.page", "yield offset - 1, node.page"),
    ("not key.startswith(node.edge, offset):", "not key.startswith(node.edge[:1], offset):"),
    ("_Node(key[offset:], page)", "_Node(key[offset:], 0)"),
    ("node.page = page", "node.page = 0"),
    ("only.edge = child.edge + only.edge", "only.edge = only.edge + child.edge"),
    ("duplicate = _Node(child.edge, child.page)", "duplicate = _Node(child.edge, None)"),
)


class Results(unittest.TestResult):
    """An explicit contract rejection of a valid case also kills a mutant."""
    def addSubTest(self, test, subtest, err):
        if err and issubclass(err[0], ValueError):
            self.addFailure(subtest, err)
        else:
            super().addSubTest(test, subtest, err)

    def addError(self, test, err):
        if issubclass(err[0], ValueError):
            self.addFailure(test, err)
        else:
            super().addError(test, err)


def _suite(name, tests, imports, catalog):
    path = HERE.parent / "src" / (name + ".py")
    original = path.read_text(encoding="utf-8")
    baseline = unittest.TestResult()
    unittest.TestLoader().loadTestsFromModule(tests).run(baseline)
    if not baseline.testsRun or baseline.skipped or not baseline.wasSuccessful():
        raise RuntimeError(f"unmodified {name} tests failed or were skipped")
    seen = set()
    for old, new in catalog:
        if original.count(old) != 1 or old == new:
            raise RuntimeError(f"stale mutation anchor {old!r}")
        source = original.replace(old, new)
        if source in seen:
            raise RuntimeError(f"duplicate mutant {old!r}")
        seen.add(source)
        module = ModuleType(name)
        exec(compile(source, path.name, "exec"), module.__dict__)
        replacements = {key: getattr(module, key) for key in imports}
        result = Results()
        result.failfast = True
        with patch.multiple(tests, **replacements):
            unittest.TestLoader().loadTestsFromModule(tests).run(result)
        if result.errors:
            raise RuntimeError(f"unexpected error for {old!r}\n{result.errors[0][1]}")
        if not result.failures:
            raise RuntimeError(f"survived {old!r} -> {new!r}")
    return len(seen)


def run():
    a = _suite("attention", test_attention, ("certify", "make_batch", "fragmentation"), ATTENTION)
    b = _suite("pool", test_pool, ("Pool", "PoolError"), POOL)
    if a + b < 100:
        raise RuntimeError("insufficient mutation coverage")
    return a, b


if __name__ == "__main__":
    print("Python mutants killed", *run())
