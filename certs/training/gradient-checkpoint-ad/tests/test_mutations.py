"""Change one arithmetic operator in the implementation, then run fixed probes."""

import ast
from collections import Counter
from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ad, differences, fixed, revolve


# Restrict mutations to arithmetic in the actual formulas. Avoid editing loop
# bounds, index arithmetic, bit widths, container concatenation and dispatch.
TARGETS = {
    ad: {"__add__", "__mul__", "__truediv__", "_evaluate", "_pullback",
         "_projective", "_linear_term", "jacobian", "_dot", "accumulate", "stale_witness"},
    fixed: {"coefficients", "encode", "evaluate"},
    differences: {"experiment"},
    revolve: {"minimum", "full_tape", "replay", "_costs"},
}

REPLACE = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
           ast.Div: ast.Mult, ast.Pow: ast.Mult, ast.USub: ast.UAdd}


def targeted(name, expression):
    if name == "_pullback":
        return expression.startswith(("adj[", "tape["))
    if name == "evaluate":
        return not expression.startswith("output +")
    if name == "encode":
        return expression == "value * SCALE"
    if name == "_costs":
        return expression in ("k + left + right", "k + left", "1 + a", "n * (n - 1)")
    if name == "replay":
        return expression.startswith(("advances[", "dp ", "dx ", "x **", "2 * x", "-x", "-y", "-dx"))
    if name == "_linear_term":
        return expression != "k + 1"  # identical signs for k+1 and k-1
    return True


def mutants(module):
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name not in TARGETS[module]:
            continue
        for node in ast.walk(fn):
            if not isinstance(node, (ast.BinOp, ast.AugAssign, ast.UnaryOp)):
                continue
            old = node.op
            if type(old) not in REPLACE or not targeted(fn.name, ast.unparse(node)):
                continue
            label = f"{fn.name}:{node.lineno} {ast.unparse(node)}"
            if fn.name == "_evaluate" and isinstance(old, ast.Add):
                node.op = ast.Mult()  # subtraction is not a DAG primitive
            else:
                node.op = REPLACE[type(old)]()
            yield label, ast.unparse(tree)
            node.op = old


def probes(source, impl):
    if source is ad:
        for graph in impl.families().values():
            yield impl.certify(graph, (Q(2, 3), 3, -2), (1, 7, 5), (7, -3))
        yield impl.accumulate((2, 3), [(2, 3), (7, -1), (2, 2)], [[0, 2], [1]])
        yield impl.stale_witness()
    elif source is fixed:
        for length in (2, 17, 128):
            yield impl.evaluate(length, (109, -768, 233, 1280, -512, -109))
    elif source is differences:
        for bits, power in ((32, 1), (64, 4), (32, 8), (64, 15)):
            yield impl.experiment(bits, power)
    elif source is revolve:
        for n, s in ((2, 1), (5, 2), (8, 3)):
            yield impl.minimum(n, s)
            yield impl.exhaustive(n, s)
            yield impl.full_tape(n)
            yield impl.replay(n, s, impl.schedule(n, s))


def load_mutant(path, code):
    path.write_text(code, encoding="utf-8")
    spec = spec_from_file_location("src._mutant", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Mutation(unittest.TestCase):
    def test_arithmetic_faults(self):
        killed = Counter()
        with TemporaryDirectory() as directory:
            for module in TARGETS:
                reference = tuple(probes(module, module))
                sources = set()
                for label, code in mutants(module):
                    with self.subTest(source=module.__name__, edit=label):
                        self.assertNotIn(code, sources)
                        sources.add(code)
                        path = Path(directory) / f"{module.__name__}_{len(sources)}.py"
                        variant = load_mutant(path, code)
                        try:
                            observed = tuple(probes(module, variant))
                        except ArithmeticError:
                            pass  # a certificate check or exact division failed
                        else:
                            self.assertNotEqual(observed, reference, f"survived {label}")
                        killed[module.__name__] += 1
        print("killed", sum(killed.values()), dict(killed))
        self.assertGreaterEqual(sum(killed.values()), 100)


if __name__ == "__main__":
    unittest.main()
