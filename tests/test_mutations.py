"""Run single-operator source mutants in memory against numerical probes."""

import ast
from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import sys
import unittest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

# Restrict substitutions to arithmetic on values, excluding sizes and indices.
TARGETS = {
    "rope": {"_unit", "homogeneous", "_apply", "_dot", "_add", "fold",
             "_overlap", "ntk", "ramp", "yarn"},
    "fixed": {"nearest", "_cycle", "rotate", "score"},
}
REPLACEMENTS = {
    ast.Mult: (ast.Add, ast.Sub), ast.Add: (ast.Sub, ast.Mult),
    ast.Sub: (ast.Add, ast.Mult), ast.Div: (ast.Add, ast.Mult),
    ast.FloorDiv: (ast.Add, ast.Sub), ast.Pow: (ast.Mult, ast.Add),
}


def candidates(tree, module):
    for func in tree.body:
        if not isinstance(func, ast.FunctionDef) or func.name not in TARGETS[module]:
            continue
        for node in ast.walk(func):
            if not isinstance(node, ast.BinOp) or type(node.op) not in REPLACEMENTS:
                continue
            if func.name in ("_apply", "rotate"):
                if any(isinstance(x, ast.Name) and x.id in ("i", "len") for x in ast.walk(node)):
                    continue
            for op in REPLACEMENTS[type(node.op)]:
                yield func.name, node, op


def probe_rope(ns):
    bands = (F(2, 3), F(1, 3))
    q, k = (2, -3, 8, 7), (7, 4, 6, -2)
    for t in (*bands, F(-5, 7)):
        yield ns["circle"](t)
        for m in (-9, 2, 5, 11):
            yield ns["homogeneous"](t, m)
    yield ns["rotate"](q, bands, 3)
    yield ns["dot"](q, k)
    w = ns["fold"](((4, 3), (6, 3), (-3, 9), (-8, 7)), (2, F(4, 3), 3, F(6, 7)))
    yield w
    yield ns["affine"](w, (3, 9), k, bands, -5)
    yield ns["scores"]((q, k), (k, q), bands, (1, 4), 2)
    t = tuple(F(1, j) for j in (1, 2, 3, 5, 7, 8))
    yield ns["ntk"](t, F(5, 4))
    yield ns["ramp"](t, 2, 7)
    yield ns["yarn"](t, 4, (0, 0, F(1, 5), F(3, 5), 1, 1))


def probe_fixed(ns):
    for num in (4, 8, -7, -16, -20, 23):
        yield ns["nearest"](num, 8)
    yield ns["table"](12, -3)
    yield ns["score"]((3021, -570, 912, 13), (18, 9, -1432, 27),
                      (8123, -10101, 6543, 16234), (-15690, 19, 3512, 9012))


def compile_module(tree, name):
    ns = {"__name__": name}
    exec(compile(tree, name + ".py", "exec"), ns)
    return ns


def run_mutations():
    results = Counter()
    survivors = []
    for module, probe in (("rope", probe_rope), ("fixed", probe_fixed)):
        tree = ast.parse((SRC / (module + ".py")).read_text(encoding="utf-8"))
        expected = list(probe(compile_module(tree, module)))
        for func, node, op in candidates(tree, module):
            before = node.op
            label = (module, func, node.lineno, node.col_offset, op.__name__)
            node.op = op()
            try:
                mutated = compile_module(tree, module)
            finally:
                node.op = before
            try:
                actual = list(probe(mutated))
            except (ValueError, ArithmeticError):
                # A well-formed numerical input failed to produce a result.
                results["rejected"] += 1
            else:
                if actual != expected:
                    results["changed"] += 1
                else:
                    survivors.append(label)
    return results, survivors


class MutationTests(unittest.TestCase):
    def test_source_mutations(self):
        detected, survivors = run_mutations()
        print(f"mutations killed={sum(detected.values())} changed={detected['changed']} "
              f"rejected={detected['rejected']} surviving={len(survivors)}")
        self.assertEqual(survivors, [])
        self.assertGreaterEqual(sum(detected.values()), 100)


if __name__ == "__main__":
    unittest.main()
