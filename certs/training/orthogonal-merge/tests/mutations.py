"""Run single-site source mutations against exact and integer unit tests.

Each mutant compiles and loads in a fresh namespace. Only a test failure or
error counts as a kill. The original source must first pass the same tests.
"""

import ast
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_exact
import test_fixed


# Apply a single arithmetic, sign or logical change at each numeric site.
OPERATORS = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mod, ast.Mod: ast.FloorDiv, ast.USub: ast.UAdd,
    ast.And: ast.Or, ast.Or: ast.And,
}
COMPARISONS = {
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Is: ast.IsNot, ast.IsNot: ast.Is,
    ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.NotIn: ast.In,
}
FUNCTIONS = {
    "add": "sub", "sub": "add", "plus": "minus", "minus": "plus",
    "min": "max", "max": "min", "_orthogonal": "_square",
    "transpose": "_identity", "inverse": "_identity", "_transform": "_identity",
}


def edits(node):
    """Yield (field, replacement) pairs without altering the input tree."""
    match node:
        case ast.Compare(ops=ops):
            for i, old in enumerate(ops):
                changed = ops.copy()
                changed[i] = COMPARISONS[type(old)]()
                yield "ops", changed
        case ast.BinOp(left=ast.List()) | ast.BinOp(left=ast.Call(func=ast.Name(id="tuple"))):
            return  # Sequence operations are outside the arithmetic sweep.
        case ast.BinOp(left=ast.Name(), op=ast.Add(), right=ast.Constant(value=1)):
            yield "right", ast.Constant(2)  # skip the first trailing index
        case ast.BinOp() | ast.AugAssign() | ast.BoolOp() | ast.UnaryOp():
            if type(node.op) in OPERATORS:
                yield "op", OPERATORS[type(node.op)]()
        case ast.Name(id=name) if name in FUNCTIONS:
            yield "id", FUNCTIONS[name]
        case ast.If(test=test, body=body):
            if isinstance(test, (ast.Name, ast.Call)):
                yield "test", ast.UnaryOp(ast.Not(), test)
            if isinstance(body[0], ast.Raise):
                yield "test", ast.Constant(False)  # bypass the guard
        case ast.keyword(arg="invert", value=ast.Constant(value=value)):
            yield "value", ast.Constant(not value)


def mutants(tree, path):
    # The native binding lives outside the arithmetic oracle.
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name == "_pack":
            continue
        for node in ast.walk(fn):
            for field, replacement in edits(node):
                original = getattr(node, field)
                before = ast.unparse(node).splitlines()[0]
                setattr(node, field, replacement)
                try:
                    ast.fix_missing_locations(node)
                    after = ast.unparse(node).splitlines()[0]
                    site = f"{fn.name}:{node.lineno}:{node.col_offset}"
                    yield f"{site} {before} -> {after}", compile(tree, str(path), "exec")
                finally:
                    setattr(node, field, original)


def run(code, tests, cases):
    namespace = {"__name__": "mutant", "_identity": lambda x: x}
    exec(code, namespace)
    bindings = {k: v for k, v in namespace.items() if not k.startswith("_") and k in vars(tests)}
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in cases)
    result = unittest.TestResult()
    result.failfast = True
    with patch.dict(vars(tests), bindings):
        suite.run(result)
    if not result.testsRun or result.skipped:
        raise RuntimeError("missing or skipped tests")
    return result


def check(name, tests, cases, expected):
    path = ROOT / "src" / f"{name}.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    baseline = run(compile(tree, str(path), "exec"), tests, cases)
    if not baseline.wasSuccessful():
        raise RuntimeError(f"{name} baseline failed: {baseline.errors + baseline.failures}")
    survivors = []
    seen = set()
    for label, code in mutants(tree, path):
        if label in seen:
            raise RuntimeError(f"duplicate mutation {label}")
        seen.add(label)
        if run(code, tests, cases).wasSuccessful():
            survivors.append(label)
    count = len(seen)
    print(f"{name} killed {count - len(survivors)}/{count}")
    for label in survivors:
        print("survived", label)
    if survivors or count != expected:
        raise RuntimeError(f"{name} requires {expected} killed mutants")


if __name__ == "__main__":
    exact_cases = (test_exact.MatrixTests, test_exact.CayleyTests, test_exact.PolarTests)
    check("exact", test_exact, exact_cases, 106)
    check("fixed", test_fixed, (test_fixed.IntegerTests,), 44)
