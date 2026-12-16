"""Run the original unit tests against one compiled source-level fault at a time."""

import ast
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Fixed operator families. Leave loop progress, annotations and module setup alone.
REPLACE = {
    ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add, ast.Div: ast.Mult,
    ast.Pow: ast.Mult, ast.Mod: ast.FloorDiv, ast.FloorDiv: ast.Mod,
    ast.LShift: ast.RShift, ast.RShift: ast.LShift, ast.BitAnd: ast.BitOr,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.GtE: ast.Lt,
    ast.Gt: ast.LtE, ast.LtE: ast.Gt, ast.In: ast.NotIn, ast.NotIn: ast.In,
    ast.Is: ast.IsNot, ast.IsNot: ast.Is,
}


def variants(tree, path):
    """Mutate one operator, including individual links of chained comparisons."""
    guards = {id(s.test) for s in ast.walk(tree) if isinstance(s, ast.While)}
    starts = {id(s.args[0]) for s in ast.walk(tree)
              if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
              and s.func.id == "range" and len(s.args) == 2}
    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.ClassDef)):
            continue
        for expr in ast.walk(fn):
            if id(expr) in guards:
                continue
            # Skip the first required term of a triangular traversal.
            if id(expr) in starts and isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
                old = expr.right
                expr.right = ast.copy_location(ast.Constant(2), old)
                variant = compile(tree, str(path), "exec")
                label = f"{path.name} L{expr.lineno} {ast.unparse(expr)}"
                expr.right = old
                yield label, variant
                continue
            if isinstance(expr, ast.BinOp):
                operators = [expr.op]
            elif isinstance(expr, ast.Compare):
                operators = expr.ops
            else:
                continue
            for index, op in enumerate(operators):
                if type(op) not in REPLACE:
                    continue
                new = REPLACE[type(op)]()
                if isinstance(expr, ast.BinOp):
                    expr.op = new
                else:
                    expr.ops[index] = new
                label = f"{path.name} L{expr.lineno}.{expr.col_offset} {ast.unparse(expr)}"
                variant = compile(tree, str(path), "exec")
                if isinstance(expr, ast.BinOp):
                    expr.op = op
                else:
                    expr.ops[index] = op
                yield label, variant


def run(name, source, tests):
    module = types.ModuleType(name)
    module.__file__ = str(ROOT / "src" / f"{name}.py")
    sys.modules[name] = module
    # Import and compilation errors abort the campaign and never count as kills.
    exec(source, vars(module))
    checks = types.ModuleType(f"test_{name}")
    checks.__file__ = tests.co_filename
    saved_path = sys.path[:]
    try:
        exec(tests, vars(checks))
        suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
        result = unittest.TestResult()
        result.failfast = True
        suite.run(result)
        if not result.testsRun or result.skipped:
            raise RuntimeError(f"empty or skipped test run for {name}")
        return result
    finally:
        sys.path[:] = saved_path
        del sys.modules[name]


def main():
    total = 0
    survivors = []
    for name in ("exact", "packing", "drift"):
        path = ROOT / "src" / f"{name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
        test_path = ROOT / "tests" / f"test_{name}.py"
        tests = compile(test_path.read_bytes(), str(test_path), "exec")
        baseline = run(name, compile(tree, str(path), "exec"), tests)
        if not baseline.wasSuccessful():
            raise RuntimeError(f"baseline failed for {name}")
        count = killed = 0
        for label, source in variants(tree, path):
            count += 1
            if run(name, source, tests).wasSuccessful():
                survivors.append(label)
            else:
                killed += 1
        print(f"{name} killed {killed}/{count}")
        total += count
    if survivors:
        raise SystemExit("surviving mutations\n" + "\n".join(survivors))
    if total < 100:
        raise SystemExit("too few mutations")
    print(f"mutations killed {total}/{total}")


if __name__ == "__main__":
    main()
