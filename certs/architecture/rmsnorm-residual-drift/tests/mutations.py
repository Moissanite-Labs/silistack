"""Run one compiled, single-operator source mutant at a time against fixed answers."""

import ast
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
from types import FunctionType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import archive
import cancellation
import certificates as cert
import exact

# Change arithmetic or negate one numeric relation. Leave archive parsing
# and the test oracle alone. Structural sequence repetition is excluded.
ARITHMETIC = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
              ast.Div: ast.Mult, ast.Pow: ast.Mult}
NEGATE = {ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.Lt: ast.GtE, ast.GtE: ast.Lt,
          ast.Gt: ast.LtE, ast.LtE: ast.Gt}


def variants(function):
    for node in ast.walk(function):
        if isinstance(node, (ast.BinOp, ast.AugAssign)):
            if isinstance(node, ast.BinOp) and isinstance(node.left, (ast.List, ast.Tuple)):
                continue
            op = node.op
            if type(op) in ARITHMETIC:
                node.op = ARITHMETIC[type(op)]()
                yield node, op, 0
                node.op = op
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                if type(op) in NEGATE:
                    node.ops[i] = NEGATE[type(op)]()
                    yield node, op, i
                    node.ops[i] = op


def mutants(module, targets):
    path = Path(module.__file__)
    tree = ast.parse(path.read_text(encoding="utf8"))
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in targets:
            continue
        for node, op, index in variants(fn):
            # Only the repository's own function body is compiled. Reuse its
            # module globals and preserve defaults, including keyword-only ones.
            compiled = compile(ast.Module(body=[fn], type_ignores=[]), path.name, "exec")
            code = next(c for c in compiled.co_consts if getattr(c, "co_name", None) == fn.name)
            original = getattr(module, fn.name)
            changed = FunctionType(code, vars(module), fn.name, original.__defaults__)
            changed.__kwdefaults__ = original.__kwdefaults__
            label = f"{path.name}:{node.lineno}:{node.col_offset}:{type(op).__name__}:{index}"
            yield fn.name, label, changed


def probes():
    return {
        "invariance": lambda: cert.case("invariance", "4-0", cert.invariance(
            cert.sample(4, Q(1)), Q(5, 3), Q(-19, 2), Q(969, 16))),
        "contraction": lambda: cert.case("invariance", "4-1", cert.invariance(
            cert.sample(4, Q(2, 7)), Q(2, 5), Q(-2), Q(969, 16) * Q(2, 7)**2)),
        "shift": lambda: cert.case("invariance", "4-2", cert.invariance(
            cert.sample(4, Q(11, 3)), Q(1), Q(11, 2), Q(969, 16) * Q(11, 3)**2)),
        "folds": lambda: cert.case("fold", "4-1", cert.folds(
            cert.sample(4, Q(2, 3)), tuple(Q(v, 3) for v in (1, -2, 3, -4)))),
        "attention": lambda: cert.case("attention", "7-1", cert.attention(
            [Q(7 * (-1)**i, 3) for i in range(7)],
            [Q(35 * (-1)**i, 3) if i else Q(-35, 3) for i in range(7)])),
        "prenorm": lambda: cert.case("prenorm", 4, cert.prenorm()),
        "residual": lambda: cert.case("residual", "4-3", cert.residual(4, Q(3, 4))),
        "smooth": lambda: cert.case("smooth", 100, cert.smooth([1, 4, 16, 100])),
        "outlier": lambda: cert.case("outlier", "4-0", cert.outlier(4, 0)),
        "offset": lambda: cert.case("offset", 10, cert.offset(10)),
        "binary32": lambda: cancellation.records()[0],
        "bfloat16": lambda: cancellation.records()[1],
    }


def rejects_bad_rounder():
    # Inject a one-bin error into the rounding backend. The half-step
    # postcondition must detect this even if normal rounding is correct.
    with patch.object(exact, "round", lambda x: round(x) + 1, create=True):
        try:
            exact.quantize([[0, 127]])
        except ValueError:
            return True
    return False


def main():
    tests = probes()
    with archive.DATA.open("rb") as stream:
        golden = {json.loads(line)["id"]: line for line in stream}
    answers = {name: golden[test()["id"]] for name, test in tests.items()}
    for name, test in tests.items():
        if archive.encode(test()) != answers[name]:
            raise RuntimeError(f"baseline failed for {name}")

    if not rejects_bad_rounder():
        raise RuntimeError("baseline accepted a broken quantizer")
    arithmetic = {"root", "mean", "dot", "center", "affine", "add", "normalize",
                  "diagonal", "quantize", "channel_errors", "rank"}
    families = set(tests) - {"binary32", "bfloat16", "shift", "contraction"}
    plans = ((exact, arithmetic), (cert, families | {"sample", "character"}),
             (cancellation, {"_moments", "_welford"}))
    survivors, locations, counts = [], set(), Counter()
    for module, targets in plans:
        for name, label, mutant in mutants(module, targets):
            if label in locations:
                raise RuntimeError(f"duplicate mutant {label}")
            locations.add(label)
            subset = [name] if name in tests else tests
            if name == "invariance":
                subset = ["invariance", "shift", "contraction"]
            with patch.object(module, name, mutant):
                try:
                    killed = any(archive.encode(tests[k]()) != answers[k] for k in subset)
                except (ValueError, ZeroDivisionError):
                    killed = True
                if name == "quantize" and not killed:
                    killed = not rejects_bad_rounder()
            if killed:
                counts[module.__name__] += 1
            else:
                survivors.append(label)
    if survivors or len(locations) < 100:
        raise RuntimeError(f"{len(locations)} mutants, survivors {survivors}")
    print(f"mutants={len(locations)} killed={sum(counts.values())} " +
          " ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
