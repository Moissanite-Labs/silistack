"""First-order arithmetic mutations of the five rational certificate builders."""

import ast
import sys
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import certificates
from verify import DATA, read_records


def edits(node):
    """Each replacement has the same scalar or matrix type as the original."""
    if isinstance(node, ast.BinOp):
        if isinstance(node.left, ast.List):
            return  # Identity matrix allocation.
        if isinstance(node.op, ast.Add) and isinstance(node.left, ast.Name):
            if node.left.id in {"a1", "u"}:
                yield "reverse concatenation", ast.BinOp(node.right, ast.Add(), node.left)
                return
        operators = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
                     ast.Div: ast.Mult, ast.FloorDiv: ast.Mod, ast.Pow: ast.Mult}
        op = ast.Mult if ast.unparse(node) == "m + n" else operators[type(node.op)]
        yield "scalar arithmetic", ast.BinOp(node.left, op(), node.right)
    elif isinstance(node, ast.Compare) and len(node.ops) == 1:
        # Distinguish equality from strict savings at the crossover.
        if isinstance(node.ops[0], ast.Lt) and ast.unparse(node.left) == "factored":
            yield "crossover", ast.Compare(node.left, [ast.LtE()], node.comparators)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name == "mul":
            for factor, label in ((0, "drop product"), (-1, "negate product")):
                yield label, ast.Call(ast.Name("scale", ast.Load()),
                                      [ast.Constant(factor), node], [])
        elif name == "scale":
            yield "omit scale", node.args[1]
        elif name in {"add", "sub"}:
            other = "sub" if name == "add" else "add"
            yield "matrix arithmetic", ast.Call(ast.Name(other, ast.Load()), node.args, [])
        elif name in {"norm2", "dot", "inner"}:
            # A wrong initial accumulator, including the zero-residual guards.
            yield "biased reduction", ast.BinOp(node, ast.Sub(), ast.Constant(1))


class ReplaceOne(ast.NodeTransformer):
    def __init__(self, target, replacement):
        self.target, self.replacement = target, replacement

    def visit(self, node):
        if node is self.target:
            return self.replacement
        return super().visit(node)


def mutants():
    path = Path(certificates.__file__)
    module = ast.parse(path.read_text(encoding="utf8"))
    for func in module.body:
        if not isinstance(func, ast.FunctionDef) or func.name not in certificates.PROVERS:
            continue
        for index, node in enumerate(ast.walk(func)):
            for label, replacement in edits(node):
                clone = deepcopy(func)
                target = list(ast.walk(clone))[index]
                body = ReplaceOne(target, deepcopy(replacement)).visit(clone)
                tree = ast.fix_missing_locations(ast.Module([body], type_ignores=[]))
                # Compile only trusted functions from the source tree, never record data.
                namespace = vars(certificates).copy()
                exec(compile(tree, path.name, "exec"), namespace)
                yield func.name, label, node.lineno, ast.unparse(node), namespace[func.name]


def matches(builder, record):
    claims = builder(record["inputs"], None)
    return certificates.dump(certificates.encode(claims)) == certificates.dump(record["claims"])


class MutationTests(unittest.TestCase):
    def test_source_mutations(self):
        groups = {kind: [] for kind in certificates.PROVERS}
        for record in read_records(DATA):
            if record["kind"] in groups:
                groups[record["kind"]].append(record)
                self.assertTrue(matches(certificates.PROVERS[record["kind"]], record))
        counts, survivors = Counter(), []
        for kind, label, line, expression, builder in mutants():
            counts[label] += 1
            for record in groups[kind]:
                try:
                    if not matches(builder, record):
                        break
                except ValueError:
                    break  # The perturbed calculation violated an exact identity.
            else:
                survivors.append((kind, label, line, expression))
        self.assertGreaterEqual(counts.total(), 100)
        print(f"source mutations={counts.total()} killed={counts.total() - len(survivors)}")
        self.assertEqual(survivors, [])


if __name__ == "__main__":
    unittest.main()
