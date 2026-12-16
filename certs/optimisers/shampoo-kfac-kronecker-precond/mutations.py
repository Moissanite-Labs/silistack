"""Inject arithmetic errors in producers and alter individual certificate entries."""

from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

from exact import Q, require


def reject(suite, bad, label):
    try:
        suite.verify(bad)
    except ValueError:
        return
    raise RuntimeError(f"surviving mutation in {suite.__name__}: {label}")


def corrupt(suite, records):
    targets = list(suite.mutations())
    require(len(set(targets)) == len(targets), "duplicate mutation")
    require({name for name, _ in targets} == records.keys(), "untested record")
    for name, path in targets:
        # Bypass hashes and regeneration. Only the mathematical checks can reject this.
        bad = deepcopy(records)
        parent = bad[name]
        for part in path[:-1]:
            parent = parent[part]
        value = parent[path[-1]]
        require(type(value) in (int, Q), "expected a numeric target")
        parent[path[-1]] = value + 1
        reject(suite, bad, (name, path))
    return len(targets)


# Each change must leave the producer runnable and yield a different answer.
EDITS = {
    "algebra": [
        ("mm(k, kron(c, d))", "mm(k, kron(d, c))"),
        ("numerator = clear(kron(inv(a), inv(b)))", "numerator = clear(kron(inv(a), b))"),
        ('"value": trace(k)', '"value": trace(a) + trace(b)'),
        ('"value": det(k)', '"value": det(a)**n * det(b)**m'),
        ('"value": mv(kron(tr(d), c), vec(x))', '"value": mv(kron(tr(d), c), vec(tr(x)))'),
    ],
    "fisher": [
        ("for u in g for v in x", "for v in x for u in g"),
        ('"separable": kron(s, a)', '"separable": kron(a, s)'),
        ("(2, 3)):", "(2, 2)):"),
    ],
    "shampoo": [
        ("left = right = eye(2)", "left = right = scale(2, eye(2))"),
        ("mm(a, gradients[-1], b)", "mm(b, gradients[-1], a)"),
        ("Q(roots[0]**2, roots[1]**2)", "Q(roots[0], roots[1])"),
        ("Q(1, k**4)", "Q(1, k**2)"),
        ("mm(y, t), mm(t, z)", "mm(t, y), mm(z, t)"),
    ],
    "precision": [
        ("nearest(y - nearest(rows[j][i]*x))", "nearest(y - rows[j][i]*x)"),
        ("norm(k)*norm(inverse)", "norm(k)"),
    ],
}


def change_formulas(suite, records):
    source = Path(suite.__file__).read_text(encoding="utf-8")
    changes = EDITS[suite.__name__]
    with TemporaryDirectory() as directory:
        for i, (before, after) in enumerate(changes):
            require(source.count(before) == 1, f"ambiguous edit: {before}")
            path = Path(directory).joinpath(f"variant_{i}.py")
            path.write_text(source.replace(before, after), encoding="utf-8")
            spec = spec_from_file_location(path.stem, path)
            variant = module_from_spec(spec)
            spec.loader.exec_module(variant)
            result = variant.generate()
            require(result != records, f"ineffective edit: {before}")
            reject(suite, result, before)
    return len(changes)
