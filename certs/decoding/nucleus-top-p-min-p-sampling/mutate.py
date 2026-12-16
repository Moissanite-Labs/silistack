"""Reject field corruptions and executable changes before checking any digest."""

from fractions import Fraction as Q
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
CHECK = runpy.run_path(str(ROOT / "verify.py"))


def changes(value):
    """Substitute a single integer or rational, leaving all siblings untouched."""
    if isinstance(value, dict):
        for key, child in value.items():
            for changed in changes(child):
                yield {**value, key: changed}
    elif isinstance(value, list):
        for i, child in enumerate(value):
            for changed in changes(child):
                yield value[:i] + [changed] + value[i+1:]
    elif type(value) is int:
        yield value + 1
    else:
        yield str(Q(value) + 1)


def rejected(test, value):
    try:
        test(value)
    except ValueError:
        return True
    return False


def fields():
    # Rotate over outputs for the large sweep. Visit every output of the
    # smaller families, including every labelled permutation and rounded sum.
    suites = [
        ("filters", "check_filter", {"weights", "p", "tau", "k"}),
        ("temperature", "cooling", {"base"}),
        ("uniform", "flat_law", {"size", "p"}),
        ("obstructions", "check_case", {"case", "weights", "tau", "p", "k", "grid"}),
        ("rounding", "verify_rounding", set()),
    ]
    count = 0
    for name, test, inputs in suites:
        for i, row in enumerate(CHECK["read"](name)):
            CHECK[test](row)
            outputs = {key: val for key, val in row.items() if key not in inputs}
            candidates = list(changes(outputs))
            if name == "filters":
                candidates = [candidates[i % len(candidates)]]
            for changed in candidates:
                if not rejected(CHECK[test], {**row, **changed}):
                    raise RuntimeError(f"surviving {name} field change on row {i + 1}: {changed}")
                count += 1
    return count


def edits():
    yield "filters", "bisect_left(list", "bisect_right(list"
    yield "filters", "x >= tau", "x > tau"
    yield "filters", '"k_then_p": nucleus(w[:k], p)', '"k_then_p": nucleus(w, p)'
    yield "filters", "min(m, k)", "max(m, k)"
    yield "filters", "law(w[:k])", "law(w)[:k]"
    yield "filters", "Q(sum(kept), sum(w))", "Q(sum(kept), sum(kept))"
    yield "filters", "q = law(kept)", "q = law(w)[:m]"
    yield "filters", "zip(law(w), q)) / 2", "zip(law(w), q))"
    yield "filters", "entropy_power(kept)", "entropy_power(w)"
    yield "filters", "bisect_right(edges", "bisect_left(edges"
    yield "temperatures", "x**beta", "x**1"
    yield "temperatures", "max(ratio, 1 / ratio)", "ratio"
    yield "temperatures", "key=scores.get", "key=scores.get, reverse=True"
    yield "obstructions", "w[i] >= boundary", "w[i] == boundary"
    yield "obstructions", "selected = order[:length]", "selected = order[:length + 1]"
    yield "obstructions", "minimum(row, tau)", "minimum(row, Q(1, 2))"
    yield "rounding", "and q % 2", "and True"
    yield "rounding", "n.bit_length() - 24", "n.bit_length() - 25"


def generated(module, family):
    if family == "obstructions":
        return ({"case": name, **row} for name, row in module[family]())
    if family == "rounding":
        return [module["generate"]()]
    return module[family]()


def sources():
    tests = {"filters": "check_filter", "temperatures": "cooling",
             "obstructions": "check_case", "rounding": "verify_rounding"}
    count = 0
    with TemporaryDirectory() as folder:
        for family, old, new in edits():
            source = "rounding.py" if family == "rounding" else "generate.py"
            program = (ROOT / source).read_text(encoding="utf-8")
            if program.count(old) != 1 or old == new:
                raise ValueError(f"expected a single edit of {old!r}")
            path = Path(folder) / source
            path.write_text(program.replace(old, new), encoding="utf-8")
            module = runpy.run_path(str(path))
            test = CHECK[tests[family]]
            for row in generated(module, family):
                # Compilation, execution and serialisation errors do not count.
                witness = json.loads(json.dumps(row, default=str, allow_nan=False))
                if rejected(test, witness):
                    count += 1
                    break
            else:
                raise RuntimeError(f"surviving source change {old!r} to {new!r}")
    return count


if __name__ == "__main__":
    for invalid in ('{"m":true}', '{"draws":[false]}', '{"n":null}', '{"n":1,"n":2}',
                    '{"p":1e-2}', '{"p":NaN}', '[1,2]'):
        if not rejected(CHECK["decode"], invalid):
            raise RuntimeError(f"accepted malformed record {invalid}")
    for invalid in ([], [0], [1, -1], [1, 2], [True]):
        if not rejected(CHECK["simplex"], invalid):
            raise RuntimeError(f"accepted invalid masses {invalid}")
    altered, programs = fields(), sources()
    total = altered + programs
    print(f"Python mutations killed {total}/{total} (100%): "
          f"{altered} field changes and {programs} source edits")
