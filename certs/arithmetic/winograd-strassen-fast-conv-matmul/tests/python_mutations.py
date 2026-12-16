"""Generate faulty proofs in isolation and require a specific mathematical rejection."""

from copy import deepcopy
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proofs"))
import rounding
import strassen
import winograd


# Each edit applies once to a pristine copy of one generator.
SOURCE = {
    winograd: [
        ("a - x*b", "a + x*b", "failed inverse identity"),
        ("x**j for j in range(width)", "x**(width-1-j) for j in range(width)",
         "wrong output map"),
        ("Fraction(coefficient, denominator)", "Fraction(coefficient, -denominator)",
         "failed inverse identity"),
        ("Fraction(m*r, n)**d", "Fraction(m*r, n)*d", "incorrect product ratio"),
    ],
    strassen: [
        ("[-1, 0, 1, 0], [0, 1, 0, -1]", "[1, 0, 1, 0], [0, 1, 0, -1]",
         "ordered coefficient mismatch"),
        ("[0, 1, 0, -1], [-1, 0, 1, 0]", "[0, 1, 0, 1], [-1, 0, 1, 0]",
         "ordered coefficient mismatch"),
        ("[1, 0, 0, 1, -1, 0, 1]", "[1, 0, 0, 1, 1, 0, 1]",
         "ordered coefficient mismatch"),
        ("direct(y[1], x[0])", "direct(x[0], y[1])",
         "block commutator does not explain the difference"),
    ],
    rounding: [
        ("and whole % 2", "and whole % 2 == 0", "binary16 sign reversal did not reproduce"),
        ("_round(x, 11,", "_round(x, 10,", "direct or small-tile result lost precision"),
        ("_round(x, 24,", "_round(x, 27,", "first Strassen product did not lose both small blocks"),
        ("q(total + q(x * y))", "total + q(x * y)", "binary16 sign reversal did not reproduce"),
    ],
}

# Add one to the single exact value addressed by each path.
DATA = {
    winograd: [
        (("tiles", 0, "dimensions", 1, "minor", 0, 0), "minor is not the identity"),
        (("tiles", 1, "dimensions", 0, "minimum"), "incorrect rank bound"),
        (("tiles", 1, "condition"), "wrong transform statistic condition"),
        (("tiles", 2, "BT", 7, 3), "failed inverse identity"),
    ],
    strassen: [
        (("products", 0, "ae"), "invalid product expansion"),
        (("swapped_words", 1, "fa"), "missing swap"),
        (("witness", "swapped", 0, 2), "block commutator does not explain the difference"),
        (("levels", 4, "fast"), "wrong recursive work"),
    ],
    rounding: [
        (("binary16", "f2", 3, 3), "direct or small-tile result lost precision"),
        (("binary16", "f4", 3, 3), "binary16 sign reversal did not reproduce"),
        (("binary32", "m1_left", 0, 0), "first Strassen product did not lose both small blocks"),
        (("binary32", "strassen", 2, 3), "binary32 lower-right block loss did not reproduce"),
    ],
}


def from_source(path, source):
    path.write_text(source, encoding="utf-8")
    spec = spec_from_file_location(path.stem, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# These errors may leave the two ill-conditioned examples unchanged. Use
# independent test cases that distinguish the local arithmetic in question.
ARITHMETIC = [
    ("q(total + q(x * y))", "q(total + x * y)", "fused"),
    ("t = _store(t, q)", "t = _store(t, Fraction)", "storage"),
    ("add(m1, m2, -1)", "add(m1, m2)", "block"),
    ("add(a11, a22), add(b11, b22)", "add(a11, a22, -1), add(b11, b22)", "block"),
]


def probes(impl):
    eps = Fraction(1, 1024)
    dot = impl._dot([-1, 1 + eps], [1, 1 - eps], impl.binary16)
    # 1 - eps**2 rounds to 1 before the addition. A fused dot retains -eps**2.
    if dot != 0:
        return "fused"
    value = impl._both_axes([[Fraction(1, 3)]], [[5]], impl.binary16)
    if value != [[Fraction(1137, 2048)]]:
        return "storage"
    identity = [[int(i == j) for i in range(4)] for j in range(4)]
    if impl._strassen(identity, identity, impl.binary32)[0] != identity:
        return "block"
    return None


def arithmetic_tests(directory, source):
    if probes(rounding) is not None:
        raise RuntimeError("failed rounding controls")
    for i, (old, new, expected) in enumerate(ARITHMETIC):
        if source.count(old) != 1:
            raise RuntimeError(f"ambiguous edit {old}")
        impl = from_source(directory / f"probe_{i}.py", source.replace(old, new))
        if probes(impl) != expected:
            raise RuntimeError(f"incorrect outcome for arithmetic mutation {old}")
    print(f"Rounding probes killed {len(ARITHMETIC)}/{len(ARITHMETIC)} source mutations")


def rejected(module, candidate, expected, label):
    # Loading or executing the edited generator must already have succeeded.
    try:
        module.verify(candidate)
    except ValueError as exc:
        if str(exc) != expected:
            raise RuntimeError(f"unexpected rejection of {label}") from exc
        return
    raise RuntimeError(f"surviving mutation in {module.__name__} at {label}")


def run(directory):
    sources = {module: Path(module.__file__).read_text(encoding="utf-8") for module in SOURCE}
    controls = {}
    for module, source in sources.items():
        original = module.generate()
        module.verify(original)
        control = from_source(directory / f"{module.__name__}_control.py", source).generate()
        module.verify(control)
        if original != control:
            raise RuntimeError(f"pristine copy changed {module.__name__}")
        controls[module] = control

    total = sum(map(len, SOURCE.values())) + sum(map(len, DATA.values()))
    killed = 0
    for module, source in sources.items():
        name = module.__name__
        edits = records = 0
        for i, (old, new, expected) in enumerate(SOURCE[module]):
            if source.count(old) != 1:
                raise RuntimeError(f"expected a single occurrence of {old} in {name}")
            candidate = from_source(directory / f"{name}_{i}.py", source.replace(old, new)).generate()
            rejected(module, candidate, expected, old)
            edits += 1
        for path, expected in DATA[module]:
            candidate = deepcopy(controls[module])
            value = candidate
            for key in path[:-1]:
                value = value[key]
            value[path[-1]] += 1
            rejected(module, candidate, expected, path)
            records += 1
        killed += edits + records
        print(f"{name} killed {edits}/{len(SOURCE[module])} source and "
              f"{records}/{len(DATA[module])} certificate mutations")
    arithmetic_tests(directory, sources[rounding])
    total += len(ARITHMETIC)
    killed += len(ARITHMETIC)
    if killed != total:
        raise RuntimeError("incomplete mutation suite")
    print(f"Python mutations killed {killed}/{total} ({100*killed//total}%)")


if __name__ == "__main__":
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=build) as work:
        run(Path(work))
