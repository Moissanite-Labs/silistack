"""Require semantic rejection of single-site faults with valid new digests."""

from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent

# Each change must still yield a complete, canonically encoded certificate.
# Match the diagnostic to avoid counting incidental exceptions as kills.
GENERATOR = (
    ("t, -t", "t, t", "skew symmetry"),
    ('"inverse": inverse', '"inverse": transpose(inverse)', "inverse"),
    ('"det_plus": det', '"det_plus": -det', "Cayley denominator"),
    ("multiply(transpose(plus), inverse)", "multiply(plus, transpose(inverse))",
     "Cayley equation"),
    ("inverse_and_det(q)[1]", "-inverse_and_det(q)[1]", "proper rotation"),
    ("multiply(out, q)", "multiply(out, transpose(q))", "rotated upstream"),
    ("multiply(transpose(q), folded)", "multiply(q, folded)", "gain absorption"),
    ("[g * x for x in row]", "[x for x in row]", "gain absorption"),
    ("F(energy(rotated), d)", "F(energy(rotated), d + 1)", "forward certificate"),
    ('"normalise_after": lhs', '"normalise_after": rhs', "normalisation counterexample"),
    ("swap, [2, 3]", "swap, [2, 2]", "normalisation counterexample"),
    ("[[2, 0], [0, 2]]", "identity(2)", "normalisation counterexample"),
    ("right = tensor(r, identity(2))", "right = left", "residual witness"),
    ("root if root * root == d else None", "root", "spread certificate"),
    ("d * energy(spike)", "energy(spike)", "spread certificate"),
    ("aligned = apply(dense, h)", "aligned = dense", "spread certificate"),
    ("alternative = apply(dense, q)", "alternative = dense", "spread certificate"),
    ("F(d, max(map(abs, dense)) ** 2)", "F(1, d)", "spread certificate"),
)
PRECISION = (
    ('("binary16", 11)', '("binary16", 10)'),
    ('("binary32", 24)', '("binary32", 23)'),
    ("_defect2(cayley, 5 ** layer)", "_defect2(cayley, 4 ** layer)"),
    ("y[i] + y[j], y[i] - y[j]", "y[i] + y[j], y[j] - y[i]"),
)


def check_mutants(work):
    verifier = runpy.run_path(str(ROOT / "verify.py"))
    baseline = verifier["load"](ROOT)
    verifier["verify"](baseline)
    files = {name: (ROOT / name).read_text("utf-8") for name in ("generate.py", "drift.py")}
    cases = [("generate.py", *test) for test in GENERATOR]
    cases.extend(("drift.py", old, new, "incorrect rotation drift witness")
                 for old, new in PRECISION)
    for name, old, new, reason in cases:
        if files[name].count(old) != 1:
            raise ValueError(f"missing or ambiguous mutation site {old}")
        for file, source in files.items():
            edited = source.replace(old, new) if file == name else source
            (work / file).write_text(edited, "utf-8")
        subprocess.run([sys.executable, "-I", "-B", "-W", "error",
                        work / "generate.py", "--write"], check=True, stdout=subprocess.DEVNULL)
        altered = verifier["load"](work)
        if altered == baseline:
            raise ValueError(f"inactive mutation {old}")
        try:
            verifier["verify"](altered)
        except ValueError as exc:
            if str(exc) != reason:
                raise RuntimeError(f"unexpected rejection for {old}") from exc
        else:
            raise RuntimeError(f"surviving mutation {old}")
    print(f"Python mutations killed {len(cases)}/{len(cases)}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check_mutants(Path(directory))
