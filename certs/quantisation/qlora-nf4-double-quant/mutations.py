"""Fault injection. Only a rejection for the intended reason counts as a kill."""

from copy import deepcopy
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
checker = run_path(str(ROOT / "verify.py"))


def rejected(doc, reason):
    try:
        checker["verify"](doc)
    except ValueError as error:
        if str(error) != reason:
            raise
    else:
        raise ValueError(f"mutation survived: {reason}")


# Mutate one expression at a time in private copies of the actual sources.
# A missed edit, a generation failure or an equivalent mutant fails the test.
FAULTS = (
    ("generate", "return bisect_left(cuts(table), x)",
     "return sum(x >= m for m in cuts(table))", "midpoint tie"),
    ("generate", "(a + b) / 2", "(a + b) / 3", "Voronoi cut"),
    ("generate", "2*i - 15, 15", "2*i - 16, 15", "uniform symmetry"),
    ("generate", "err / total", "err / (total + 1)", "nf4 mean squared error"),
    ("generate", "F(15, 16)**(j*j)", "F(15, 16)**abs(j)", "nf4 mean squared error"),
    ("generate", "F(1, j*j)", "F(1, abs(j))", "nf4 mean squared error"),
    ("generate", "first * second", "second", "full group bit budget"),
    ("generate", "saving / raw", "saving / (4 + raw)", "full group bit budget"),
    ("generate", "max(map(abs, block))", "max(map(abs, xs))", "sharp support bound"),
    ("generate", "abs(qh)*abs(sh - s)", "abs(q)*abs(sh - s)", "triangle inequality"),
    ("generate", "rounded_w / scale", "rounded_w / (scale + 1)", "normalisation"),
    ("formats", "exponent - 10", "exponent - 9", "second scale"),
    ("formats", "trailing, 512", "trailing, 256", "rounded indices"),
    ("adapter", "F(3, len(a))", "F(3)", "frozen map mismatch"),
    ("adapter", "lo | (hi << 4)", "hi | (lo << 4)", "base changed"),
    ("adapter", "bisect_left(cuts, v / m)", "bisect_left(cuts, v)", "incorrect re-encoding"),
)


def algorithm_mutations(doc):
    with TemporaryDirectory() as folder:
        base = Path(folder)
        for name in ("adapter", "formats", "quantiles", "generate"):
            file = name + ".py"
            (base / file).write_bytes((ROOT / file).read_bytes())
        for name, before, after, reason in FAULTS:
            file = base / (name + ".py")
            original = file.read_text(encoding="utf-8")
            if original.count(before) != 1:
                raise ValueError(f"ambiguous source site: {before}")
            file.write_text(original.replace(before, after), encoding="utf-8")
            mutant = run_path(str(base / "generate.py"))["generate"]()
            file.write_text(original, encoding="utf-8")
            if mutant == doc:
                raise ValueError(f"equivalent fault: {before}")
            rejected(mutant, reason)


def evidence_mutations(doc):
    t, c = "theorems", "counterexamples"
    bracket = doc[t]["normal_quantiles"]["brackets"][1]
    shifted = bracket[:2] + [k+1 for k in bracket[2:]]
    faults = (
        ((t, "normal_quantiles", "brackets", 1), shifted, "quantile outside bracket at level 1"),
        ((t, "nf4_geometry", "levels"), dict.fromkeys(doc[t]["nf4_geometry"]["levels"], 0),
         "expected a list of rationals"),
        ((t, "nf4_geometry", "levels", 7), "1/1000", "NF4 words"),
        ((t, "nf4_geometry", "spacings", 5), "0", "spacing"),
        ((t, "zero_obstruction", "zero_errors", 1), "0", "zero representation"),
        ((t, "zero_obstruction", "symmetric_sizes_with_zero", 8), 16, "parity obstruction"),
        ((t, "binomial", "int4", "bins", 32), 8, "int4 nearest"),
        ((t, "double_quantisation", "saving_bpw"), "3/8", "full group bit budget"),
        ((t, "isolation", "block", "changed", 0), 63, "sharp support bound"),
        ((t, "rounding_bound", 0, "bound"), "0", "triangle inequality"),
        ((t, "adapter_equivalence", "rank"), 1, "rank"),
        ((c, "uniform_interval", "nf4"), "1/675", "integrated loss"),
        ((c, "uniform_grid", "int4", "mse"), "0", "int4 mean squared error"),
        ((c, "bimodal", "nf4", "bins", 1), 15, "nf4 nearest"),
        ((c, "power_tail", "nf4", "mse"), "0", "nf4 mean squared error"),
        ((c, "heavy_tail", "remaining_loss", 1), 9, "tail identity"),
        ((c, "shared_scale", "before_after", 1, 1), 1, "peer scale"),
        ((c, "midpoint_flip", 0, "bins"), [0, 0], "bin flip"),
        ((c, "division_flip", 1, "stored_weight"), "0", "weight conversion"),
        ((c, "merge_drift", "rounded"), "-97/128", "invalid coefficient witness"),
    )
    for path, value, reason in faults:
        mutant = deepcopy(doc)
        parent = mutant
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        rejected(mutant, reason)
    return len(faults)


if __name__ == "__main__":
    data = checker["read"](ROOT / "data/certificates.json")
    checker["verify"](data)
    algorithm_mutations(data)
    count = evidence_mutations(data)
    total = len(FAULTS) + count
    print(f"Python mutations killed={total}/{total} (algorithms={len(FAULTS)}, evidence={count})")
