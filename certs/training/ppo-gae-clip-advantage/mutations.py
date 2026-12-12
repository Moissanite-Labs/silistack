"""Challenge the unchanged checkers with faulty generators and altered evidence."""

from copy import deepcopy
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proofs.corpus import DOMAINS, parse, path, serialise

# Each edit changes one expression. A module that fails to load or a generator
# that crashes fails the test suite. Only rejection by the verifier counts.
EDITS = {
    "advantage": [
        ("gamma * values[t + 1]", "gamma * values[t]"),
        ("gamma * lam * tail", "gamma * tail"),
        ("[1, 1, 0])", "[1, 0, 0])"),
        ("ri - shift", "ri - shift * ri"),
        ("x - mean", "x + mean"),
        ("upper if sign > 0", "upper if sign < 0"),
        ("min(ratio * advantage, clipped * advantage)", "max(ratio * advantage, clipped * advantage)"),
        ("max(value, c * advantage)", "min(value, c * advantage)"),
    ],
    "moments": [
        ("gamma * d[1]", "d[1]"),
        ("variance[2] += p * y * y", "variance[2] += p * y"),
        ("-mse[1] / (2 * mse[2])", "-mse[1] / mse[2]"),
        ("critic[1], tail]", "critic[1], 0]"),
    ],
    "ratio": [
        ("return min(pade, trapezoid), max(pade, trapezoid)", "return pade, trapezoid"),
        ('"k3_lower": r - 1 - hi', '"k3_lower": r - 1 + hi'),
        ("beta * sum(p * _sample(r)[bound]", "beta * sum(_sample(r)[bound]"),
        ('"k1_upper": -lo', '"k1_upper": lo'),
        ("2 * rem > scaled.denominator", "2 * rem < scaled.denominator"),
        ("range(7)", "range(6)"),
        ("(1 << 128) - (1 << 103)", "(1 << 128) - (1 << 104)"),
        ("rounding_midpoint=Q(1, 1 << 150)", "rounding_midpoint=Q(1, 1 << 149)"),
    ],
}

# One falsified conclusion per record, in corpus order. These pass through
# canonical JSON before the checker sees them. No hash comparison is involved.
FIELDS = {
    "advantage": [
        ("trajectories", 0, "trace", 2), ("traces", 1, 1), ("traces", 0, 0),
        ("columns", 2, 0, 2), ("after", 0), ("normalised", 0),
        ("pieces", 0, 0, 1), ("slopes", 2, 2), ("pairs", 1, "outputs", 0),
        ("floored", 1),
    ],
    "moments": [("variance", 2), ("bias",)],
    "ratio": [
        ("pade", "numerator", 1), ("samples", 0, "k3_lower"), ("penalty_upper",),
        ("k1_upper",), ("cleared_margin",), ("ratio_bits",),
        ("rounding_midpoint",), ("result_bits",),
    ],
}


def require_rejection(module, records, name):
    candidate = parse(serialise(records))
    try:
        module.verify(candidate)
    except ValueError:
        return
    raise RuntimeError(f"survived semantic verification: {name}")


def challenge(key, module, directory):
    clean = parse(path(key).read_bytes())
    module.verify(clean)
    source = Path(module.__file__).read_text(encoding="utf-8")
    for i, (before, after) in enumerate(EDITS[key]):
        if source.count(before) != 1:
            raise RuntimeError(f"ambiguous mutation site: {before}")
        file = directory / f"{key}_{i}.py"
        file.write_text(source.replace(before, after), encoding="utf-8")
        mutant = runpy.run_path(str(file))
        require_rejection(module, mutant["generate"](), before)
    if len(FIELDS[key]) != len(clean):
        raise RuntimeError("each record needs an evidence mutation")
    for i, fields in enumerate(FIELDS[key]):
        records = deepcopy(clean)
        target = records[i]["witness"]
        for field in fields[:-1]:
            target = target[field]
        target[fields[-1]] += 1
        require_rejection(module, records, records[i]["name"])
    return len(EDITS[key]), len(clean)


def main():
    with TemporaryDirectory() as tmp:
        kills = [challenge(k, module, Path(tmp)) for k, module in DOMAINS.items()]
    edits, evidence = map(sum, zip(*kills))
    total = edits + evidence
    print(f"Python mutations: {edits} source, {evidence} evidence, "
          f"{total}/{total} killed (100%)")


if __name__ == "__main__":
    main()
