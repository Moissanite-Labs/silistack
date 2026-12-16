"""Require semantic rejection of changed evidence and faulty generator code."""

from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
FAULTS = {
    "minhash": [
        ("minimum = min(ranks[i] for i in tokens)", "minimum = ranks[tokens[0]]"),
        ("k * (k - 1) * p**2", "k * (k - 1) * p"),
        ("(a * x + c) % 5", "(a * x + c) % 6"),
    ],
    "geometry": [
        ("(2 * (i - j) - 1)", "(2 * (i - j) + 1)"),
        ("return dot > 0", "return dot < 0"),
        ("dot * dot, norms", "dot, norms"),
    ],
    "banding": [
        ("1 - (1 - s**r)**b", "1 - (1 - s**r)**(b + 1)"),
        ("if mask & band == band:", "if mask & band:"),
        ("1 - Q(1, 2**r)", "1 - Q(1, 2**(r - 1))"),
    ],
}
EXPECTED = {"minhash": 10, "geometry": 8, "banding": 10}


def reject(verify, reference, label, data):
    if data == reference:
        raise RuntimeError(f"ineffective mutation: {label}")
    try:
        verify(data)
    except ValueError:
        return
    raise RuntimeError(f"surviving mutation: {label}")


def main():
    reference = runpy.run_path(str(ROOT / "verify.py"))["read_certificates"]()
    evidence = 0
    sources = 0
    for name, edits in FAULTS.items():
        path = ROOT / "proofs" / f"{name}.py"
        module = runpy.run_path(str(path))
        verify = module["verify"]
        baseline = reference[name]
        verify(baseline)
        labels = set()
        for label, mutant in module["mutations"](baseline):
            if label in labels:
                raise RuntimeError(f"duplicate fault: {label}")
            reject(verify, baseline, label, mutant)
            labels.add(label)
        if len(labels) != EXPECTED[name]:
            raise RuntimeError(f"incomplete mutation coverage for {name}")
        evidence += len(labels)

        # The generator must finish successfully. Only a rejection by the
        # unmodified mathematical verifier counts, independent of SHA256SUMS.
        source = path.read_text(encoding="utf-8")
        with TemporaryDirectory() as directory:
            target = Path(directory) / path.name
            for old, new in edits:
                if source.count(old) != 1:
                    raise RuntimeError(f"ambiguous mutation: {old}")
                target.write_text(source.replace(old, new), encoding="utf-8")
                faulty = runpy.run_path(str(target))["generate"]()
                reject(verify, baseline, old, faulty)
                sources += 1
    if sources != 9 or evidence != 28:
        raise RuntimeError("missing mutation tests")
    print(f"Python mutations killed: {sources}/9 source, {evidence}/28 evidence (100%)")


if __name__ == "__main__":
    main()
