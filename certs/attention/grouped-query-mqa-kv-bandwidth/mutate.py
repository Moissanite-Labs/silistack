"""Corrupt inputs and claims in memory, then attack the file checks separately."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory


checker = runpy.run_path(str(Path(__file__).with_name("verify.py")))
Rejected = checker["Rejected"]


def reject(function, value, label, reason=""):
    try:
        function(value)
    except Rejected as error:
        if reason and reason not in str(error):
            raise RuntimeError(f"{label} failed at the wrong check: {error}") from error
        return
    raise RuntimeError(f"undetected corruption in {label}")


def change(name, value):
    # Preserve structure and change one scalar at the last coordinate.
    if type(value) is list:
        return value[:-1] + [change(name, value[-1])]
    if type(value) is int:
        return value + 1
    if name == "wall":
        return "memory" if value != "memory" else "compute"
    if name == "kind":
        return "orthogonal" if value == "prefix" else "prefix"
    if name in ("scalar", "tiled"):
        return f"{int(value, 16) ^ 1:08x}"
    return str(Fraction(value) + 1)


def mutate_rows(directory):
    counts = Counter()
    seen = set()
    for stem, check in checker["CHECKS"].items():
        path = directory / (stem + ".jsonl")
        for number, line in enumerate(path.read_bytes().splitlines(), 1):
            row = json.loads(line)
            check(row)  # Positive control before each family of edits.
            kind = row.get("kind", stem)
            for name, value in row.items():
                label = f"{path.name} line {number} field {name}"
                reject(check, row | {name: change(name, value)}, label)
                counts["fields"] += 1
                if kind not in seen:
                    smaller = row.copy()
                    del smaller[name]
                    reject(check, smaller, label + " missing")
                    reject(check, row | {name: True}, label + " boolean")
                    counts["schema"] += 2
            if kind not in seen:
                reject(check, row | {"extra": 0}, "extra field")
                counts["schema"] += 1
                seen.add(kind)
    for bad in ("-0", "2/2", "1.0", "1/0", "1/-1", " 1", "1e99999999", "2" * 129, 1.0, None):
        reject(checker["rational"], bad, "invalid rational")
        counts["schema"] += 1
    return counts


def mutate_symbolic():
    # Repeated logits make multiplicity observable, cancellation leaves a
    # zero coefficient. A distinct third score tests the exponent labels.
    def compare(terms):
        checker["softmax_identity"]([0, 0, 1], [[1], [-1], [3]], terms)

    compare({0: (2, [0]), 1: (1, [3])})
    reject(compare, {0: (1, [0]), 1: (1, [3])}, "multiplicity", "denominator")
    reject(compare, {0: (2, [1]), 1: (1, [3])}, "coefficient", "numerator")
    reject(compare, {0: (2, [0]), 2: (1, [3])}, "exponent", "denominator")
    return 3


def mutate_files(source):
    # Re-seal selected corruptions to exercise the checker beyond the hash gate.
    verify = checker["verify"]
    originals = {p.name: p.read_bytes() for p in source.glob("*.jsonl")}
    with TemporaryDirectory() as temp:
        root = Path(temp)
        manifest = root / "SHA256SUMS"

        def install(contents):
            lines = []
            for name, data in sorted(contents.items()):
                (root / name).write_bytes(data)
                lines.append(f"{sha256(data).hexdigest()}  {name}\n")
            manifest.write_bytes("".join(lines).encode())

        install(originals)
        verify(root)
        count = 0
        for name, data in originals.items():
            path = root / name
            path.unlink()
            reject(verify, root, name, "file set")
            path.write_bytes(data[:-1])
            reject(verify, root, name, "SHA256SUMS")
            path.write_bytes(data)
            count += 2
        extra = root / "extra.jsonl"
        extra.touch()
        reject(verify, root, "extra file", "file set")
        extra.unlink()
        manifest.write_bytes(manifest.read_bytes()[1:])
        reject(verify, root, "manifest", "SHA256SUMS")
        count += 2

        name = "broadcast.jsonl"
        first, rest = originals[name].split(b"\n", 1)
        bad = json.loads(first)
        bad["y_sq"] = "0"
        wrong = json.dumps(bad, sort_keys=True, separators=(",", ":")).encode()
        for data, reason in (
                (rest, "missing"), (first + b"\n" + originals[name], "duplicate"),
                (wrong + b"\n" + rest, "y norm"), (b" " + originals[name], "canonical"),
                (b'{"G":1,' + originals[name][1:], "canonical"),
                (b"[]\n" + rest, "field set"), (b"{\n" + rest, "line 1")):
            install(originals | {name: data})
            reject(verify, root, name, reason)
            count += 1
    return count


if __name__ == "__main__":
    data = checker["DATA"]
    totals = mutate_rows(data)
    totals["symbolic"] = mutate_symbolic()
    totals["files"] = mutate_files(data)
    print("Python mutations rejected", " ".join(f"{k}={v}" for k, v in totals.items()),
          f"total={sum(totals.values())}")
