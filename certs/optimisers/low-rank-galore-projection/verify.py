"""Validate the complete corpus without loading either generator."""

from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import drift
import exact
from exact import require


SIZES = {"drift": 3, "memory": 74, "moments": 12, "projection": 72,
         "stagnation": 8, "trajectory": 8, "truncation": 30}
MANIFEST = "dd961ce67f150392d34188690848ebc4592105f04d70f88d158098806dbadbe5"


def parse(line):
    row = json.loads(line)
    # This also rules out duplicate keys, alternate number spellings and CRLF.
    require(json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) == line,
            "noncanonical JSON")
    return row


def load(root):
    expected = {f"{name}.jsonl" for name in SIZES}
    require({p.name for p in (root / "data").iterdir()} == expected, "unexpected dataset")
    manifest = (root / "SHA256SUMS").read_bytes()
    require(sha256(manifest).hexdigest() == MANIFEST, "manifest digest")
    hashes = []
    groups = {}
    for name, count in SIZES.items():
        path = f"data/{name}.jsonl"
        blob = (root / path).read_bytes()
        hashes.append(f"{sha256(blob).hexdigest()}  {path}\n")
        lines = blob.decode("ascii").split("\n")
        require(lines.pop() == "" and len(lines) == count == len(set(lines)), f"{path} rows")
        groups[name] = [parse(line) for line in lines]
    require("".join(hashes).encode("ascii") == manifest, "data digest")
    return groups


def check(family, row):
    if family == "drift":
        drift.verify(row)
        return {"cast" if row["k"] == 0 else "Gram-Schmidt"}
    return exact.verify(family, row)


def validate(groups):
    coverage = set()
    for name, rows in groups.items():
        for i, row in enumerate(rows, 1):
            try:
                coverage.update(check(name, row))
            except (ValueError, ArithmeticError) as exc:
                raise ValueError(f"{name}.jsonl line {i}: {exc}") from exc
    expected = {"cast", "Gram-Schmidt", "strict", "optimal", "tied optimum", "same span",
                "rank deficient", "stalled", "Adam step differs", "complete", "proper",
                "many windows"}
    expected.update(f"{side} {cost}" for side in ("left", "right")
                    for cost in ("saves", "equal", "costs"))
    require(expected <= coverage, f"uncovered cases {expected - coverage}")


if __name__ == "__main__":
    data = load(ROOT)
    validate(data)
    print("PASS", sum(map(len, data.values())), "certificates",
          *(f"{name}={len(rows)}" for name, rows in data.items()))
