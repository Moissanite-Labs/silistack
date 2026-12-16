"""Check the stored evidence independently of generation, then check its digest."""

import ast
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proofs.corpus import DOMAINS, ROOT, SUMS, manifest, parse, path


def check_sources():
    for file in (ROOT / "proofs").glob("*.py"):
        tree = ast.parse(file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assert)
                    or (isinstance(node, ast.Constant) and type(node.value) in (float, complex))
                    or (isinstance(node, ast.Name) and node.id in {"float", "complex", "eval"})):
                raise ValueError(f"disallowed proof expression in {file.name} line {node.lineno}")


def main():
    check_sources()
    blobs = {key: path(key).read_bytes() for key in DOMAINS}
    if set((ROOT / "certificates").glob("*.json")) != {path(k) for k in DOMAINS}:
        raise ValueError("unexpected certificate file")
    names = set()
    counts = Counter()
    for key, domain in DOMAINS.items():
        records = parse(blobs[key])
        domain.verify(records)
        for record in records:
            if record["name"] in names:
                raise ValueError("repeated claim")
            names.add(record["name"])
            counts[record["kind"]] += 1
    if SUMS.read_bytes() != manifest(blobs):
        raise ValueError("invalid SHA256SUMS")
    print(f"Verified {counts['theorem']} theorems and {counts['counterexample']} "
          "counterexamples")


if __name__ == "__main__":
    main()
