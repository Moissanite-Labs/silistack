"""Generate, authenticate and replay the exact certificates in isolation."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# -I excludes the script directory. Resolve our package relative to this file.
sys.path.insert(0, str(ROOT))
from certs import cache, decode, obstructions, rank

SUITES = {
    "data/cache.jsonl": cache,
    "data/decode.jsonl": decode,
    "data/obstructions.jsonl": obstructions,
    "data/rank.jsonl": rank,
}


def canonical(suite):
    return b"".join(
        (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
         + "\n").encode("ascii") for row in suite.records()
    )


def manifest(files):
    return "".join(f"{hashlib.sha256(blob).hexdigest()}  {name}\n"
                   for name, blob in sorted(files.items())).encode("ascii")


def validate(files, sums, expected):
    if files.keys() != SUITES.keys():
        raise ValueError("incomplete or unexpected dataset")
    if manifest(files) != sums:
        raise ValueError("checksum mismatch")
    for name, blob in files.items():
        if not blob or blob != expected[name]:
            raise ValueError("regeneration mismatch in " + name)


def corruption_tests(files):
    """Check stale digests and re-sealed corruptions without editing the corpus."""
    sums = manifest(files)
    count = 0

    def reject(changed, hashes):
        nonlocal count
        try:
            validate(changed, hashes, files)
        except ValueError:
            count += 1
        else:
            raise ValueError("dataset corruption accepted")

    reject(files, sums[:-1])
    reject(files, sums + sums)
    reject({**files, "extra.jsonl": b"{}\n"}, sums)
    for name, blob in files.items():
        rest = files.copy()
        del rest[name]
        reject(rest, manifest(rest))
        flipped = {**files, name: bytes([blob[0] ^ 1]) + blob[1:]}
        reject(flipped, sums)
        reject(flipped, manifest(flipped))
        head, _, tail = blob.partition(b"\n")
        for data in (tail, head + b"\n" + blob, tail + head + b"\n"):
            edited = {**files, name: data}
            reject(edited, manifest(edited))
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true",
                        help="replace the JSONL files and SHA256SUMS after verification")
    args = parser.parse_args()
    expected = {name: canonical(suite) for name, suite in SUITES.items()}
    if args.generate:
        files = expected
    else:
        files = {"data/" + p.name: p.read_bytes()
                 for p in (ROOT / "data").glob("*.jsonl")}
        validate(files, (ROOT / "SHA256SUMS").read_bytes(), expected)

    total = killed = 0
    for name, suite in SUITES.items():
        counts = Counter()
        for line, raw in enumerate(files[name].splitlines(), 1):
            row = json.loads(raw)
            try:
                suite.verify(row)
            except ValueError as error:
                raise ValueError(f"{name} line {line} failed verification") from error
            counts[row["kind"]] += 1
        mutants = suite.mutations()
        if not counts or mutants < 1:
            raise ValueError("empty verification suite " + name)
        total += sum(counts.values())
        killed += mutants
        print(name, dict(sorted(counts.items())), f"mutants={mutants}")
    corruptions = corruption_tests(files)
    if args.generate:
        (ROOT / "data").mkdir(exist_ok=True)
        for name, blob in files.items():
            (ROOT / name).write_bytes(blob)
        (ROOT / "SHA256SUMS").write_bytes(manifest(files))
    print(f"PASS records={total} semantic_mutants={killed} corruptions={corruptions}")


if __name__ == "__main__":
    main()
