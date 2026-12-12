"""Attack record contents without consulting the manifest or regeneration code."""

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.verify import verify

# Every position of each of these claims must be bound to its input.
CLAIMS = {
    "group": "a q det norm2 qw gram",
    "pair": "q r avg defect defect2 gap2 combined",
    "optimum": "s lower d score",
    "indefinite": "s better score improved",
    "asymmetric": "s better score improved",
    "blocks": "fused result",
    "drift": "exact binary64 det_error norm2_error gram_error2 q30 q30_residual",
}


def encode(row):
    return json.dumps(row, sort_keys=True, separators=(",", ":")).encode("ascii")


def change_one(value):
    if type(value) is list:
        for i, x in enumerate(value):
            for bad in change_one(x):
                yield value[:i] + [bad] + value[i + 1:]
    elif type(value) is int:
        yield value ^ 1
    elif value is None:
        yield [["0"]]
    elif "0x" in value:
        yield (-float.fromhex(value)).hex()
    else:
        yield str(Fraction(value) + 1)


def attacks(line):
    row = json.loads(line)
    for key in CLAIMS.get(row["kind"], "").split():
        for value in change_one(row[key]):
            yield "claim", encode({**row, key: value})
    if "direction" in row:
        yield "claim", encode({**row, "direction": ["0"] * len(row["direction"])})
    if "null" in row:
        yield "claim", encode({**row, "null": [["0"], ["0"]]})
    for key in row:
        yield "missing", encode({k: v for k, v in row.items() if k != key})
    yield "unknown", encode({**row, "extra": 0})
    yield "duplicate", b'{"kind":"other",' + line[1:]
    yield "syntax", line[:-1]


def main():
    seen = set()
    counts = Counter()
    for i, line in enumerate((ROOT / "data" / "certificates.jsonl").read_bytes().splitlines(), 1):
        verify(line)
        for kind, bad in attacks(line):
            if bad == line:
                raise RuntimeError("no-op corruption")
            if bad in seen:
                continue
            seen.add(bad)
            try:
                verify(bad)
            except ValueError:
                counts[kind] += 1
            else:
                raise RuntimeError(f"accepted {kind} corruption of record {i}: {bad[:256]!r}")
    if counts["claim"] < 500 or sum(counts.values()) != len(seen):
        raise RuntimeError("insufficient coverage")
    print(f"Rejected {len(seen)}/{len(seen)} distinct corruptions")
    print(" ".join(f"{k}={v}" for k, v in sorted(counts.items())))


if __name__ == "__main__":
    main()
