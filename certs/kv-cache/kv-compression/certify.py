"""Generate or verify the complete, canonical fixture corpus."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import drift, mla, oracle, quant, spectrum
from src.native import ISAS, Native

CORPUS = ROOT / "data" / "certificates.jsonl"
FAMILIES = {"mla": mla, "rope": mla, "spectrum": spectrum, "quant": quant,
            "drift": drift, "packed": oracle}
MAX_BYTES = 65536


def examples():
    return [r for module in (mla, spectrum, quant, drift, oracle) for r in module.records()]


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def _forbid(_):
    raise ValueError("expected integer or rational string")


def _integer(text):
    if len(text) > 32:
        raise ValueError("integer too large")
    return int(text)


def decode(line):
    """Accept exactly one canonical ASCII line. Re-encoding detects duplicate keys."""
    if len(line) > MAX_BYTES:
        raise ValueError("record too long")
    try:
        row = json.loads(line.decode("ascii"), parse_int=_integer, parse_float=_forbid,
                         parse_constant=_forbid)
        if type(row) is not dict or set(row) != {"kind", "name", "inputs", "claims"}:
            raise ValueError("invalid record envelope")
        if type(row["kind"]) is not str or row["kind"] not in FAMILIES:
            raise ValueError("unknown certificate kind")
        if type(row["name"]) is not str or not re.fullmatch("[a-z0-9-]{1,64}", row["name"]):
            raise ValueError("invalid certificate name")
        if line != encode(row):
            raise ValueError("noncanonical record")
    except RecursionError as exc:
        raise ValueError("excessive nesting") from exc
    return row


def check_line(line, reference, native):
    row = decode(line)
    if (row["name"] != reference["name"] or row["kind"] != reference["kind"]
            or encode(row["inputs"]) != encode(reference["inputs"])):
        raise ValueError("unexpected fixture or order")
    # Every submitted claim is recomputed from its inputs before native replay.
    FAMILIES[row["kind"]].verify(row)
    native.verify(row)
    return row


def check_file(stream, native):
    records = []
    for number, example in enumerate(examples(), 1):
        try:
            records.append(check_line(stream.readline(MAX_BYTES + 1), example, native))
        except ValueError as exc:
            raise ValueError(f"record {number} failed ({exc})") from exc
    if stream.read(1):
        raise ValueError("unexpected trailing data")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=CORPUS)
    parser.add_argument("--generate", action="store_true", help="write canonical corpus to stdout")
    args = parser.parse_args()
    if args.generate:
        for row in examples():
            sys.stdout.buffer.write(encode(row))
        return
    native = Native()
    with args.path.open("rb") as stream:
        rows = check_file(stream, native)
    counts = Counter(r["kind"] for r in rows)
    print(f"verified={len(rows)}", *(f"{k}={n}" for k, n in sorted(counts.items())),
          "paths=" + ",".join(ISAS[a] for a in native.paths))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(f"verification failed ({error})")
