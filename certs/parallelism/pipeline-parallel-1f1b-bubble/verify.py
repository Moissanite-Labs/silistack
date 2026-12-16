"""Generate, inspect, or verify the published pipeline certificates."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import corpus
import faults
import gradients
from certificates import check_claims, require
from schedules import SCHEMES, schedule


DATA = ROOT / "data"
TABLES = DATA / "schedules.jsonl"
AUX = {DATA / "obstructions.jsonl": corpus.obstructions,
       DATA / "imbalance.jsonl": corpus.slow_cases}
MANIFEST = ROOT / "SHA256SUMS"


def canonical(row):
    return (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def manifest():
    paths = sorted([TABLES, *AUX])
    require(sorted(DATA.glob("*.jsonl")) == paths, "unexpected or missing dataset")
    return "".join(f"{sha256(path.read_bytes()).hexdigest()}  data/{path.name}\n"
                   for path in paths).encode("ascii")


def generate():
    DATA.mkdir(exist_ok=True)
    for path, rows in [(TABLES, (corpus.record(*spec) for spec in corpus.specifications())),
                       *((path, function()) for path, function in AUX.items())]:
        with path.open("wb") as output:
            for row in rows:
                output.write(canonical(row))
    MANIFEST.write_bytes(manifest())


def verify_row(spec, line):
    name, p, m, v, ticks = spec
    row = json.loads(line)
    events = row["events"]
    stats = check_claims(spec, events, row["certificate"])
    residual = gradients.synchronous(p, m, v, events)
    # Regenerate the program independently of the input clock and metadata.
    expected = {"scheme": name, "p": p, "m": m, "v": v, "ticks": ticks,
                "events": schedule(*spec), "certificate": stats, "sync": residual}
    require(canonical(expected) == line, f"schedule regeneration {spec}")
    return row


def verify(export):
    require(MANIFEST.read_bytes() == manifest(), "manifest mismatch")
    specs = list(corpus.specifications())
    require(len(set(specs)) == len(specs), "duplicate specifications")
    counts = {}
    events = laws = 0
    flushed = {}
    output = export.open("w", encoding="ascii") if export else nullcontext()
    with TABLES.open("rb") as stream, output as native:
        if native:
            print(len(specs), file=native)
        for index, spec in enumerate(specs):
            row = verify_row(spec, stream.readline())
            key = (row["p"], row["m"])
            require(flushed.setdefault(key, row["sync"]) == row["sync"], "sync mismatch")
            events += len(row["events"])
            laws += row["certificate"].get("residual") == "0"
            if native:
                corpus.encode_native(row, index, native)
        require(not stream.read(1), "extra schedule")
    for path, make_rows in AUX.items():
        with path.open("rb") as stream:
            for i, row in enumerate(make_rows(), 1):
                require(stream.readline() == canonical(row), f"{path.name} row {i}")
            counts[path.stem] = i
            require(not stream.read(1), "extra obstruction")
    killed = faults.mutations()
    print(f"python schedules={len(specs)} events={events} closed_forms={laws} "
          f"sync_zero={len(specs)} imbalance={counts['imbalance']} "
          f"obstructions={counts['obstructions']} mutations={killed} PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action")
    commands.add_parser("generate")
    check = commands.add_parser("check")
    check.add_argument("--export", type=Path)
    table = commands.add_parser("table")
    table.add_argument("scheme", choices=SCHEMES)
    table.add_argument("p", type=int)
    table.add_argument("m", type=int)
    table.add_argument("--chunks", type=int, default=1)
    table.add_argument("--ticks", type=int, nargs=3, default=(1, 1, 1), metavar=("F", "B", "W"))
    args = parser.parse_args()
    if args.action == "generate":
        generate()
    elif args.action == "table":
        print(json.dumps(corpus.record(args.scheme, args.p, args.m, args.chunks, args.ticks),
                         indent=2))
    else:
        verify(getattr(args, "export", None))


if __name__ == "__main__":
    main()
