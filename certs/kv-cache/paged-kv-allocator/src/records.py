"""Recompute every certificate and compare its exact, typed JSON fields."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from attention import certify, fragmentation, make_batch
from explore import explore
from traces import replay
from witnesses import witnesses

DEFAULT = Path(__file__).resolve().parents[1] / "data" / "certificates.jsonl"
MAX_LINE = 128 * 1024


def _cases():
    for B in (4, 8, 16, 32):
        for bits in (8, 16):
            for seed in range(4):
                batch = make_batch(seed, B, bits)
                layout = [{k: req[k] for k in ("L", "table")} for req in batch["requests"]]
                yield {"kind": "attention", "B": B, "bits": bits, "seed": seed,
                       "H": batch["H"], "D": batch["D"], "M": batch["M"],
                       "layout": layout, "proof": certify(batch)}
        yield {"kind": "tight_bound", "B": B, "lengths": [1] * 7,
               "proof": fragmentation([1] * 7, B, reservation=128 * B)}
        for seed in range(2):
            for step in replay(B, seed):
                yield {"kind": "transition", "seed": seed, **step}
    for witness in witnesses():
        yield {"kind": "obstruction", **witness}
    yield {"kind": "reachability", **explore()}


def expected():
    for index, case in enumerate(_cases()):
        yield {"version": 1, "index": index, **case}


def encode(record):
    return (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("ascii")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def _forbidden(value):
    raise ValueError(f"invalid number {value[:20]}")


def check_line(raw, reference):
    if not raw.endswith(b"\n") or len(raw) > MAX_LINE:
        raise ValueError("oversized or unterminated record")
    try:
        parsed = json.loads(raw.decode("ascii"), object_pairs_hook=_object,
                            parse_float=_forbidden, parse_constant=_forbidden)
        # Typed comparison avoids the equality of True and 1 in Python.
        if encode(parsed) != encode(reference):
            raise ValueError(f"record {reference['index']} differs from recomputation")
    except RecursionError as exc:
        raise ValueError("record nesting too deep") from exc


def verify(stream, cases):
    count = 0
    for case in cases:
        check_line(stream.readline(MAX_LINE + 1), case)
        count += 1
    if stream.read(1):
        raise ValueError("trailing records")
    return count


def write(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            for record in expected():
                tmp.write(encode(record))
            tmp.close()
            pending.chmod(0o644)
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate before checking")
    parser.add_argument("path", type=Path, default=DEFAULT, nargs="?")
    args = parser.parse_args()
    if args.write:
        write(args.path)
    with args.path.open("rb") as stream:
        n = verify(stream, expected())
    print(f"{n} certificates verified")


if __name__ == "__main__":
    main()
