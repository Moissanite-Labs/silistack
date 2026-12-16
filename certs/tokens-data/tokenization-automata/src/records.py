"""Closed, deterministic certificate set. Verify claims before accepting a file."""

import argparse
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import json
import sys

if __package__:
    from . import bpe, dfa, prefix
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    import bpe
    import dfa
    import prefix

DATA = Path(__file__).resolve().parents[1] / "data" / "certificates.jsonl"
MAX_LINE = 65536


def pack(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n").encode("ascii")


def _integer_only(value):
    raise ValueError(f"invalid numeric literal {value[:16]}")


@dataclass(frozen=True)
class Case:
    kind: str
    name: str
    prove: Callable[[], object]
    check: Callable[[object], None]

    def produce(self):
        return pack({"kind": self.kind, "name": self.name, "proof": self.prove()})

    def validate(self, line):
        if not line or len(line) > MAX_LINE:
            raise ValueError("missing or oversized record")
        try:
            record = json.loads(line.decode("ascii"), parse_float=_integer_only,
                                parse_constant=_integer_only)
            if pack(record) != line:
                raise ValueError("noncanonical encoding or duplicate key")
        except RecursionError as error:
            raise ValueError("excessive nesting") from error
        if (type(record) is not dict or set(record) != {"kind", "name", "proof"}
                or record["kind"] != self.kind or record["name"] != self.name):
            raise ValueError("wrong schema, input or ordering")
        self.check(record["proof"])


def _fixed(kind, name, prove):
    def check(proof):
        if pack(proof) != pack(prove()):
            raise ValueError("incorrect fixture or obstruction")
    return Case(kind, name, prove, check)


def cases():
    model = bpe.example()
    yield _fixed("rules", "byte_pairs", lambda: model.pairs)
    for data in bpe.samples():
        yield Case("bpe", data.hex(), partial(model.certificate, data),
                   partial(model.verify, data))
    tokens = dfa.vocabulary()
    for name, machine in dfa.grammars().items():
        yield Case("dfa", name, partial(machine.certificate, tokens),
                   partial(machine.verify, tokens))
    for name, data in prefix.corpora().items():
        yield Case("prefix", name, partial(prefix.certificate, data),
                   partial(prefix.verify, data))
    for module in (bpe, dfa, prefix):
        yield _fixed("obstruction", module.__name__.split(".")[-1], module.obstructions)


def validate(stream):
    counts = Counter()
    for number, case in enumerate(cases(), 1):
        try:
            case.validate(stream.readline(MAX_LINE + 1))
        except ValueError as error:
            raise ValueError(f"record {number} ({case.kind}): {error}") from error
        counts[case.kind] += 1
    if stream.read(1):
        raise ValueError("trailing data")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="rebuild the checked-in file")
    parser.add_argument("file", type=Path, nargs="?", default=DATA)
    args = parser.parse_args()
    if args.generate:
        lines = []
        for case in cases():
            line = case.produce()
            case.validate(line)
            lines.append(line)
        args.file.write_bytes(b"".join(lines))
    with args.file.open("rb") as stream:
        counts = validate(stream)
    print("Verified", sum(counts.values()), "records", dict(counts))


if __name__ == "__main__":
    main()
