"""Generate or replay the canonical row certificates and check tiled reductions."""

import argparse
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from .cases import PATTERNS, TREES, cases
    from .obstructions import witnesses
    from .online import backward, forward, normalize
    from .reference import reference, selected
else:
    if __name__ == "__main__":
        sys.path.insert(0, str(HERE))
    from cases import PATTERNS, TREES, cases
    from obstructions import witnesses
    from online import backward, forward, normalize
    from reference import reference, selected

DATA = HERE.parent / "data"


class InvalidRecord(ValueError):
    """A malformed certificate or a failed equation."""


def require(condition, reason):
    if not condition:
        raise InvalidRecord(reason)


def canonical(obj):
    return (json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode()


def vector(xs):
    return None if xs is None else [str(x) for x in xs]


def inputs(case):
    mask = case.mask
    return {
        "name": case.name, "base": str(case.base), "scores": vector(case.scores),
        "values": [vector(v) for v in case.values], "grad": vector(case.grad),
        "shift": str(case.shift),
        "mask": {
            "query": mask.query, "window": mask.window, "sinks": mask.sinks,
            "block_size": mask.block_size,
            "blocks": None if mask.blocks is None else sorted(mask.blocks),
        },
    }


def expected(case):
    return reference(case.scores, case.values, case.mask, case.grad, case.base)


def record(case):
    ref = expected(case)
    return {
        "input": inputs(case), "m": None if ref.m is None else str(ref.m),
        "ell": str(ref.ell), "o": vector(ref.o), "output": vector(ref.output),
        "p": vector(ref.p), "dp": vector(ref.dp),
        "D": None if ref.D is None else str(ref.D), "ds": vector(ref.ds),
    }


def _check_claim(value, truth, label):
    if truth is None:
        require(value is None, label)
    elif isinstance(truth, tuple):
        require(type(value) is list and len(value) == len(truth), label)
        for x, y in zip(value, truth, strict=True):
            _check_claim(x, y, label)
    else:
        # Check canonical spelling before any conversion of untrusted numerals.
        require(type(value) is str and value == str(truth), label)


def verify_line(line, case):
    """Bind one line to a known experiment, then independently check every claim."""
    require(type(line) is bytes and len(line) <= 131072, "invalid record size")
    try:
        obj = json.loads(line.decode("ascii"))
        encoded = canonical(obj)
    except (ValueError, RecursionError) as exc:
        raise InvalidRecord("invalid JSON") from exc
    require(encoded == line, "noncanonical JSON")
    require(type(obj) is dict and obj.keys() == {"input", "m", "ell", "o", "output",
                                                "p", "dp", "D", "ds"}, "schema")
    require(canonical(obj["input"]) == canonical(inputs(case)), "unexpected input")
    ref = expected(case)
    for label, value in ref._asdict().items():
        _check_claim(obj[label], value, label)
    return ref


def replay(case, ref):
    keys = selected(len(case.scores), case.mask)
    runs = gradients = 0
    for offset in (Q(0), case.shift):
        scores = tuple(s + offset for s in case.scores)
        maximum = None if ref.m is None else ref.m + offset
        for widths in PATTERNS:
            for tree in TREES:
                state = forward(scores, case.values, case.mask, widths, tree, case.base)
                runs += 1
                tag = f"{case.name} {offset} {widths} {tree}"
                require(state == (maximum, ref.ell, ref.o), f"state {tag}")
                if not keys:
                    try:
                        normalize(state)
                    except ValueError:
                        continue
                    raise InvalidRecord(f"unguarded empty row {tag}")
                output = normalize(state)
                require(output == ref.output, f"output {tag}")
                for k, x in enumerate(output):
                    column = [case.values[j][k] for j in keys]
                    require(min(column) <= x <= max(column), f"coordinate bound {tag}")
                g = backward(scores, case.values, case.mask, state, case.grad, case.base)
                gradients += 1
                require(g == (ref.p, ref.dp, ref.D, ref.ds), f"Jacobian {tag}")
                require(sum(g.p) == 1 and min(g.p) >= 0, f"simplex {tag}")
                require(sum(g.ds) == 0, f"zero sum {tag}")
    return runs, gradients


def verify_file(path):
    rows = runs = gradients = 0
    with path.open("rb") as stream:
        for case in cases():
            ref = verify_line(stream.readline(131073), case)
            n, b = replay(case, ref)
            rows += 1
            runs += n
            gradients += b
        require(not stream.read(1), "extra certificate")
    return rows, runs, gradients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", action="store_true", help="write certificates to stdout")
    args = parser.parse_args()
    if args.generate:
        for case in cases():
            sys.stdout.buffer.write(canonical(record(case)))
        return

    rows, runs, gradients = verify_file(DATA / "certificates.jsonl")
    examples = witnesses()
    payload = json.dumps(examples, sort_keys=True, indent=2) + "\n"
    require(payload.encode() == (DATA / "obstructions.json").read_bytes(), "witness mismatch")
    print(f"records={rows} forward={runs} backward={gradients} witnesses={len(examples)} "
          "residual=0 gradient_sum=0")


if __name__ == "__main__":
    main()
