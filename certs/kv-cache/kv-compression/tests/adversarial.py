"""Count arithmetic edits separately from malformed or substituted records."""

import sys
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from certify import CORPUS, FAMILIES, Native, check_file, check_line, encode


def leaves(value, path=()):
    if isinstance(value, (dict, list)):
        for key in (value if isinstance(value, dict) else range(len(value))):
            yield from leaves(value[key], path + (key,))
    elif value != "undefined":
        yield path, value


def replace(record, path, value):
    copy = deepcopy(record)
    target = copy
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return copy


def must_reject(check, *args):
    try:
        check(*args)
    except ValueError:
        return
    raise RuntimeError(f"surviving edit in {check.__name__}")


def mutations(record, native):
    """Exercise semantic checks directly without parsing, hashing or fixture matching."""
    kind = record["kind"]
    independent = total = 0
    for path, value in leaves(record["claims"]):
        changed = value+1 if type(value) is int else str(Fraction(value)+1)
        mutant = replace(record, ("claims", *path), changed)
        must_reject(FAMILIES[kind].verify, mutant)
        total += 1
        must_reject(native.verify, mutant)
        independent += 1
    return total, independent


def corruptions(row):
    body = encode(row)
    # Distinct serializations including duplicates that a permissive parser
    # would silently discard. Each case carries the original record identity.
    yield body[:-1]
    yield body[:-2] + b"\n"
    yield b" " + body
    yield body[:-1] + b"\r\n"
    yield b"\xef\xbb\xbf" + body
    yield body[:-1] + b"\x00\n"
    yield b'{"kind":"alias",' + body[1:]
    yield b'{"claims":{},' + body[1:]
    yield body[:-2] + b',"extra":true}\n'
    yield body[:-2] + b',"extra":NaN}\n'
    yield body[:-2] + b',"extra":1.0}\n'
    yield body[:-2] + b',"extra":1' + b'0'*40 + b'}\n'
    yield encode([row])
    for key in row:
        yield encode({k: v for k, v in row.items() if k != key})
    yield encode({**row, "inputs": []})
    yield encode({**row, "kind": "unknown"})
    yield encode({**row, "name": "replacement"})
    for part in ("inputs", "claims"):
        path, _ = next(leaves(row[part]))
        for bad in (None, True, [], {}, "1/0", "01", "1e999999999"):
            yield encode(replace(row, (part, *path), bad))


def main():
    native = Native()
    with CORPUS.open("rb") as stream:
        rows = check_file(stream, native)
    by_kind = Counter()
    native_kills = 0
    seen = set()
    for row in rows:
        total, independent = mutations(row, native)
        by_kind[row["kind"]] += total
        native_kills += independent
        for line in corruptions(row):
            if line in seen:
                raise RuntimeError("duplicate corruption")
            seen.add(line)
            must_reject(check_line, line, row, native)
    count = sum(by_kind.values())
    if min(count, native_kills) < 100 or len(seen) < 500:
        raise RuntimeError("adversarial coverage regression")
    print(f"mutations={count}/{count} native={native_kills}/{native_kills}",
          *(f"{k}={n}" for k, n in sorted(by_kind.items())))
    print(f"corruptions={len(seen)}/{len(seen)}")


if __name__ == "__main__":
    main()
