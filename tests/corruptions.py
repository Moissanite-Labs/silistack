"""Mutate the serialized proof under a fixed input. Only ValueError is a rejection."""

from collections import Counter
from copy import deepcopy
from itertools import islice
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from records import DATA, cases, pack


def attacks(rows):
    def replace(index, path, value):
        record = deepcopy(rows[index])
        parent = record["proof"]
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        return pack(record)

    def indices(kind):
        return (i for i, record in enumerate(rows) if record["kind"] == kind)

    # Lossy changes and lossless alternatives with a missed merge.
    i = next(indices("rules"))
    for k in range(16):
        yield "rules", i, replace(i, [k, 0], 256 + k)
    merged = (j for j in indices("bpe") if any(t >= 256 for t in rows[j]["proof"]))
    for i in islice(merged, 64):
        yield "noncanonical", i, pack(dict(rows[i], proof=list(bytes.fromhex(rows[i]["name"]))))
    for i in islice(indices("bpe"), 64):
        yield "wrong_bytes", i, pack(dict(rows[i], proof=rows[i]["proof"] + [0]))

    remaining = {True: 64, False: 64}
    for i in indices("dfa"):
        proof = rows[i]["proof"]
        for q, mask in enumerate(proof["masks"]):
            yield "live", i, replace(i, ["live", q], not proof["live"][q])
            yield "distance", i, replace(i, ["distance", q], proof["distance"][q] + 1)
            for j in range(len(proof["lift"][q])):
                enabled = bool(mask & (1 << j))
                if remaining[enabled]:
                    remaining[enabled] -= 1
                    yield ("false_deny" if enabled else "false_allow"), i, replace(
                        i, ["masks", q], mask ^ (1 << j))
    i = next(indices("dfa"))
    for j in range(64):
        q, t = j % 10, (259 + j) % 279
        dest = rows[i]["proof"]["lift"][q][t]
        yield "lift", i, replace(i, ["lift", q, t], (dest + 1) % 10)

    for i in indices("prefix"):
        proof = rows[i]["proof"]
        for key in ("bits", "entropy_floor_bits", "entropy_ceil_bits"):
            yield "bounds", i, replace(i, [key], proof[key] + 1)
        for key in ("compression_ratio", "kraft", "bits_per_byte"):
            for k, v in enumerate(proof[key]):
                yield "ratio", i, replace(i, [key, k], v + 1)
        if rows[i]["name"] == "pseudorandom":
            for k, (_, count, word) in enumerate(proof["codebook"][:128]):
                wrong = str(1 - int(word[0])) + word[1:]
                yield "codeword", i, replace(i, ["codebook", k, 2], wrong)
                if k < 64:
                    yield "count", i, replace(i, ["codebook", k, 1], count - 1)

    for i in indices("obstruction"):
        for key in list(rows[i]["proof"])[:5]:
            yield "witness", i, replace(i, [key], None)

        if rows[i]["name"] == "prefix":
            yield "witness", i, replace(i, ["ambiguous", "bits"], "101")
            yield "witness", i, replace(i, ["ambiguous", "decodings", 0], [1, 0])
            yield "witness", i, replace(i, ["overfull", "kraft"], [1, 1])

    i = next(indices("bpe"))
    clean = pack(rows[i])
    for raw in (b"", b"\xff\n", b"{}\n", b"[]\n", b"null\n", b"[1.0]\n",
                b"NaN\n", b"-Infinity\n", b"[" * 2000 + b"]" * 2000 + b"\n",
                clean[:-1], clean[:-2], clean + b"\n", clean + clean,
                b'{"kind":"bpe",' + clean[1:], b" " * 65537,
                pack(dict(rows[i], extra=1)), pack(dict(rows[i], proof=[True])),
                pack(dict(rows[i], name="00"))):
        yield "schema", i, raw


def main():
    suite = list(cases())
    lines = DATA.read_bytes().splitlines(keepends=True)
    for case, line in zip(suite, lines, strict=True):
        case.validate(line)
    rows = list(map(json.loads, lines))
    counts, seen = Counter(), set()
    for reason, i, corrupted in attacks(rows):
        if corrupted == lines[i] or (i, corrupted) in seen:
            raise RuntimeError(f"redundant attack {reason} at row {i + 1}")
        seen.add((i, corrupted))
        try:
            suite[i].validate(corrupted)
        except ValueError:
            counts[reason] += 1
        else:
            raise RuntimeError(f"accepted {reason} at row {i + 1}")
    if sum(counts.values()) != 640:
        raise RuntimeError(f"incomplete attack set {counts}")
    print(f"Corruptions rejected {sum(counts.values())}/{len(seen)}", dict(counts))


if __name__ == "__main__":
    main()
