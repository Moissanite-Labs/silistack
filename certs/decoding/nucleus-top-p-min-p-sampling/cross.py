"""Compare exact rational queries with all three implementations in one stream."""

from fractions import Fraction as Q
from itertools import accumulate
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
MAX = 2**32 - 1
GENERATED = 4096


def reject(value):
    raise ValueError(f"non-integer JSON number {value}")


def records(name):
    lines = (ROOT / "data" / name).read_bytes().splitlines()
    if not lines:
        raise ValueError(f"empty {name}")
    for line in lines:
        yield json.loads(line, parse_float=reject, parse_constant=reject)


def queries(w, p, tau, draws, *, claim=None, crossing=None):
    if not (1 <= len(w) <= 1024 and all(type(x) is int and x >= 0 for x in w)
            and all(x >= y for x, y in zip(w, w[1:])) and 0 < sum(w) <= MAX
            and all(0 < t <= 1 and t.denominator <= MAX for t in (p, tau))):
        raise ValueError("invalid distribution or threshold")
    edges = list(accumulate(w))
    target, limit = p * edges[-1], tau * w[0]
    m = next(i for i, z in enumerate(edges, 1) if z * target.denominator >= target.numerator)
    h = sum(x * limit.denominator >= limit.numerator for x in w)
    z = edges[m - 1]
    if crossing is not None and m != crossing:
        raise ValueError("incorrect exact crossing")
    if claim is not None and (m != claim["nucleus"] or h != claim["min_p"]
                              or Q(z, edges[-1]) != Q(claim["mass"])
                              or len(claim["draws"]) != z):
        raise ValueError("incorrect filter certificate")
    masses = " ".join(map(str, w))
    for draw in draws:
        if not 0 <= draw < z:
            raise ValueError("draw outside retained mass")
        token = next(i for i, end in enumerate(edges) if draw < end)
        if claim is not None and token != claim["draws"][draw]:
            raise ValueError("incorrect interval certificate")
        row = (f"{len(w)} {p.numerator} {p.denominator} {tau.numerator} "
               f"{tau.denominator} {draw} {masses}\n")
        yield row, (m, h, z, token) * 3


def cases():
    for r in records("filters.jsonl"):
        yield from queries(r["weights"], Q(r["p"]), Q(r["tau"]),
                           range(len(r["draws"])), claim=r)
    for r in records("rounding.jsonl"):
        for direction in ("early", "late"):
            cut = r[direction]
            p = Q(cut["threshold"], r["denominator"])
            yield from queries(r["masses"], p, Q(1, 2), [cut["threshold"] - 1],
                               crossing=cut["exact"])

    for i in range(GENERATED):
        n = 2 + i % 1023
        zeros = min(i % 7, n - 2)
        tail = [1 + (j // 3)**2 for j in reversed(range(n - zeros - 1))]
        peak = MAX - sum(tail) if i % 16 in (0, 7) else 2**17 + i
        w = [peak] + tail + [0] * zeros
        rank = 1 + ((i * 2654435761) & MAX) % len(tail)
        prefix = sum(w[:rank])
        # Reducing the denominator by one moves the cut just past equality.
        p = Q(prefix, sum(w) - i % 2)
        tau = Q(w[rank], peak - (i // 2) % 2)
        yield from queries(w, p, tau, [prefix - 1 + i % 2])


def bad_inputs(bridge):
    malformed = [
        "", "0 1 1 1 1 0", "1 1 1 1 1 0", "1 1 1 1 1 0 1 0",
        "1 0 1 1 1 0 1", "1 2 1 1 1 0 1", "1 1 1 0 1 0 1", "1 1 1 1 0 0 1",
        "1 1 1 1 1 0 0", "2 1 1 1 1 0 1 2", "2 1 2 1 1 2 2 1",
        "1 1 1 1 1 -1 1", "1 1 1 1 1 0 1x", f"1 1 1 1 1 0 {MAX + 1}",
        f"2 1 1 1 1 0 {MAX} 1", "1025 1 1 1 1 0" + " 1" * 1025,
    ]
    for row in malformed:
        result = subprocess.run([bridge], input=row + "\n", text=True, capture_output=True)
        if result.returncode != 1 or result.stdout or result.stderr:
            raise ValueError(f"expected a clean rejection of {row!r}: {result.stderr}")
    return len(malformed)


def compare(bridge):
    rows, expected = zip(*cases())
    result = subprocess.run([bridge], input="".join(rows), text=True,
                            stdout=subprocess.PIPE, check=True)
    actual = result.stdout.splitlines()
    if len(actual) != len(rows):
        raise ValueError("wrong number of result rows")
    for i, (line, answers) in enumerate(zip(actual, expected), 1):
        if line != " ".join(map(str, answers)):
            raise ValueError(f"native mismatch at query {i}: {line!r} vs {answers}")
    print(f"{len(rows)} rational queries including {GENERATED} generated cases, "
          f"{12 * len(rows)} exact matches, {bad_inputs(bridge)} malformed rows rejected")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        compare(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 1:
        with TemporaryDirectory() as directory:
            bridge = Path(directory) / "bridge"
            subprocess.run(["cc", "-std=c11", "-O3", "-fno-tree-vectorize", "-Wall",
                            "-Wextra", "-Wpedantic", "-Werror", ROOT / "native/bridge.c",
                            ROOT / "native/kernels.c", "-o", bridge], check=True)
            compare(bridge)
    else:
        raise SystemExit("expected an optional bridge executable")
