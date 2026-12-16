"""Translate checked rational examples into the native verifier's integer stream."""

import argparse
import json
import math
import subprocess
import tempfile
from fractions import Fraction as Q
from pathlib import Path


def records(name):
    path = Path(__file__).resolve().parent / "data" / (name + ".jsonl")
    for line in path.read_bytes().splitlines():
        yield json.loads(line)


def integer(x):
    if x.denominator != 1:
        raise ValueError("nonintegral scaled claim")
    return x.numerator


def batch(rows, columns, keep, pin=(), *, shift=None, scores=None, victim=None, mass=None):
    """Emit a record. The oracle here uses normalized means, with exact rescaling."""
    p = rows[-1]
    n = len(p)
    denom = math.lcm(*(x.denominator for row in rows for x in row))
    scale = math.lcm(*(x.denominator for col in columns for x in col))
    weights = [integer(x * denom) for row in rows for x in row]
    values = [integer(x * scale) for col in columns for x in col]
    if scores is None:
        scores = [sum(history) for history in zip(*rows)]
    if victim is None:
        victim = min((x, i) for i, x in enumerate(scores) if i not in pin)[1]
    if mass is None:
        mass = sum(p[i] for i in keep)
    a = integer(mass * denom)
    if shift is None:
        shift = [sum(p[i] * col[i] for i in keep) / mass
                 - sum(x * y for x, y in zip(p, col)) for col in columns]
    return [
        n, len(rows), len(columns), *(int(i in pin) for i in range(n)),
        *(int(i in keep) for i in range(n)), *weights, *values,
        *(integer(x * denom) for x in scores), victim, a, denom - a,
        *(integer(x * scale * a * denom) for x in shift),
    ]


def examples():
    for r in records("envelope"):
        columns = [list(map(Q, c)) for c in zip(*r["v"])]
        yield batch([list(map(Q, r["p"]))], columns, r["keep"],
                    shift=list(map(Q, r["shift"])), mass=Q(r["alpha"]))

    for r in records("sink"):
        p, w = list(map(Q, r["p"])), r["w"]
        # If necessary, coalesce equal-valued tokens with identical membership
        # in both policies. The residual and masses are unchanged.
        if len(p) > 257 or math.lcm(*(x.denominator for x in p)) > 1_000_000:
            p = [p[0], sum(p[1:-w]), p[-w], sum(p[1-w:])]
            w = 2
        suffix = list(range(len(p) - w, len(p)))
        values = [[1] + [-1] * (len(p) - 1)]
        yield batch([p], values, suffix, shift=[-Q(r["window_error"])],
                    mass=Q(r["window_mass"]))
        yield batch([p], values, [0, *suffix[1:]], [0], shift=[Q(r["sink_error"])],
                    mass=Q(r["sink_mass"]))

    for r in records("stationary"):
        weights, steps = r["weights"], r["steps"]
        p = [Q(w, sum(weights)) for w in weights]
        values = [list(range(len(p)))]
        for keep, label in ((r["top"], "mass"), (range(len(p)-r["budget"], len(p)), "window_mass")):
            yield batch([p] * steps, values, keep, scores=list(map(Q, r["scores"])),
                        mass=Q(r[label]) / steps)

    for r in records("moving"):
        b = r["budget"]
        for t, victim in enumerate(r["victims"], b):
            # Previously evicted positions cannot be the victim again. They
            # have zero attention on future rows, so live normalization agrees.
            history = [[Q(x, sum(row)) for x in row] + [Q(0)] * (t + 1 - len(row))
                       for row in r["rows"][:t + 1]]
            values = [[1] * b + [-1] * (t + 1 - b)]
            for keep, label in ((range(b), "greedy_mass"), (range(t + 1 - b, t + 1), "window_mass")):
                yield batch(history, values, keep, range(b, t), victim=victim,
                            mass=Q(r[label][t - b]))

    for r in records("needle"):
        n = r["budget"] + 1
        prefix = [[Q(x, sum(row)) for x in row] + [Q(0)] * (n - len(row))
                  for row in r["rows"][:n]]
        last = [Q(x, r["q"]) for x in r["rows"][-1]]
        for pin, key in (([], ""), ([1], "pinned_")):
            victim = r[key + "victims"][0]
            yield batch(prefix, [r["values"][:n]], set(range(n)) - {victim},
                        pin, victim=victim)
            yield batch([last], [r["values"]], r["final_" + key + "keep"], pin,
                        shift=[-Q(r[key + "error"])])

    for r in records("rounding"):
        # Collapse repeated rows by taking the exact time average. Ranking is invariant.
        steps = sum(count for count, _ in r["runs"])
        avg = [Q(x) / steps for x in r["exact"]]
        yield batch([avg], [[1, -1, 1, -1]], [0, 2, 3], victim=r["victim"])


def wire(numbers):
    return (" ".join(map(str, numbers)) + "\n").encode("ascii")


def corruptions(sample):
    n, steps, dims = sample[:3]
    first_weight = 3 + 2*n
    first_value = first_weight + steps*n
    first_claim = first_value + dims*n
    # Each claimed scalar, every score lane and every residual coordinate.
    fields = ["score"] * n + ["victim", "kept", "evicted"] + ["residual"] * dims
    for pos, field in enumerate(fields, first_claim):
        changed = sample.copy()
        changed[pos] ^= 1
        yield b"1\n" + wire(changed), f"record 1 claimed {field}"
    invalid = "invalid input at record 1"
    for pos, value in (
        (0, 0), (0, 258), (1, -1), (1, 65), (2, 0), (2, 9),
        (3, 2), (3+n, -1), (first_weight, -1), (first_weight, 1_000_001),
        (first_weight, 1_000_000), (first_weight, sample[first_weight] + 1),
        (first_value, -4097),
        (first_value, 4097), (first_value, -(1 << 63)), (first_value, 1 << 63),
        (first_value, -(1 << 63) - 1), (first_value, "0.0"),
    ):
        changed = sample.copy()
        changed[pos] = value
        yield b"1\n" + wire(changed), invalid
    for pos, fill in ((3, 1), (3+n, 0), (first_weight, 0)):
        changed = sample.copy()
        changed[pos:pos+n] = [fill] * n
        yield b"1\n" + wire(changed), invalid
    yield b"1\n" + wire(sample[:-1]), invalid
    yield b"1\n" + wire(sample) + b"0", "trailing input"
    yield b"2\n" + wire(sample), "invalid input at record 2"
    for header in (b"", b"0", b"513", b"-"):
        yield header, "record count"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verifier", type=Path)
    engine = parser.parse_args().verifier.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cases.txt"
        command = [str(engine), "--verify", str(path)]
        cases = list(examples())
        sample = batch([[Q(i, 45) for i in range(1, 10)],
                        [Q(i, 45) for i in range(9, 0, -1)]],
                       [[4096, -4096, 0] * 3, list(range(-4, 5))],
                       [0, 1, 2, 4, 6, 7], [0, 1, 2])
        cases.append(sample)
        path.write_bytes(wire([len(cases)]) + b"".join(map(wire, cases)))
        subprocess.run(command, check=True)
        for count, (invalid, reason) in enumerate(corruptions(sample), 1):
            path.write_bytes(invalid)
            result = subprocess.run(command, capture_output=True)
            expected = f"REJECT {reason}\n".encode("ascii")
            if result.returncode != 1 or result.stderr != expected or result.stdout:
                raise RuntimeError(f"bad response to corruption {count}: {result}")
        print(f"native_stream_corruptions_rejected={count}")


if __name__ == "__main__":
    main()
