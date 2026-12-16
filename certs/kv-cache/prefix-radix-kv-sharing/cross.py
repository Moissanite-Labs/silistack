"""Independent expected outputs for the native verifier's line protocol."""

import itertools
import math
import subprocess
from functools import lru_cache


def records():
    # Mismatches on either side of vector and block boundaries, including
    # high-bit-only mismatches and unequal lengths in both directions.
    for bits in (32, 64):
        top = 1 << (bits - 1)
        for width in (1, 4, 8, 16, 32):
            for p in (*range(34), 63, 64, 65, 127, 128, 255, 511):
                common = [(2 * top - 1) ^ i for i in range(p)]
                yield dict(kind=str(bits), width=width,
                           x=common + [top], y=common + [0])
            for n, m in ((0, 0), (0, 31), (32, 0), (16, 17), (512, 512), (33, 4)):
                yield dict(kind=str(bits), width=width, x=[top] * n, y=[top] * m)
    for n in range(1, 33):
        x = [(i * i + 71 * i) % 129 - 64 for i in range(n)]
        yield dict(kind="kv", x=x)
        yield dict(kind="kv", x=x[:n // 2] + [64] * (n - n // 2))
    for capacity in range(1, 4):
        paths = [list(path) for n in range(1, capacity + 1)
                 for path in itertools.product((0, 1), repeat=n)]
        for batch in itertools.product(paths, repeat=3):
            yield dict(kind="lru", capacity=capacity, paths=list(batch))
    for capacity in (4, 7, 8, 13, 16, 31, 32):
        a = [0] * capacity
        b = [255] * capacity
        for paths in ([a, b] * 16, [a] * 16 + [b] * 16,
                      [[i % 3] * (i % capacity) + [i % 8] for i in range(64)]):
            yield dict(kind="lru", capacity=capacity, paths=paths)


def most_recent(capacity, paths):
    """Keep the C most recent prefixes, putting ancestors first on ties."""
    recent = []
    result = []
    for path in paths:
        chain = [path[:i + 1] for i in range(len(path))]
        hits = sum(key in recent for key in chain)
        recent = (chain + [key for key in recent if key not in chain])[:capacity]
        result.extend((hits, len(recent)))
    return result


@lru_cache(maxsize=None)
def entry(layer, offset):
    """Entry i,j of (I+3U)^layer for offset i-j and U_ij = [j<=i]."""
    return int(offset == 0) + sum(
        math.comb(layer, p) * 3**p * math.comb(offset + p - 1, p - 1)
        for p in range(1, layer + 1)
    )


def closed_form(tokens):
    # v = 3h-1 makes the affine prefill update linear in v.
    v = [3 * x - 1 for x in tokens]
    states = [[sum(entry(layer, i - j) * v[j] for j in range(i + 1))
               for i in range(len(v))] for layer in range(4)]
    triples = []
    for before, after in zip(states, states[1:]):
        for i, (a, b) in enumerate(zip(before, after)):
            if (a + 1) % 3 or (b + 1) % 3:
                raise ValueError("nonintegral hidden state")
            triples.extend((2 * ((a + 1) // 3) + i, a, (b + 1) // 3))
    return triples


def protocol(case):
    kind = case["kind"]
    if kind == "kv":
        x = case["x"]
        return [kind, len(x), *x], closed_form(x)
    if kind == "lru":
        paths = case["paths"]
        c = case["capacity"]
        wire = [kind, c, len(paths)]
        for path in paths:
            wire.extend([len(path), *path])
        return wire, most_recent(c, paths)
    if kind in ("32", "64"):
        x, y, b = case["x"], case["y"], case["width"]
        prefix = len(list(itertools.takewhile(lambda pair: pair[0] == pair[1], zip(x, y))))
        return [kind, b, len(x), len(y), *x, *y], [prefix, prefix - prefix % b]
    raise ValueError("unknown operation")


def line(values):
    return " ".join(map(str, values)) + "\n"


def compare(actual, expected):
    if actual != expected:
        pairs = itertools.zip_longest(actual.splitlines(True), expected.splitlines(True))
        row = next(i for i, (a, b) in enumerate(pairs, 1) if a != b)
        raise ValueError(f"native mismatch on line {row}")


def run(binary, cases):
    commands = []
    answers = []
    for case in cases:
        request, result = protocol(case)
        commands.append(line(request))
        answers.append(line(result))
    output = subprocess.run([binary, "--cross"], text=True, check=True,
                            input="".join(commands), stdout=subprocess.PIPE)
    compare(output.stdout, "".join(answers))
    return sum(item.count(" ") + 1 for item in answers)


def invalid_inputs(binary):
    cases = (
        "32 3 0 0", "64 4 1 0 18446744073709551616", "32 4 0 1 4294967296",
        "32 16 513 0", "64 32 0 0 1", "kv 0", "kv 2 0", "kv 1 -65",
        "kv 1 65", "lru 33 1 1 1", "lru 1 1 2 0 1", "lru 1 1 1 256",
        "lru 1 65", "missing", "kv 1 0" + " " * 32768,
    )
    for case in cases:
        result = subprocess.run([binary, "--cross"], input=case + "\n",
                                text=True, capture_output=True)
        if result.returncode != 1 or result.stderr != (
                "invalid cross-check input or inconsistent native results\n"):
            raise RuntimeError(f"unexpected parser result for {case[:40]!r} {result.stderr}")
    return len(cases)


def mutations():
    changed = ["0 0\n", "2 1\n", "2 0", "2 0\n2 0\n", ""]
    for bad in changed:
        try:
            compare(bad, "2 0\n")
        except ValueError:
            continue
        raise RuntimeError("surviving output mutation")
    return len(changed)
