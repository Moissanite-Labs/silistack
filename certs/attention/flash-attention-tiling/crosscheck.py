"""Drive the native executable with wide signed products and independent oracles."""

import subprocess
from fractions import Fraction
from itertools import chain, product


def records():
    # Leave eight lanes to vary by key, giving an attainable score span of 32.
    # The remaining terms give a large signed offset common to all keys.
    for n, d, width in ((1, 1, 1), (5, 3, 4), (9, 7, 7), (10, 8, 8),
                        (11, 9, 9), (13, 15, 16), (15, 16, 15), (17, 17, 17),
                        (18, 32, 33), (19, 33, 32), (3, 256, 256)):
        big = 1 << 20
        q, k, v = [], [], []
        for i in range(n):
            q.append([(-1 if i != n - 1 and (i + t) % 3 == 0 else 1)
                      if t < 8 else (-1)**i * (big - i)
                      for t in range(d)])
            endpoints = -2 if i == 0 else 2
            k.append([(endpoints if i in (0, n - 1) else (i * t + 2 * i + t) % 5 - 2)
                      if t < 8 else big - t + 8 for t in range(d)])
            v.append([(-1)**(i + h) * (65536 - (37 * i + 123 * h) % 65537)
                      for h in range(width)])
        yield dict(q=q, k=k, v=v)


def oracle(case, causal):
    q, k, v = case["q"], case["k"], case["v"]
    result = []
    for i, query in enumerate(q):
        count = i + 1 if causal else len(k)
        scores = [sum(x * y for x, y in zip(query, key, strict=True))
                  for key in k[:count]]
        maximum = max(scores)
        weights = [Fraction(2) ** (s - maximum) for s in scores]
        moments = [sum(w * x for w, x in zip(weights, column, strict=True))
                   for column in zip(*v[:count], strict=True)]
        scaled = [x * 2**32 for x in (sum(weights), *moments)]
        if any(x.denominator != 1 for x in scaled):
            raise ValueError("non-integral scaled state")
        result.append([maximum, *map(int, scaled), *scores])
    return result


def compare(lines, expected):
    for number, (line, row) in enumerate(zip(lines, expected, strict=True), 1):
        if list(map(int, line.split())) != row:
            raise ValueError(f"native row {number} differs from exact Python reference")


def verify(rows, binary):
    requests, expected = [], []
    for case in rows:
        q, k, v = case["q"], case["k"], case["v"]
        body = " ".join(map(str, chain.from_iterable(q + k + v)))
        for causal in (0, 1):
            reference = oracle(case, causal)
            for br, bc in product((1, 3, 8), (1, 2, 3, 4, 8, 13, 32)):
                header = f"{len(q)} {len(q[0])} {len(v[0])} {br} {bc} {causal}"
                requests.append(f"{header}\n{body}\n")
                expected.extend(reference)
    run = subprocess.run([binary, "--stream"], input="".join(requests), text=True,
                         stdout=subprocess.PIPE, check=True)
    compare(run.stdout.splitlines(), expected)
    return dict(requests=len(requests), rows=len(expected), integers=sum(map(len, expected)))


def self_test(binary):
    single = "1 1 1 1 1 0 1 1 1"
    faults = [
        ("", "empty input"),
        (single[:-1], "truncated input"),
        ("1" * 80, "overlong input token"),
        ("1x", "invalid input"),
        ("0 1 1 1 1 0", "input outside bounds"),
        ("1 1 1 1 1 2 1 1 1", "input outside bounds"),
        ("1 1 1 1 1 0 1048577 0 0", "input outside bounds"),
        ("1 1 1 1 1 0 0 0 -65537", "input outside bounds"),
        ("2 1 1 1 1 0 1 1 0 33 1 1", "active score span exceeds 32"),
    ]
    for data, message in faults:
        run = subprocess.run([binary, "--stream"], input=data, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if run.returncode <= 0 or run.stdout or run.stderr.strip() != message:
            raise ValueError(f"invalid native request accepted or crashed: {data}")
    expected = [[1, 2**32, 2**32, 1]]
    good = "1 4294967296 4294967296 1"
    compare([good], expected)
    corrupt = [[], [good] * 2, [good + " 1"]]
    for i in range(4):
        bad = good.split()
        bad[i] = str(int(bad[i]) ^ 1)
        corrupt.append([" ".join(bad)])
    for lines in corrupt:
        try:
            compare(lines, expected)
        except ValueError:
            continue
        raise ValueError("undetected corruption of native output")
    return len(faults) + len(corrupt)
