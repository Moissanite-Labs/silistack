"""Check a full native batch against unbounded rational stopping laws."""

import subprocess
from fractions import Fraction as F
from pathlib import Path


def means(rates):
    # E for each depth by conditioning backward on the first trial.
    result = [F(1)]
    for end in range(1, 7):
        value = F(1)
        for a in reversed(rates[:end]):
            value = 1 + a * value
        result.append(value)
    return result


def oracle(inputs):
    if min(inputs) < 0 or max(inputs) > 16 or inputs[7] == 0:
        raise ValueError("out-of-domain native input")
    rates = [F(i, 16) for i in inputs]
    a, head, kv = rates[6:9]
    p, q = rates[9:13], rates[13:17]
    first, b, d = rates[17:]
    if sum(p) != 1 or sum(q) != 1:
        raise ValueError("native simplex")
    h = means(rates[:6])[-1]
    uniform = means([a] * 6)
    costs = [1 + k * (head + kv) for k in range(7)]
    speeds = [x / y for x, y in zip(uniform, costs)]
    margins = [(speeds[j+1] - speeds[j]) * costs[j] * costs[j+1] * 16 ** (j+2)
               for j in range(6)]
    gain = (h / costs[6] - 1) * costs[6] * 16**7
    distance = sum(abs(x - y) for x, y in zip(p, q)) / 2
    kept = [16 * y * min(1, x / y) if y else 0 for x, y in zip(p, q)]
    excess = [16 * x - mass for x, mass in zip(p, kept)]
    true = (1 - first) + 2 * first * (1 - b) + 3 * first * b
    independent = 1 + first + first * (first * b + (1 - first) * d)
    return [h * 16**6, uniform[-1] * 16**6, *margins, speeds.index(max(speeds)), gain,
            (1 - distance) * 16, distance * 16, (true - independent) * 16**3,
            *kept, *excess]


def main():
    binary = Path(__file__).resolve().parents[1] / "build" / "mtp"
    rows = subprocess.check_output([binary, "--dump"], text=True).splitlines()
    if len(rows) != 4099:
        raise ValueError("incomplete native batch")
    for n, line in enumerate(rows, 1):
        row = list(map(int, line.split()))
        if len(row) != 41:
            raise ValueError(f"wrong field count at native row {n}")
        expected = oracle(row[:20])
        if row[20:] != expected:
            raise ValueError(f"mismatch at native row {n}: {row[20:]} vs {expected}")
    print(f"differential rows={len(rows)} fields={len(rows) * 21} mismatches=0")


if __name__ == "__main__":
    main()
