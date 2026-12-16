"""Map serialized bandwidth and compute costs to the published depth curves."""

import json
from fractions import Fraction as F
from pathlib import Path


def latency(byte_count, operations):
    # Synthetic machine with 4 bytes and 8 arithmetic operations per time unit.
    return max(F(byte_count, 4), F(operations, 8))


def main():
    path = Path(__file__).resolve().parents[1] / "data" / "depth.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    # Each triple is the work of the base pass, one head and one KV extension.
    examples = [
        ("bandwidth", (80, 48), (4, 4), (2, 8), 6, F(61741, 25000)),
        ("compute", (40, 160), (4, 24), (4, 4), 4, F(2101, 1125)),
    ]
    for name, base, head, kv, best, maximum in examples:
        t0, th, tv = latency(*base), latency(*head), latency(*kv)
        curve = [row for row in rows if F(row["alpha"]) == F(4, 5)
                 and F(row["head"]) == th / t0 and F(row["kv"]) == tv / t0]
        if len(curve) != 13:
            raise ValueError("missing depth curve")
        speeds = []
        for k, row in enumerate(curve):
            elapsed = t0 + k * (th + tv)
            tokens = sum(F(4, 5)**i for i in range(k + 1))
            speed = (tokens / elapsed) / (1 / t0)
            if row["k"] != k or F(row["speed"]) != speed or row["best"] != best:
                raise ValueError("throughput mismatch")
            speeds.append(speed)
        if max(speeds) != maximum or speeds.index(maximum) != best:
            raise ValueError("crossover mismatch")
        print(f"base_limit={name} alpha=4/5 overhead={(th + tv) / t0} "
              f"best={best} speed={maximum} next={speeds[best + 1]}")


if __name__ == "__main__":
    main()
