"""Validate archived wall-clock rows and print per-shape median speedups."""

import csv
from fractions import Fraction as Q
from pathlib import Path

DIR = Path(__file__).resolve().parent / "evidence"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def trial(i):
    result = {}
    with (DIR / f"benchmark-{i}.tsv").open(newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = tuple(int(row[k]) for k in ("tokens", "experts", "k"))
            T, E, k = key
            require(key not in result, "duplicate shape")
            require(row["backend"] == "avx512f" and row["mismatches"] == "0", "backend")
            cap, dropped = int(row["capacity"]), int(row["dropped"])
            require(cap * E == T * k and 0 <= dropped <= T*k, "invalid dispatch")
            half_us, half_rate = Q(1, 2000), Q(1, 20000)
            a, b = (Q(row[name+"_us"]) for name in ("scalar", "selected"))
            for latency, name in ((a, "scalar"), (b, "selected")):
                rate = Q(row[name+"_mtok_s"])
                require(latency > half_us and rate > 0, "nonpositive sample")
                require(T/(latency+half_us)-half_rate <= rate <= T/(latency-half_us)+half_rate,
                        "throughput outside printed precision")
            ratio = Q(row["speedup"])
            require((a-half_us)/(b+half_us)-half_rate <= ratio <=
                    (a+half_us)/(b-half_us)+half_rate, "speedup outside printed precision")
            result[key] = (dropped, row)
    grid = {(2**i, E, k) for i in range(10, 15) for E in (64, 128) for k in (2, 8)}
    require(set(result) == grid, "incomplete grid")
    return result


def main():
    runs = [trial(i) for i in range(1, 4)]
    print("tokens\texperts\tk\ttrial\tscalar_us\tselected_us\tselected_mtok_s\tspeedup")
    for key in runs[0]:
        require(len({r[key][0] for r in runs}) == 1, "inconsistent drops")
        index = sorted(range(3), key=lambda i: Q(runs[i][key][1]["speedup"]))[1]
        row = runs[index][key][1]
        print(*key, index+1, row["scalar_us"], row["selected_us"],
              row["selected_mtok_s"], row["speedup"], sep="\t")


if __name__ == "__main__":
    main()
