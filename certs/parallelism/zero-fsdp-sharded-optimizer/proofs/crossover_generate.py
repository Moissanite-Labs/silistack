"""Construct exact per-rank accumulation, residency and timing certificates."""

from fractions import Fraction as F
import json


def ratio(x):
    return [x.numerator, x.denominator]


def ceil_ratio(x):
    return -(-x.numerator // x.denominator)


P, N, S = 1 << 20, 8, 96
LIMIT, BW = 5 << 20, 7 << 30
U = F(2 * P * (N - 1), N)
PROFILES = {"ordinary": (64 << 10, F(7, 4096)), "checkpoint": (16 << 10, F(9, 4096))}

# (slope, intercept) of the leg count and bytes reserved during accumulation.
# A retained full tensor replaces its resident shard, so its premium is U.
M3 = F(16 * P, N)
M2 = 2 * P + F(14 * P, N)
POLICIES = {
    "stage2_deferred": (0, 2, M2 + U),
    "stage3_naive": (3, 0, M3),
    "stage3_deferred": (2, 1, M3 + U),
    "stage3_pinned": (1, 1, M3 + U),
    "stage3_pinned_deferred": (0, 2, M3 + 2 * U),
}


def accumulation():
    return {name: {"legs": [a, b], "first": a + b, "increment": a,
                   "bytes_at_five": ratio((5 * a + b) * U)}
            for name, (a, b, _) in POLICIES.items()}


def crossover(compute):
    # Equality at the rational boundary is still hideable in this ideal model.
    result = {"seconds": ratio(compute)}
    for name, offset in (("total", 0), ("excess", 2)):
        boundary = F(F(compute * BW, U) + offset, 3)
        first = boundary.numerator // boundary.denominator + 1
        result[name] = {"boundary": ratio(boundary), "first_strict": first,
                        "attainable": int(first <= S)}
    return result


def wall(saved, compute):
    policies = {}
    for name, (a, b, resident) in POLICIES.items():
        capacity = max(0, (LIMIT - resident) // saved)
        first = ceil_ratio(F(S, capacity)) if capacity else None
        budget = F(compute * BW, U) - b
        last = min(S, budget // a) if a else (S if budget >= 0 else 0)
        policies[name] = {"reserved_bytes": ratio(resident), "capacity": capacity,
                          "first_fit": first,
                          "joint": [first, last] if first and first <= last else []}
    return {"bytes_per_sample": saved, "policies": policies}


def roofline(length, width, startup=F(0)):
    rate, bandwidth = 12 * 10**12, 10**10
    transfer = startup + F(2 * width**2, bandwidth)
    per_sample = F(6 * length * width**2, rate)
    threshold = F(transfer, per_sample)
    return {"length": length, "width": width, "ops_per_second": rate,
            "bytes_per_second": bandwidth, "startup": ratio(startup),
            "boundary": ratio(threshold), "minimum": ceil_ratio(threshold)}


def build():
    times = {name: crossover(c) for name, (_, c) in PROFILES.items()}
    times.update(short=crossover(F(1, 8192)), long=crossover(F(1, 8)))
    saved, _ = PROFILES["ordinary"]
    pinned = POLICIES["stage3_pinned_deferred"][2]
    per_microbatch = F(4, 4096)
    return {
        "profile": {"parameters": P, "ranks": N, "samples": S, "budget": LIMIT,
                    "bytes_per_second": BW, "leg_bytes": ratio(U)},
        "theorems": {
            "accumulation_legs": accumulation(),
            "bandwidth_crossover": times,
            "activation_wall": {key: wall(*pair) for key, pair in PROFILES.items()},
            "roofline": [roofline(100, 4096), roofline(99, 4096),
                         roofline(512, 2048), roofline(100, 4096, F(1, 10**6))],
        },
        "counterexamples": {
            "fixed_microbatch": {"seconds_per_microbatch": ratio(per_microbatch),
                                 "traffic_to_compute": ratio(F(3 * U, BW * per_microbatch))},
            "retention_cost": {"naive_at_two": ratio(M3 + saved * (S // 2)),
                               "pinned_deferred_minimum": ratio(pinned + saved)},
        },
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
