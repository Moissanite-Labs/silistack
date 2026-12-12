"""Produce rational period bounds and projected trajectories from the raw EMA."""
import json
from fractions import Fraction as Q
from itertools import product
from math import isqrt

UNIT = 1_000_000


def enclose(square):
    """Adjacent grid bounds for a nonnegative magnitude given its square."""
    scaled = square * UNIT**2
    lo = isqrt(scaled.numerator // scaled.denominator)
    return lo, lo + (lo**2 != scaled)


def rate_squared(t, schedule):
    if schedule == "harmonic":
        return Q(1, t + 3)**2
    return Q(1, 4 * t)


def prefix(c, k, schedule, beta, corrected):
    raw = peak = Q(0)
    positions = [[0, 0], [0, 0]]
    moves = []
    for t in range(1, 32 * k + 1):
        g = c if (t - 1) % k == 0 else -1
        raw = beta * raw + (1 - beta) * g**2
        peak = max(raw, peak)
        numerator = rate_squared(t, schedule) * g**2
        if corrected:
            numerator *= 1 - beta**t
        pair = []
        for index, moment in enumerate((raw, peak)):
            low, high = enclose(numerator / moment)
            pair.append(low)
            if g > 0:
                low, high = -high, -low
            a, b = positions[index]
            positions[index] = [max(-UNIT, min(UNIT, a + low)),
                                max(-UNIT, min(UNIT, b + high))]
        moves.append(pair)
    return moves, positions


def certificate(c, k, schedule, corrected):
    beta = Q(1, 1 + c**2)
    correction_floor = 1 - beta if corrected else Q(1)
    spike = enclose(1 / (1 - beta))[1]
    tail = []
    vmax = Q(c**2)
    for j in range(1, k):
        vmax = beta * vmax + (1 - beta)
        ratio = rate_squared(1 + j, schedule) / rate_squared(1, schedule)
        tail.append(enclose(correction_floor * ratio / vmax)[0])

    mass = c - k + 1
    drop = enclose(correction_floor * Q(mass, c)**2)[0]
    rebound = enclose(Q(k - 1, c)**2 / (1 - beta))[1]
    moves, end = prefix(c, k, schedule, beta, corrected)
    return {
        "C": c, "k": k, "schedule": schedule, "corrected": corrected,
        "beta2": str(beta), "mean_slope": str(Q(mass, k)),
        "limiting_regret": [str(Q(2 * mass, k)), "0"],
        "spike_ceil": spike, "tail_floor": tail,
        "adam_gain": sum(tail) - spike, "ams_drop": drop,
        "ams_rebound": rebound, "move_floor": moves, "projected_end": end,
    }


if __name__ == "__main__":
    for case in product((16, 64, 256), (3, 5, 9), ("harmonic", "root"), (False, True)):
        print(json.dumps(certificate(*case), sort_keys=True, separators=(",", ":")))
