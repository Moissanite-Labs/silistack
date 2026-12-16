"""Verify event recurrences, sign changes and every balanced partition of a step."""

from fractions import Fraction as F
import json
from pathlib import Path
import sys


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def invalid_number(_):
    raise ValueError("non-integer number")


def exact_leaves(obj):
    if type(obj) in (dict, list):
        for item in obj.values() if type(obj) is dict else obj:
            exact_leaves(item)
    else:
        require(type(obj) is int or obj is None, "expected integer or null")


def fields(obj, *names):
    require(type(obj) is dict and set(obj) == set(names), "incorrect fields")


def fraction(pair):
    require(type(pair) is list and len(pair) == 2, "missing rational")
    n, d = pair
    require(type(n) is int and type(d) is int and d > 0, "invalid rational")
    x = F(n, d)
    require([x.numerator, x.denominator] == pair, "unreduced fraction")
    return x


P, N, S = 1048576, 8, 96
BW, LIMIT = 7516192768, 5242880
U = 2 * P - F(2 * P, N)
TIMES = {"ordinary": F(7, 4096), "checkpoint": F(9, 4096),
         "short": F(1, 8192), "long": F(1, 8)}

# Stage, pin weights across all passes, defer gradient reduction.
SCHEDULES = {
    "stage2_deferred": (2, False, True),
    "stage3_naive": (3, False, False),
    "stage3_deferred": (3, False, True),
    "stage3_pinned": (3, True, False),
    "stage3_pinned_deferred": (3, True, True),
}


def events(policy, k):
    stage, pin, defer = SCHEDULES[policy]
    forward = 0 if stage == 2 else (1 if pin else k)
    backward = k if stage == 3 and not pin else 0
    reduce_scatter = 1 if defer else k
    reconstruct = int(stage == 2)
    return forward + backward + reduce_scatter + reconstruct


def check_legs(rows):
    fields(rows, *SCHEDULES)
    for name, row in rows.items():
        fields(row, "first", "increment", "legs", "bytes_at_five")
        slope, intercept = row["legs"]
        # A further microbatch adds both gathers iff the weights are resharded,
        # and one reduction iff gradients are synchronised on each pass.
        stage, pin, defer = SCHEDULES[name]
        delta = 2 * int(stage == 3 and not pin) + int(not defer)
        require(slope + intercept == row["first"] == events(name, 1), "base case")
        require(slope == row["increment"] == delta, "inductive step")
        sent = fraction(row["bytes_at_five"])
        require(N * sent == events(name, 5) * (N - 1) * 2 * P, "ring bytes")


def check_boundaries(rows):
    fields(rows, *TIMES)
    for key, c in TIMES.items():
        row = rows[key]
        fields(row, "seconds", "total", "excess")
        require(fraction(row["seconds"]) == c, "compute time")
        for kind in ("total", "excess"):
            case = row[kind]
            fields(case, "boundary", "first_strict", "attainable")
            r = fraction(case["boundary"])
            k = case["first_strict"]
            offset = events("stage2_deferred", 1) if kind == "excess" else 0
            # The time difference has positive slope 3U/BW. Check its unique
            # zero and bracket the first strict violation by consecutive integers.
            require(3 * U > 0 and (3 * r - offset) * U == c * BW, "crossover")
            require(k >= 1 and (3 * (k - 1) - offset) * U <= c * BW
                    < (3 * k - offset) * U, "strict threshold")
            require(case["attainable"] == int(k <= S), "batch constraint")


def reservation(name):
    stage, pin, defer = SCHEDULES[name]
    weights = 2 * P if pin or stage == 2 else F(2 * P, N)
    gradients = 2 * P if defer else F(2 * P, N)
    return weights + gradients + F(12 * P, N)


def peak(name, k, saved):
    size, remainder = divmod(S, k)
    return reservation(name) + (size + int(remainder > 0)) * saved


def check_wall(rows):
    fields(rows, "ordinary", "checkpoint")
    for profile, saved in (("ordinary", 65536), ("checkpoint", 16384)):
        row = rows[profile]
        fields(row, "bytes_per_sample", "policies")
        require(row["bytes_per_sample"] == saved, "activation cost")
        fields(row["policies"], *SCHEDULES)
        for name, case in row["policies"].items():
            fields(case, "reserved_bytes", "capacity", "first_fit", "joint")
            state = reservation(name)
            require(fraction(case["reserved_bytes"]) == state, "state reservation")
            m = case["capacity"]
            require(m >= 0 and (m == 0 or state + m * saved <= LIMIT)
                    and state + (m + 1) * saved > LIMIT, "sample bound")
            fits, joint = [], []
            for k in range(1, S + 1):
                feasible = peak(name, k, saved) <= LIMIT
                require(feasible == (k * m >= S), "packing equivalence")
                if feasible:
                    fits.append(k)
                    if events(name, k) * U <= TIMES[profile] * BW:
                        joint.append(k)
            require(case["first_fit"] == next(iter(fits), None), "first fit")
            require(case["joint"] == ([joint[0], joint[-1]] if joint else [])
                    and (not joint or joint == list(range(joint[0], joint[-1] + 1))),
                    "joint memory and communication interval")


def check_roofline(rows):
    inputs = [(100, 4096, 0), (99, 4096, 0), (512, 2048, 0), (100, 4096, 1)]
    require(type(rows) is list and len(rows) == len(inputs), "roofline coverage")
    for row, (length, width, micros) in zip(rows, inputs):
        fields(row, "length", "width", "ops_per_second", "bytes_per_second",
               "startup", "boundary", "minimum")
        rate, bw = row["ops_per_second"], row["bytes_per_second"]
        require((length, width, 12000000000000, 10000000000) ==
                (row["length"], row["width"], rate, bw), "roofline inputs")
        require(fraction(row["startup"]) * 10**6 == micros, "startup time")
        batch = row["minimum"]
        work = 6 * length * width**2 * bw * 10**6
        transfer = rate * (micros * bw + 2 * width**2 * 10**6)
        root = fraction(row["boundary"])
        require(work > 0 and work * root == transfer, "roofline equality")
        require(micros or 3 * length * bw * root == rate, "width cancellation")
        require(batch >= 1 and (batch - 1) * work < transfer <= batch * work,
                "smallest hideable batch")


def check_obstructions(rows):
    fields(rows, "fixed_microbatch", "retention_cost")
    fixed = rows["fixed_microbatch"]
    fields(fixed, "seconds_per_microbatch", "traffic_to_compute")
    t = fraction(fixed["seconds_per_microbatch"])
    q = fraction(fixed["traffic_to_compute"])
    # Multiplying both times by any positive K preserves the strict inequality.
    require(t == F(1, 1024) and q * t * BW == 3 * U and 0 < q < 1,
            "fixed microbatch has no forced crossover")
    held = rows["retention_cost"]
    fields(held, "naive_at_two", "pinned_deferred_minimum")
    name = "stage3_pinned_deferred"
    require(events(name, 2) < events("stage3_naive", 2), "communication saving")
    require(fraction(held["naive_at_two"]) == peak("stage3_naive", 2, 65536)
            <= LIMIT < peak(name, S, 65536) == fraction(held["pinned_deferred_minimum"]),
            "retention loses despite fewer collectives")


def check_document(data):
    exact_leaves(data)
    fields(data, "profile", "theorems", "counterexamples")
    require(data["profile"] == dict(parameters=P, ranks=N, samples=S, budget=LIMIT,
                                    bytes_per_second=BW, leg_bytes=[1835008, 1]),
            "fixed workload")
    rows = data["theorems"]
    fields(rows, "accumulation_legs", "bandwidth_crossover", "activation_wall", "roofline")
    check_legs(rows["accumulation_legs"])
    check_boundaries(rows["bandwidth_crossover"])
    check_wall(rows["activation_wall"])
    check_roofline(rows["roofline"])
    check_obstructions(data["counterexamples"])


def verify(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique,
                      parse_float=invalid_number, parse_constant=invalid_number)
    try:
        check_document(data)
    except (TypeError, ArithmeticError, IndexError, KeyError) as error:
        raise ValueError("malformed certificate") from error


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (ValueError, OSError, IndexError) as error:
        sys.exit(f"rejected: {error}")
    print("crossover: 4 theorems, 2 counterexamples")
