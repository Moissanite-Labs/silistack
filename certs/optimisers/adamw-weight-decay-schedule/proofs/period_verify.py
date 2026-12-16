"""Check bounds by squaring, and finite traces by summing a geometric series."""
import json
import sys
from fractions import Fraction
from pathlib import Path

SCALE = 10**6
COLUMNS = set("""
    C k schedule corrected beta2 mean_slope limiting_regret spike_ceil
    tail_floor adam_gain ams_drop ams_rebound move_floor projected_end
""".split())


def require(ok, what):
    if not ok:
        raise ValueError(what)


def check_floor(x, num, den):
    """Validate a floor witness for SCALE * sqrt(num/den) and return its ceiling."""
    require(type(x) is int and x >= 0 and den > 0, "invalid lower bound")
    target = num * SCALE**2
    left = den * x**2
    require(left <= target < den * (x + 1)**2, "incorrect lower bound")
    return x + int(left < target)


def check_ceiling(x, num, den):
    require(type(x) is int and x > 0 and den > 0, "invalid upper bound")
    require(den * (x - 1)**2 < num * SCALE**2 <= den * x**2, "incorrect upper bound")


def check_bounds(row):
    c, k = row["C"], row["k"]
    q = 1 + c*c
    require(row["beta2"] == str(Fraction(1, q)), "EMA parameter")
    slope = Fraction(c - (k - 1), k)
    require(slope > 0 and row["mean_slope"] == str(slope), "minimizer")
    require(row["limiting_regret"] == [str(2 * slope), "0"], "regret limits")

    # For t >= 1, (t+4)/q^t < 1 by induction. Thus eta_t^2 d_t decreases.
    require(q > 5 and 6 < 5*q, "bias correction monotonicity")
    d = q - int(row["corrected"])  # q times the floor of the bias multiplier
    cost, tail = row["spike_ceil"], row["tail_floor"]
    check_ceiling(cost, q, q - 1)
    require(type(tail) is list and len(tail) == k - 1, "period length")
    for j, gain in enumerate(tail, 1):
        # v_(s+j) <= 1 + (C^2-1)/q^j at every spike s.
        a, b = (1, 1 + j) if row["schedule"] == "root" else (16, (4 + j)**2)
        check_floor(gain, a * d * q**(j - 1), b * (q**j + c*c - 1))
    require(c * tail[0] > cost, "Adam effective step must rebound")
    net = row["adam_gain"]
    require(type(net) is int and net == sum(tail) - cost and net > 0, "Adam drift")

    drop = row["ams_drop"]
    check_floor(drop, (c - k + 1)**2 * d, c*c*q)
    require(drop > 0, "AMSGrad drift")
    check_ceiling(row["ams_rebound"], (k - 1)**2 * q, (q - 1) * c*c)


def check_trace(row):
    """Use the closed form for q^t v_t to check both moves at each time."""
    c, k = row["C"], row["k"]
    q = c**2 + 1
    moves = row["move_floor"]
    require(type(moves) is list and len(moves) == 32*k, "trace length")
    lower, upper = [0, 0], [0, 0]
    power = 1
    peak = 0
    prev_num, prev_den = 1, 0
    for t, pair in enumerate(moves, 1):
        require(type(pair) is list and len(pair) == 2, "trace shape")
        j = (t - 1) % k
        if j == 0:
            drift = [0, 0]
            spikes = (q**(t + k - 1) - 1) // (q**k - 1)
        power *= q
        raw = power - 1 + (c*c - 1) * (q - 1) * spikes
        peak = max(q * peak, raw)
        rate_den = 4*t if row["schedule"] == "root" else (t + 3)**2
        num = power - int(row["corrected"])
        require(num * prev_den < prev_num * rate_den * peak, "AMSGrad step increased")
        prev_num, prev_den = num, rate_den * peak
        for i, v in enumerate((raw, peak)):
            low = pair[i]
            high = check_floor(low, num * (1 if j else c*c), rate_den * v)
            if i == 0:
                drift[0] += low if j else -high
            else:
                drift[1] += high if j else -low
            lower[i] += low if j else -high
            upper[i] += high if j else -low
            lower[i] = min(SCALE, max(lower[i], -SCALE))
            upper[i] = min(SCALE, max(upper[i], -SCALE))
        if j == k - 1:
            require(drift[0] > 0 > drift[1], "trace drift")
    end = row["projected_end"]
    require(end == [[lower[0], upper[0]], [lower[1], upper[1]]] and
            all(type(x) is int for bounds in end for x in bounds), "projection")
    require(lower[0] > 0 > upper[1], "endpoint signs")


def check_row(row):
    require(type(row) is dict and row.keys() == COLUMNS, "schema")
    require(type(row["C"]) is int and row["C"] in {16, 64, 256}, "spike")
    require(type(row["k"]) is int and row["k"] in {3, 5, 9}, "period")
    require(type(row["corrected"]) is bool, "correction switch")
    require(row["schedule"] in ("harmonic", "root"), "schedule")
    check_bounds(row)
    check_trace(row)


def mutations(row):
    for field in COLUMNS:
        bad = row.copy()
        del bad[field]
        yield bad
    for key in ("spike_ceil", "adam_gain", "ams_drop", "ams_rebound"):
        yield {**row, key: row[key] + 1}
    yield {**row, "C": 1}
    yield {**row, "k": 2}
    yield {**row, "beta2": "1"}
    yield {**row, "mean_slope": "0"}
    yield {**row, "limiting_regret": ["0", "0"]}
    yield {**row, "schedule": "harmonic" if row["schedule"] == "root" else "root"}
    yield {**row, "corrected": not row["corrected"]}
    yield {**row, "tail_floor": row["tail_floor"][::-1]}
    yield {**row, "move_floor": row["move_floor"][:-1]}
    for i in (0, 1):
        moves = [p[:] for p in row["move_floor"]]
        moves[-1][i] += 1
        yield {**row, "move_floor": moves}
    yield {**row, "projected_end": row["projected_end"][::-1]}


def verify(path):
    previous = None
    gains, drops = [], []
    steps = killed = 0
    for line in path.read_bytes().splitlines(keepends=True):
        row = json.loads(line)
        encoded = json.dumps(row, separators=(",", ":"), sort_keys=True).encode("ascii")
        require(line == encoded + b"\n", "noncanonical JSON")
        check_row(row)
        key = row["C"], row["k"], row["schedule"], row["corrected"]
        require(previous is None or previous < key, "duplicate or unordered case")
        previous = key
        gains.append(row["adam_gain"])
        drops.append(row["ams_drop"])
        steps += len(row["move_floor"])
        for bad in mutations(row):
            try:
                check_row(bad)
            except ValueError:
                killed += 1
            else:
                raise ValueError("mutation accepted")
    require(len(gains) == 3 * 3 * 2 * 2, "incomplete period coverage")
    require(min(gains) == 73164 and min(drops) == 499026, "global drift bounds")
    print(f"period cases={len(gains)} paired_steps={steps} mutations={killed}")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("usage: period_verify.py [file]")
    default = Path(__file__).resolve().parents[1] / "data" / "period.jsonl"
    verify(Path(sys.argv[1]) if len(sys.argv) == 2 else default)
