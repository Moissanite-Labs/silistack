"""Check the rational witnesses independently of their construction."""

from fractions import Fraction as F
import json


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def unique(pairs):
    record = dict(pairs)
    require(len(record) == len(pairs), "duplicate key")
    return record


def match(record, nested=(), **fields):
    """Distinguish booleans from integers and enforce reduced rational strings."""
    require(type(record) is dict and record.keys() == set(fields).union(nested), "field set")
    for key, expected in fields.items():
        actual = json.dumps(record[key], sort_keys=True)
        require(actual == json.dumps(expected, sort_keys=True, default=str), key)


def norm(v):
    return sum(x * x for x in v)


def properness(data):
    p = (F(1, 4), F(1, 4), F(1, 2))
    q = (F(1, 2), F(1, 3), F(1, 6))
    risk = 1 + norm(p) - 2 * sum(a * b for a, b in zip(p, q))
    best = 1 - norm(q)
    gap = norm(a - b for a, b in zip(p, q))
    require(risk - best == gap > 0, "Brier regret")

    # The likelihood ratio of a sample with counts 3, 2 and 1.
    def likelihood(v):
        return v[0] ** 3 * v[1] ** 2 * v[2]

    ratio = likelihood(q) / likelihood(p)
    require(ratio > 1, "log regret")
    match(data, p=p, q=q, risk_p=risk, risk_q=best, squared_distance=gap,
          log_scale=6, exp_log_regret=ratio)


def bucket(p):
    return sum(p >= F(k, 4) for k in range(1, 4))


def paired_ece(p, u, a, b):
    """Two equally frequent groups can cancel opposite errors in one bin."""
    x, y = p - a, u - b
    error = (abs(x) + abs(y)) / 2
    if bucket(p) == bucket(u) and x * y < 0:
        error -= min(abs(x), abs(y))
    return error


def murphy(data):
    match(data, ("base", "calibrated", "sharper"), bins=4, hits=[5, 7], trials=[8, 8])
    a, b = F(5, 8), F(7, 8)
    mean, radius = (a + b) / 2, (b - a) / 2
    unc = 2 * mean * (1 - mean)
    best = a * (1 - a) + b * (1 - b)
    for name, spread in (("base", F(0)), ("calibrated", radius), ("sharper", F(3, 16))):
        p, u = mean - spread, mean + spread
        regret = (p - a) ** 2 + (u - b) ** 2
        rel = regret if p != u else F(0)
        res = 2 * radius ** 2 if p != u else F(0)
        require(best + regret == rel - res + unc, "Murphy decomposition")
        extra = {}
        if name == "sharper":
            bound = 2 * (spread - radius) ** 2
            require(spread > radius and rel == bound > 0, "sharpness bound")
            extra["min_rel"] = bound
        match(data[name], p=(p, u), brier=best + regret, rel=rel, res=res,
              sharpness=2 * spread ** 2, unc=unc, ece=paired_ece(p, u, a, b), **extra)
    require(paired_ece(mean, mean, a, b) == paired_ece(a, b, a, b) == 0
            and unc > best, "base rate obstruction")


def boundary(edge, single):
    p, centre, h = F(5, 8), F(3, 4), F(1, 20_000_000)
    match(edge, ("before", "after"), bins=4, fixed=p, delta=2 * h)
    errors = []
    for name, u in (("before", centre - h), ("after", centre + h)):
        errors.append(paired_ece(p, u, 0, 1))
        match(edge[name], bin=bucket(u), p=u, ece=errors[-1], brier=p * p + (1 - u) ** 2)
    require(errors[1] - errors[0] == F(1, 4), "edge discontinuity")

    # Decode the proposed normal word and prove strict inclusion in its
    # rounding interval. The spacing on either side of 3/4 is 2^-24.
    word = single["word"]
    require(type(word) is int and word >> 23 == 126, "binary32 exponent")
    rounded = F(2**23 + word % 2**23, 2**24)
    exact = centre - F(1, 2**26)
    require(abs(exact - rounded) < F(1, 2**25) and bucket(exact) < bucket(rounded),
            "binary32 rounding interval")
    match(single, p=exact, bins=4, word=word, rounded=rounded,
          bin=bucket(exact), rounded_bin=bucket(rounded))


def smoothing(data):
    p = (F(1, 2), F(1, 4), F(1, 4))
    eps, accuracy = F(3, 5), F(4, 5)
    off = eps / 3
    t = (1 - 2 * off, off, off)
    require(sum(t) == 1 and 0 < t[0] < accuracy < 1, "calibration inversion")
    hard = 1 + norm(p) - 2 * p[0]
    displacement = 6 * off ** 2
    # Expand the change in squared loss about the hard target.
    shift = displacement - 6 * off * (1 - p[0])
    require(hard + shift == norm(a - b for a, b in zip(t, p)), "target shift")
    best = 1 - norm(t)
    average = 1 + norm(p) - 2 * sum(a * b for a, b in zip(t, p))
    require(average == best + hard + shift, "randomised target loss")
    floor = 1 / (t[0] ** 3 * t[1] * t[2])
    cross = 1 / (p[0] ** 3 * p[1] * p[2])
    require(1 < floor < cross, "entropy floor")
    match(data, forecast=p, target=t, epsilon=eps, accuracy=accuracy,
          hard_brier=hard, shift=shift, soft_brier=hard + shift, optimum_shift=displacement,
          expected_brier=average, brier_floor=best,
          signed_gaps=[1 - accuracy, t[0] - accuracy], log_scale=5,
          exp_entropy=floor, exp_cross_entropy=cross)


def probability(value):
    require(type(value) is str and 0 < len(value) < 32
            and all(c in "0123456789/" for c in value), "probability format")
    p = F(value)
    require(0 < p < 1, "interior probability")
    return p


def temperature(data):
    weights = [3, 1, 1]
    match(data, ("rows", "split"), weights=weights, power=4, bins=4, hits=3, trials=5)
    previous = F(1)
    for row, t in zip(data["rows"], (1, 2, 4), strict=True):
        p = [probability(s) for s in row["p"]]
        require(len(p) == 3 and sum(p) == 1, "temperature simplex")
        # Undo the temperature on the odds, avoiding logarithms.
        require((p[0] / p[1]) ** t == weights[0] ** 4 and p[1] == p[2], "odds")
        order = sorted(range(3), key=lambda i: -p[i])
        require(order == [0, 1, 2], "stable rank")
        error = p[0] - F(3, 5)
        require(0 <= error < previous, "overconfident ECE")
        match(row, T=t, order=order, p=p, ece=error)
        previous = error

    split = data["split"]
    match(split, ("rows",), weights=[[2, 1], [4, 1]], power=2, correct=[1, 0])
    errors = []
    for row, t in zip(split["rows"], (1, 2), strict=True):
        p, u = map(probability, row["confidence"])
        require((p / (1 - p)) ** t == 2**2 and (u / (1 - u)) ** t == 4**2, "split odds")
        require((bucket(p) == bucket(u)) == (t == 1), "bin split")
        errors.append(paired_ece(p, u, 1, 0))
        match(row, T=t, confidence=(p, u), ece=errors[-1])
    require(errors[1] > errors[0], "ECE increase")


def mixup(data):
    points = [(-1, 1), (1, 1), (1, -1), (-1, -1), (0, 1)]
    classes = [0, 1, 0, 1, 2]
    matrix, bias = [(-1, 1), (1, 1), (0, -2)], [1, 1, -1]
    match(data, ("rows",), points=points, classes=classes, matrix=matrix, bias=bias)

    def scores(x, y):
        return [a * x + b * y + c for (a, b), c in zip(matrix, bias)]

    left, right = scores(*points[0]), scores(*points[1])
    for row, k in zip(data["rows"], range(5), strict=True):
        weight = F(k, 4)
        mixed = (1 - 2 * weight, F(1))
        label = (weight, 1 - weight, F(0))
        length = F(1, 2) + 2 * (weight - F(1, 2)) ** 2
        require(norm(label) == length <= 1, "label contraction")
        logits = [b + weight * (a - b) for a, b in zip(left, right)]
        require(scores(*mixed) == logits, "affine interpolation")
        if k == 2:
            require(mixed == points[4] and label[classes[4]] == 0, "intrusion")
        match(row, label=label, norm2=length, point=mixed, scores=logits, **{"lambda": weight})


def check(text):
    data = json.loads(text, object_pairs_hook=unique)
    match(data, ("properness", "murphy", "single_trial", "edge", "binary32",
                 "smoothing", "temperature", "mixup"))
    rate = F(3, 4)
    match(data["single_trial"], rate=rate, honest=2 * rate * (1 - rate), certain=1 - rate)
    properness(data["properness"])
    murphy(data["murphy"])
    boundary(data["edge"], data["binary32"])
    smoothing(data["smoothing"])
    temperature(data["temperature"])
    mixup(data["mixup"])


if __name__ == "__main__":
    try:
        with open("certs/proofs.json", encoding="utf-8") as source:
            check(source.read())
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError, RecursionError) as exc:
        raise SystemExit(f"invalid certificate ({exc})") from None
    print("verified rational proofs")
