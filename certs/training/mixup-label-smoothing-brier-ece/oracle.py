"""Compute the exact witnesses. All scores use the full probability vector."""

from fractions import Fraction as F
from math import isqrt
import json


def require(test, reason):
    if not test:
        raise ValueError(reason)


def simplex(p):
    require(len(p) >= 2 and sum(p) == 1 and min(p) >= 0, "invalid distribution")
    return p


def norm2(p, q):
    return sum((x - y) ** 2 for x, y in zip(p, q, strict=True))


def unit(k, y):
    return [F(j == y) for j in range(k)]


def expected_brier(p, q):
    return sum(w * norm2(p, unit(len(p), i)) for i, w in enumerate(q))


def exp_loss(p, q, scale):
    """exp(scale * cross entropy), with scale chosen to clear q's denominators."""
    product = F(1)
    for probability, mass in zip(p, q, strict=True):
        count = scale * mass
        require(count.denominator == 1 and probability > 0, "invalid log term")
        product /= probability ** int(count)
    return product


def properness():
    p = simplex([F(1, 4), F(1, 4), F(1, 2)])
    q = simplex([F(1, 2), F(1, 3), F(1, 6)])
    risk_p = expected_brier(p, q)
    risk_q = expected_brier(q, q)
    distance = norm2(p, q)
    regret = exp_loss(p, q, 6) / exp_loss(q, q, 6)
    require(risk_p - risk_q == distance > 0 and regret > 1, "properness")
    return dict(p=p, q=q, risk_p=risk_p, risk_q=risk_q,
                squared_distance=distance, log_scale=6, exp_log_regret=regret)


def bucket(p, bins):
    require(0 <= p <= 1 and bins > 0, "invalid bin input")
    return min(bins - 1, int(p * bins))


def ece(samples, bins=4):
    # Each observation contributes its signed residual before taking bin moduli.
    mass = [F(0)] * bins
    for confidence, correct in samples:
        mass[bucket(confidence, bins)] += confidence - correct
    return sum(map(abs, mass)) / len(samples)


def binary(p):
    return [p, 1 - p]


def murphy():
    hits, trials = [5, 7], [8, 8]
    n = sum(trials)
    base = F(sum(hits), n)
    climate = binary(base)

    def measure(p):
        samples = [(x, int(i < h)) for x, h, m in zip(p, hits, trials, strict=True)
                   for i in range(m)]
        brier = sum(norm2(binary(x), binary(y)) for x, y in samples) / n
        sharpness = sum(norm2(binary(x), climate) for x, _ in samples) / n
        unc = sum(norm2(binary(y), climate) for _, y in samples) / n
        rel = res = F(0)
        # Pool identical forecasts, including both groups of the constant report.
        for x in sorted(set(p)):
            outcomes = [y for u, y in samples if u == x]
            freq = binary(F(sum(outcomes), len(outcomes)))
            weight = F(len(outcomes), n)
            rel += weight * norm2(binary(x), freq)
            res += weight * norm2(freq, climate)
        require(brier == rel - res + unc, "Murphy decomposition")
        return dict(p=p, brier=brier, rel=rel, res=res, unc=unc,
                    sharpness=sharpness, ece=ece(samples))

    constant = measure([base, base])
    calibrated = measure([F(h, m) for h, m in zip(hits, trials, strict=True)])
    sharper = measure([F(9, 16), F(15, 16)])
    require(constant["ece"] == calibrated["ece"] == 0 and
            constant["brier"] > calibrated["brier"], "ECE tie")
    require(sharper["sharpness"] > calibrated["sharpness"] and
            sharper["rel"] > calibrated["rel"] == 0, "sharpness trade-off")
    # For any report based on the group, conditioning on the report can only
    # reduce resolution. Reverse triangle gives REL >= (sqrt(S)-sqrt(V))^2
    # when sharpness S exceeds the full between-group variance V.
    s, v = sharper["sharpness"], calibrated["res"]
    product = s * v
    root = F(isqrt(product.numerator), isqrt(product.denominator))
    require(s > v > 0 and root**2 == product, "exact covariance bound")
    sharper["min_rel"] = s + v - 2 * root
    require(sharper["rel"] == sharper["min_rel"], "Pareto bound")
    return dict(hits=hits, trials=trials, bins=4, base=constant,
                calibrated=calibrated, sharper=sharper)


def single_trial():
    # With just one observation the absolute error rewards certainty.
    rate = F(3, 4)

    def risk(confidence):
        return sum(prob * ece([(confidence, y)])
                   for y, prob in enumerate((1 - rate, rate)))

    honest, certain = risk(rate), risk(F(1))
    require(certain < honest, "one-trial ECE")
    return dict(rate=rate, honest=honest, certain=certain)


def edge():
    fixed = F(5, 8)
    delta = F(1, 10**7)

    def measure(p):
        samples = [(fixed, 0), (p, 1)]
        brier = sum(norm2(binary(x), binary(y)) for x, y in samples) / 2
        return dict(p=p, bin=bucket(p, 4), ece=ece(samples), brier=brier)

    before = measure(F(3, 4) - delta / 2)
    after = measure(F(3, 4) + delta / 2)
    require(after["p"] - before["p"] == delta and
            after["ece"] - before["ece"] == F(1, 4) and
            before["brier"] - after["brier"] == delta / 2, "bin edge")
    return dict(bins=4, fixed=fixed, delta=delta, before=before, after=after)


def binary32():
    p = F(3, 4) - F(1, 2**26)
    # On [1/2, 1) the significand has unit 2^-24. Round once, ties to even.
    lower, remainder = divmod(p * 2**24, 1)
    mantissa = lower + int(remainder > F(1, 2) or
                           (remainder == F(1, 2) and lower % 2))
    word = (126 << 23) | (mantissa - 2**23)
    rounded = F(mantissa, 2**24)
    require(2**23 <= mantissa < 2**24 and
            bucket(p, 4) < bucket(rounded, 4), "binary32 bin flip")
    return dict(bins=4, p=p, word=word, rounded=rounded,
                bin=bucket(p, 4), rounded_bin=bucket(rounded, 4))


def smoothing():
    reference = unit(3, 0)
    epsilon = F(3, 5)
    target = simplex([(1 - epsilon) * y + epsilon / 3 for y in reference])
    forecast = simplex([F(1, 2), F(1, 4), F(1, 4)])
    hard = norm2(forecast, reference)
    soft = norm2(forecast, target)
    displacement = norm2(target, reference)
    require(displacement == epsilon**2 * F(2, 3) and
            soft - hard == displacement + 2 * epsilon * (forecast[0] - 1),
            "Brier shift")
    expected = expected_brier(forecast, target)
    floor = expected_brier(target, target)
    require(expected - floor == soft and floor > 0, "randomised target")
    accuracy = F(4, 5)
    gaps = [reference[0] - accuracy, target[0] - accuracy]
    require(gaps[0] > 0 > gaps[1], "calibration inversion")
    entropy = exp_loss(target, target, 5)
    loss = exp_loss(forecast, target, 5)
    require(loss > entropy > 1, "entropy floor")
    return dict(epsilon=epsilon, forecast=forecast, target=target,
                hard_brier=hard, soft_brier=soft, shift=soft - hard,
                expected_brier=expected, brier_floor=floor,
                optimum_shift=displacement, accuracy=accuracy, signed_gaps=gaps,
                log_scale=5, exp_entropy=entropy, exp_cross_entropy=loss)


def temperature():
    # z_i = power * log(w_i). Choose temperatures dividing power.
    def soften(weights, power, t):
        require(t > 0 and power % t == 0 and min(weights) > 0, "temperature")
        values = [w ** (power // t) for w in weights]
        p = simplex([F(x, sum(values)) for x in values])
        for x, u in zip(weights, p, strict=True):
            for y, v in zip(weights, p, strict=True):
                require((x < y) == (u < v) and (x == y) == (u == v), "ranking")
        return p

    weights = [3, 1, 1]
    rows = []
    for t in (1, 2, 4):
        p = soften(weights, 4, t)
        order = sorted(range(len(p)), key=lambda i: -p[i])
        error = ece([(max(p), int(i < 3)) for i in range(5)])
        require(error == max(p) - F(3, 5), "overconfidence")
        rows.append(dict(T=t, p=p, order=order, ece=error))
    require(rows[0]["ece"] > rows[1]["ece"] > rows[2]["ece"] == 0, "heating gap")

    # The initial overconfident bin splits into a correct and an incorrect bin.
    pairs, correct = [[2, 1], [4, 1]], [1, 0]
    split = []
    for t in (1, 2):
        confidence = [max(soften(w, 2, t)) for w in pairs]
        error = ece(list(zip(confidence, correct, strict=True)))
        split.append(dict(T=t, confidence=confidence, ece=error))
    require(split[0]["ece"] < split[1]["ece"], "temperature bin split")
    return dict(weights=weights, power=4, hits=3, trials=5, bins=4, rows=rows,
                split=dict(weights=pairs, power=2, correct=correct, rows=split))


def mixup():
    points = [[-1, 1], [1, 1], [1, -1], [-1, -1], [0, 1]]
    classes = [0, 1, 0, 1, 2]
    matrix = [[-1, 1], [1, 1], [0, -2]]
    bias = [1, 1, -1]

    def scores(point):
        return [b + sum(w * x for w, x in zip(row, point, strict=True))
                for row, b in zip(matrix, bias, strict=True)]

    a, b = points[:2]
    rows = []
    for i in range(5):
        lam = F(i, 4)

        def mix(left, right):
            return [lam * x + (1 - lam) * y for x, y in zip(left, right, strict=True)]

        point = mix(a, b)
        label = simplex(mix(unit(3, classes[0]), unit(3, classes[1])))
        squared = sum(x * x for x in label)
        require(squared == lam**2 + (1 - lam)**2 and
                F(1, 2) <= squared <= 1, "label contraction")
        require(scores(point) == mix(scores(a), scores(b)), "affine scores")
        rows.append({"lambda": lam, "point": point, "label": label,
                     "norm2": squared, "scores": scores(point)})
    midpoint = rows[2]
    require(midpoint["point"] == points[4] and midpoint["label"][classes[4]] == 0
            and midpoint["norm2"] == F(1, 2), "manifold intrusion")
    return dict(points=points, classes=classes, matrix=matrix, bias=bias, rows=rows)


if __name__ == "__main__":
    cert = {f.__name__: f() for f in
            (properness, murphy, single_trial, edge, binary32, smoothing, temperature, mixup)}
    print(json.dumps(cert, default=str, sort_keys=True, indent=2))
