"""BatchNorm with population variance in training and no additive stabiliser."""

from fractions import Fraction as F
from itertools import combinations, product
from math import isqrt


# Each row is one channel across a batch, followed by its scale and offset.
_CHANNELS = (([11, 17, 9, 3], F(2, 3), -5), ([-17, -1, 11, -5], F(3, 2), F(7, 3)))
_PAIRS = ([7, 3], [10**24 + 7, 3], [F(-4, 9), F(-17, 9)])
_NEIGHBOURS = ([3, 1], [3, 5])
_HISTORY = [15, 7, 13, 9, 11]
_CURRENT = [7, 3]
_POPULATIONS = ([-2, 1, 4], [F(1, 2), F(3, 2)])
_SIZES = (2, 3, 4)


def _require(ok, claim):
    if not ok:
        raise ValueError(claim)


def _moments(xs):
    mean = F(sum(xs), len(xs))
    return mean, F(sum((x - mean) ** 2 for x in xs), len(xs))


def _normalise(xs, mean, variance):
    sigma = F(isqrt(variance.numerator), isqrt(variance.denominator))
    _require(sigma > 0 and sigma * sigma == variance, "positive square variance")
    return [(x - mean) / sigma for x in xs]


def _training(xs):
    mean, variance = _moments(xs)
    return {"inputs": xs[:], "mean": mean, "variance": variance,
            "outputs": _normalise(xs, mean, variance)}


def _ema_example():
    previous_mean, previous_var = _moments(_HISTORY)
    previous_var *= F(len(_HISTORY), len(_HISTORY) - 1)
    train = _training(_CURRENT)
    sample_var = train["variance"] * F(len(_CURRENT), len(_CURRENT) - 1)
    weight = F(1, 2)
    mean = (1 - weight) * previous_mean + weight * train["mean"]
    variance = (1 - weight) * previous_var + weight * sample_var
    return {"history": _HISTORY[:], "previous_mean": previous_mean,
            "previous_sample_variance": previous_var, "weight": weight,
            "training": train, "current_sample_variance": sample_var,
            "running_mean": mean, "running_variance": variance,
            "evaluation": _normalise(_CURRENT, mean, variance)}


def _rotation_example():
    q = [[F(3, 5), F(-4, 5)], [F(4, 5), F(3, 5)]]

    def rotate(xs):
        return [a * xs[0] + b * xs[1] for a, b in q]

    train = _training(_CURRENT)
    return {"rotation": q, "original": train, "rotated": _training(rotate(_CURRENT)),
            "rotated_outputs": rotate(train["outputs"])}


def _enumerate(population, size):
    # Ordered draws with replacement include constant batches. Their variances
    # are defined even though their zero-epsilon normalisations are undefined.
    total = F(0)
    count = 0
    for batch in product(population, repeat=size):
        total += _moments(batch)[1]
        count += 1
    biased = total / count
    return {"population": population[:], "size": size, "draws": count,
            "population_variance": _moments(population)[1],
            "expected_biased": biased, "expected_corrected": biased * F(size, size - 1)}


def generate():
    affine = [{"scale": a, "offset": b, "original": _training(xs),
               "transformed": _training([a * x + b for x in xs])}
              for xs, a, b in _CHANNELS]
    return {
        "theorems": {
            "batch_affine": affine,
            "batch_pair_collapse": [_training(xs) for xs in _PAIRS],
            "bessel_correction": [_enumerate(p, n) for p in _POPULATIONS for n in _SIZES],
        },
        "counterexamples": {
            "batch_coupling": [_training(xs) for xs in _NEIGHBOURS],
            "batch_train_eval_sign": _ema_example(),
            "batch_rotation_obstruction": _rotation_example(),
        },
    }


def _pair_energy(xs):
    # Sum over unordered pairs equals n times the centred sum of squares.
    return sum((x - y) ** 2 for x, y in combinations(xs, 2))


def _check_training(row, xs):
    n, total = len(xs), sum(xs)
    energy = _pair_energy(xs)
    _require(set(row) == {"inputs", "mean", "variance", "outputs"}
             and row["inputs"] == xs and row["mean"] == F(total, n)
             and row["variance"] == F(energy, n * n) and energy > 0, "batch moments")
    ys = row["outputs"]
    _require(isinstance(ys, list) and len(ys) == n, "batch shape")
    for x, y in zip(xs, ys):
        residual = n * x - total
        _require(type(y) in (int, F) and y * residual >= 0
                 and y * y * energy == residual * residual, "signed normalisation")
    return ys


def _check_bessel(rows):
    expected = []
    for population in _POPULATIONS:
        variance = F(_pair_energy(population), len(population) ** 2)
        for n in _SIZES:
            # Each of n(n-1)/2 pairs contributes E[(X-Y)^2] = 2 Var(X).
            energy = n * (n - 1) * variance
            expected.append({"population": population, "size": n, "draws": len(population) ** n,
                             "population_variance": variance,
                             "expected_biased": energy / (n * n),
                             "expected_corrected": energy / (n * (n - 1))})
    _require(rows == expected, "finite population expectation")


def _check_ema(record):
    train = record["training"]
    ys = _check_training(train, _CURRENT)
    n = len(_HISTORY)
    previous_mean = F(sum(_HISTORY), n)
    previous_var = F(_pair_energy(_HISTORY), n * (n - 1))
    sample_var = F(_pair_energy(_CURRENT), 2)
    _require(record == {"history": _HISTORY, "previous_mean": previous_mean,
                        "previous_sample_variance": previous_var, "weight": F(1, 2),
                        "training": train, "current_sample_variance": sample_var,
                        "running_mean": 8, "running_variance": 9,
                        "evaluation": [F(x - 8, 3) for x in _CURRENT]}
             and previous_mean + train["mean"] == 2 * 8
             and previous_var + sample_var == 2 * 9
             and ys[0] > 0 > record["evaluation"][0], "training and evaluation signs")


def _check_rotation(record):
    (a, b), (c, d) = record["rotation"]
    _require(set(record) == {"rotation", "original", "rotated", "rotated_outputs"}
             and [5 * a, 5 * b, 5 * c, 5 * d] == [3, -4, 4, 3]
             and a * a + c * c == b * b + d * d == 1
             and a * b + c * d == 0 and a * d - b * c == 1, "sample rotation")
    ys = _check_training(record["original"], _CURRENT)
    zs = _check_training(record["rotated"], [F(9, 5), F(37, 5)])
    _require(ys == [1, -1] and zs == [-1, 1]
             and record["rotated_outputs"] == [a - b, c - d] != zs, "rotation obstruction")


def _verify(data):
    laws, examples = data["theorems"], data["counterexamples"]
    _require(set(data) == {"theorems", "counterexamples"}
             and set(laws) == {"batch_affine", "batch_pair_collapse", "bessel_correction"}
             and set(examples) == {"batch_coupling", "batch_train_eval_sign",
                                   "batch_rotation_obstruction"}, "batch claims")
    for record, (xs, a, b) in zip(laws["batch_affine"], _CHANNELS, strict=True):
        _require(set(record) == {"original", "transformed", "scale", "offset"}
                 and record["scale"] == a > 0 and record["offset"] == b, "channel map")
        before = _check_training(record["original"], xs)
        after = _check_training(record["transformed"], [a * x + b for x in xs])
        _require(before == after, "positive channel affine invariance")

    # Write x = (u + t, u) for t > 0. Subtracting u + t/2 leaves
    # (t/2, -t/2), whose population standard deviation is precisely t/2.
    for row, xs in zip(laws["batch_pair_collapse"], _PAIRS, strict=True):
        half_gap = F(xs[0] - xs[1], 2)
        ys = _check_training(row, xs)
        _require(half_gap > 0 and row["mean"] == xs[1] + half_gap
                 and row["variance"] == half_gap**2 and ys == [1, -1], "pair collapse")

    _check_bessel(laws["bessel_correction"])
    left, right = examples["batch_coupling"]
    first = _check_training(left, _NEIGHBOURS[0])
    second = _check_training(right, _NEIGHBOURS[1])
    _require(left["inputs"][0] == right["inputs"][0] and first[0] == 1
             and second[0] == -1, "dependence on the other sample")
    _check_ema(examples["batch_train_eval_sign"])
    _check_rotation(examples["batch_rotation_obstruction"])


def verify(data):
    try:
        _verify(data)
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("malformed batch certificate") from error
