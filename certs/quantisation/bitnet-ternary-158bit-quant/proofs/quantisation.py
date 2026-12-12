"""Exact scales, integer dot products and obstructions to ternary quantisation."""

from copy import deepcopy
from fractions import Fraction

THEOREMS = (
    "absmean_quantisation",
    "multiplier_free_dot",
    "absmax_activations",
    "signed_accumulator_limit",
)
COUNTEREXAMPLES = ("outlier_rank_collapse", "halfway_ties", "int16_overflow")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _pair(value):
    return [value.numerator, value.denominator]


def _read(pair):
    n, d = pair
    _require(type(n) is int and type(d) is int and d > 0, "invalid rational")
    value = Fraction(n, d)
    _require(pair == _pair(value), "fraction must be in lowest terms")
    return value


def _nearest(value, ties_away=False):
    q, r = divmod(abs(value.numerator), value.denominator)
    if 2 * r > value.denominator or (
        2 * r == value.denominator and (ties_away or q % 2)
    ):
        q += 1
    return -q if value < 0 else q


def quantise_weights(matrix, *, ties_away=False):
    """Return the global mean magnitude and a rectangular array of trits."""
    _require(matrix and matrix[0], "empty matrix")
    width = len(matrix[0])
    _require(all(len(row) == width for row in matrix), "ragged matrix")
    _require(all(type(w) in (int, Fraction) for row in matrix for w in row),
             "weights must be exact")
    gamma = Fraction(sum(abs(w) for row in matrix for w in row), len(matrix) * width)
    if not gamma:
        return gamma, [[0] * width for _ in matrix]
    return gamma, [
        [max(-1, min(1, _nearest(Fraction(w, gamma), ties_away))) for w in row]
        for row in matrix
    ]


def quantise_activations(vector):
    """Return the reconstruction scale and symmetric signed eight-bit codes."""
    _require(vector and all(type(x) in (int, Fraction) for x in vector),
             "expected a non-empty exact vector")
    step = Fraction(max(map(abs, vector)), 127)
    if not step:
        return step, [0] * len(vector)
    return step, [_nearest(Fraction(x, step)) for x in vector]


def integer_dot(trits, activations):
    """Only add or subtract selected entries, leaving all scaling to the caller."""
    acc = 0
    for q, a in zip(trits, activations, strict=True):
        _require(type(q) is int and q in (-1, 0, 1) and type(a) is int,
                 "expected trits and integer activations")
        if q == 1:
            acc += a
        elif q == -1:
            acc -= a
    return acc


def _outlier():
    n = 128
    matrix = [[-1 if i == j else 1 for j in range(n)] for i in range(n)]
    before, original = quantise_weights(matrix)
    _require(original == matrix, "baseline quantisation")
    matrix[0][0] = -2 * n * n
    after, codes = quantise_weights(matrix)
    zeros = sum(row.count(0) for row in codes)
    return {
        "order": n, "first_diagonal_entry": matrix[0][0],
        "before_scale": _pair(before), "after_scale": _pair(after),
        "first_trit": codes[0][0], "zero_fraction": _pair(Fraction(zeros, n * n)),
        "raw_ranks": [n, n], "quantised_ranks": [n, 1],
        "rank_loss": _pair(Fraction(n - 1, n)),
    }


def _limit(bits):
    maximum = (1 << (bits - 1)) - 1
    safe_k = maximum // 127
    return {
        "bits": bits, "maximum": maximum, "safe_k": safe_k,
        "last_safe_sum": safe_k * 127, "first_unsafe_sum": (safe_k + 1) * 127,
    }


def generate():
    weights = [[Fraction(v, 7) for v in row] for row in (
        (-16, -5, -4, -3, 0, 3, 4, 5), (16, 6, -6, 8, -8, 10, -10, 1)
    )]
    inputs = [Fraction(v, 11) for v in (-254, -253, -3, -1, 0, 1, 3, 254)]
    gamma, trits = quantise_weights(weights)
    step, codes = quantise_activations(inputs)
    sums = [integer_dot(row, codes) for row in trits]
    zero_gamma, zero_matrix = quantise_weights([[0, 0]])
    zero_step, zero_vector = quantise_activations([0, 0])
    ties = [Fraction(v, 3) for v in (-1, 1, -3, 3)]
    tie_gamma, even = quantise_weights([ties])
    _, away = quantise_weights([ties], ties_away=True)
    return {
        "absmean_quantisation": {
            "weights": [[_pair(w) for w in row] for row in weights],
            "scale": _pair(gamma), "trits": trits,
            "zero_scale": _pair(zero_gamma), "zero_trits": zero_matrix,
        },
        "absmax_activations": {
            "inputs": [_pair(x) for x in inputs], "step": _pair(step), "codes": codes,
            "zero_step": _pair(zero_step), "zero_codes": zero_vector,
        },
        "multiplier_free_dot": {
            "sums": sums, "scaled": [_pair(gamma * s) for s in sums],
            "combined_scale": _pair(gamma * step),
            "reconstructed": [_pair(gamma * step * s) for s in sums],
        },
        "outlier_rank_collapse": _outlier(),
        "halfway_ties": {
            "weights": [_pair(w) for w in ties], "scale": _pair(tie_gamma),
            "even": even[0], "away": away[0],
        },
        "signed_accumulator_limit": {"bounds": [_limit(16), _limit(32)]},
        "int16_overflow": {
            "k": 259, "trit": 1, "code": 127, "sum": integer_dot([1] * 259, [127] * 259),
        },
    }


def _threshold(w, gamma, *, ties_away=False):
    # After clipping, only the two boundaries around zero matter.
    if 2 * abs(w) < gamma or (2 * abs(w) == gamma and not ties_away):
        return 0
    return 1 if w > 0 else -1


def _verify_weights(record):
    weights = [[_read(w) for w in row] for row in record["weights"]]
    gamma = _read(record["scale"])
    width = len(weights[0])
    _require(gamma > 0 and width and all(len(row) == width for row in weights),
             "expected a non-zero rectangular example")
    _require(gamma * width * len(weights) == sum(sum(map(abs, row)) for row in weights),
             "incorrect mean magnitude")
    expected = [[_threshold(w, gamma) for w in row] for row in weights]
    _require(record["trits"] == expected, "incorrect clipped nearest trit")
    _require(_read(record["zero_scale"]) == 0 and record["zero_trits"] == [[0, 0]],
             "zero matrix convention")
    return gamma, expected


def _verify_activations(record):
    inputs = [_read(x) for x in record["inputs"]]
    step = _read(record["step"])
    _require(step > 0 and 127 * step == max(map(abs, inputs)), "incorrect absmax step")
    for x, a in zip(inputs, record["codes"], strict=True):
        distance = 2 * abs(x - a * step)
        _require(-127 <= a <= 127 and distance <= step, "activation range or rounding")
        _require(distance != step or a % 2 == 0, "odd activation at a tie")
    _require(_read(record["zero_step"]) == 0 and record["zero_codes"] == [0, 0],
             "zero activation convention")
    return step, record["codes"]


def _verify_dot(record, gamma, trits, step, codes):
    # This coefficient identity extends by linearity to every integer vector.
    for q in (-1, 0, 1):
        _require(int(q == 1) - int(q == -1) == q, "wrong signed coefficient")
    _require(_read(record["combined_scale"]) == gamma * step, "incorrect outer scale")
    for row, s, scaled, result in zip(
        trits, record["sums"], record["scaled"], record["reconstructed"], strict=True
    ):
        terms = list(zip(row, codes, strict=True))
        positive = sum(a for q, a in terms if q == 1)
        negative = sum(a for q, a in terms if q == -1)
        _require(s == positive - negative == sum(q * a for q, a in terms),
                 "signed partition disagrees with dot product")
        _require(_read(scaled) == gamma * s == sum((gamma * q) * a for q, a in terms),
                 "scale must distribute over the signed sum")
        _require(_read(result) == gamma * step * s ==
                 sum((gamma * q) * (step * a) for q, a in terms), "reconstruction")


def _verify_outlier(record):
    n = record["order"]
    spike = record["first_diagonal_entry"]
    before, after = _read(record["before_scale"]), _read(record["after_scale"])
    _require(n >= 100 and spike < -1 and before == 1, "incorrect dense baseline")
    _require(n * n * after == n * n - 1 - spike, "incorrect perturbed scale")

    # A = J - diag(1 - d, 2, ..., 2), with J all ones and d the first entry.
    # For A x = 0, every x_i is sum(x) divided by the corresponding diagonal
    # of the subtracted matrix. Summing again forces sum(x) = 0 in both cases.
    for d in (-1, spike):
        _require(Fraction(1, 1 - d) + Fraction(n - 1, 2) != 1, "singular input")
    _require(record["raw_ranks"] == [n, n], "incorrect raw ranks")

    # The baseline is unchanged. After perturbation only the first entry survives.
    _require(after > 2 and 2 * abs(spike) > after and record["first_trit"] == -1,
             "strict dead zone or survivor")
    _require(record["quantised_ranks"] == [n, 1], "incorrect quantised ranks")
    _require(_read(record["zero_fraction"]) == Fraction(n * n - 1, n * n) >
             Fraction(99, 100), "incorrect zero fraction")
    _require(_read(record["rank_loss"]) == Fraction(n - 1, n) >= Fraction(99, 100),
             "incorrect rank loss")


def _verify_ties(record):
    weights = [_read(w) for w in record["weights"]]
    gamma = _read(record["scale"])
    _require(gamma > 0 and gamma * len(weights) == sum(map(abs, weights)), "tie scale")
    _require([2 * w for w in weights[:2]] == [-gamma, gamma], "missing signed ties")
    _require(record["even"] == [_threshold(w, gamma) for w in weights], "ties to even")
    _require(record["away"] == [_threshold(w, gamma, ties_away=True) for w in weights],
             "ties away from zero")


def _verify_limits(bounds, overflow):
    # Every partial sum is bounded by 127 times its length. All +127 attains it.
    for bits, bound in zip((16, 32), bounds, strict=True):
        maximum, k = bound["maximum"], bound["safe_k"]
        safe, unsafe = bound["last_safe_sum"], bound["first_unsafe_sum"]
        _require(bound["bits"] == bits and 2 * (maximum + 1) == 1 << bits, "signed range")
        _require(safe == k * 127 and unsafe == safe + 127 and safe <= maximum < unsafe,
                 "threshold is not sharp")
    _require(overflow["trit"] == 1 and overflow["code"] == 127 and overflow["k"] == 259,
             "overflow inputs")
    _require(overflow["sum"] == overflow["k"] * overflow["trit"] * overflow["code"]
             == 32893 > 32767, "missing signed overflow")


def verify(claims):
    gamma, trits = _verify_weights(claims["absmean_quantisation"])
    step, codes = _verify_activations(claims["absmax_activations"])
    _verify_dot(claims["multiplier_free_dot"], gamma, trits, step, codes)
    _verify_outlier(claims["outlier_rank_collapse"])
    _verify_ties(claims["halfway_ties"])
    _verify_limits(claims["signed_accumulator_limit"]["bounds"], claims["int16_overflow"])


def mutations(claims):
    for path in (
        ("absmean_quantisation", "scale", 0),
        ("absmean_quantisation", "trits", 0, 0),
        ("absmean_quantisation", "zero_trits", 0, 1),
        ("absmax_activations", "step", 0),
        ("absmax_activations", "codes", 5),
        ("absmax_activations", "codes", 7),
        ("absmax_activations", "zero_codes", 0),
        ("multiplier_free_dot", "sums", 0),
        ("multiplier_free_dot", "scaled", 1, 0),
        ("multiplier_free_dot", "combined_scale", 0),
        ("multiplier_free_dot", "reconstructed", 0, 0),
        ("outlier_rank_collapse", "first_diagonal_entry"),
        ("outlier_rank_collapse", "quantised_ranks", 1),
        ("outlier_rank_collapse", "zero_fraction", 0),
        ("halfway_ties", "even", 1),
        ("halfway_ties", "away", 0),
        ("signed_accumulator_limit", "bounds", 0, "safe_k"),
        ("signed_accumulator_limit", "bounds", 1, "safe_k"),
        ("int16_overflow", "sum"),
    ):
        corrupted = deepcopy(claims)
        target = corrupted
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] += 1
        yield ".".join(map(str, path)), corrupted
