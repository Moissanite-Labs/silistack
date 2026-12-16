"""Build binary product and symmetric INT8 certificates using rational arithmetic."""

from fractions import Fraction as Q


def _encode(value):
    if isinstance(value, Q):
        return str(value)
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        return {key: _encode(item) for key, item in value.items()}
    return value


def _round_binary(x, precision, top):
    """Round zero or a normal-range magnitude, allowing exponent overflow."""
    if x == 0:
        return Q(0)
    a = abs(x)
    exponent = a.numerator.bit_length() - a.denominator.bit_length()
    if Q(2) ** exponent > a:
        exponent -= 1
    if exponent < 1 - top:
        raise ValueError("subnormal input outside this construction")
    unit = Q(2) ** (exponent + 1 - precision)
    rounded = round(a / unit) * unit
    if rounded >= 2 ** (top + 1):
        return "+inf" if x > 0 else "-inf"
    return rounded if x > 0 else -rounded


def _projection(product, weights, rn):
    if product == "+inf":
        terms = ["+inf" if w > 0 else "-inf" for w in weights]
        return terms, "NaN" if len(set(terms)) > 1 else terms[0]
    terms = [rn(product * w) for w in weights]
    return terms, rn(sum(terms))


def _product(fmt, p, top, gate, activation):
    def rn(x):
        return _round_binary(x, p, top)

    ulp = 2 ** (top + 1 - p)
    maximum = 2 ** (top + 1) - ulp
    threshold = maximum + ulp // 2
    probes = [maximum - ulp // 2, threshold - 1, threshold, threshold + 1]
    g = u = Q(gate)
    lower = g
    if activation == "silu":
        lower = g - g / (2 + g + g * g / 2)
    # Both endpoints round identically. The verifier checks the entire interval.
    stored = rn(lower)
    product = rn(stored * u)
    down = [Q(1, 2), Q(-1, 4)]
    terms, output = _projection(product, down, rn)
    smaller = u / 2
    larger = [2 * w for w in down]
    safe = rn(stored * smaller)
    safe_terms, safe_output = _projection(safe, larger, rn)
    return {
        "kind": "product", "format": fmt, "activation": activation,
        "g": g, "u": u, "maximum": maximum, "overflow_at": threshold,
        "boundary_rn": [rn(Q(x)) for x in probes],
        "gate_lower": lower, "gate_rn": stored, "relu_rn": rn(g),
        "product_lower": lower * u, "product_rn": product,
        "down": down, "terms_rn": terms, "output_rn": output,
        "scaled_up": smaller, "scaled_down": larger,
        "scaled_product_rn": safe, "scaled_terms_rn": safe_terms,
        "scaled_output_rn": safe_output,
        "coefficient_residual": [u * w - smaller * v for w, v in zip(down, larger)],
    }


def _matmul(a, b):
    return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]


def _distance2(a, b):
    return sum((x - y) ** 2 for r, s in zip(a, b) for x, y in zip(r, s))


def _quantize(matrix):
    step = max(abs(v) for row in matrix for v in row) / 127
    codes = [[round(v / step) for v in row] for row in matrix]
    return {"step": step, "codes": codes}, [[step * v for v in row] for row in codes]


def _balancing(factor, shift, offset):
    batch = [[1, 0, 0], [1, 1, -1], [1, -2, 3], [1, -1, -1]]
    template = [[127, 59, -17, 31], [-64, -7, 23, 53], [32, 19, 41, -35]]
    down = [[1, -2, 3], [4, 1, -6], [3, 2, 1], [-2, 7, 5]]

    def rotate(items):
        return items[shift:] + items[:shift]

    divisors = rotate([factor, 1, 1, 1])
    down = rotate(down)
    up = []
    for a, *others in template:
        up.append(rotate([Q(a * factor)] + [v + (offset if v > 0 else -offset)
                                            for v in others]))
    balanced = [[v / z for v, z in zip(row, divisors)] for row in up]
    adjusted = [[v * z for v in row] for row, z in zip(down, divisors)]
    exact_up = _matmul(batch, up)
    exact_out = _matmul(exact_up, down)
    before, approx = _quantize(up)
    after, improved = _quantize(balanced)
    folded = [[v * z for v, z in zip(row, divisors)] for row in improved]
    before_up = _matmul(batch, approx)
    after_up = _matmul(batch, folded)
    return {
        "kind": "balancing", "x": batch, "up": up, "down": down,
        "divisors": divisors, "balanced_up": balanced, "balanced_down": adjusted,
        "output_coefficient": exact_out,
        "original_int8": before, "balanced_int8": after,
        "weight_error2": [_distance2(pred, up)
                          for pred in (approx, folded)],
        "projection_error2": [_distance2(pred, exact_up) for pred in (before_up, after_up)],
        "output_coefficient_error2": [
            _distance2(_matmul(before_up, down), exact_out),
            _distance2(_matmul(_matmul(batch, improved), adjusted), exact_out),
        ],
    }


def rows():
    for fmt, p, top, inputs in (
        ("binary16", 11, 15, (255, 256, 260)),
        ("bfloat16", 8, 127, (260, 2**63, 2**64)),
    ):
        for gate in inputs:
            for activation in ("bilinear", "silu"):
                yield _encode(_product(fmt, p, top, gate, activation))
    for shift, factor in enumerate((32, 64, 128)):
        for offset in (Q(0), Q(1, 2)):
            yield _encode(_balancing(factor, shift, offset))
