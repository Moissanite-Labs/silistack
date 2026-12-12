"""Check binary rounding by searching encodings and INT8 rounding by residual bounds."""

from copy import deepcopy
from fractions import Fraction as Q
from functools import lru_cache


def _need(ok, field):
    if not ok:
        raise ValueError(f"invalid precision certificate field {field}")


def _rational(text):
    _need(type(text) is str, "rational type")
    try:
        q = Q(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational") from exc
    _need(str(q) == text, "canonical rational")
    return q


@lru_cache(maxsize=4096)
def _decode(bits, width, bias):
    """Include the hypothetical power of two one unit above maximum finite."""
    exponent, fraction = divmod(bits, 1 << width)
    if exponent:
        fraction += 1 << width
    return fraction * Q(2) ** (max(1, exponent) - bias - width)


@lru_cache(maxsize=1024)
def _rn(value, width, bias):
    """Find consecutive encodings bracketing the magnitude. Break ties by parity."""
    stop = (2 * bias + 1) << width
    a, b = 0, stop
    while b - a > 1:
        middle = (a + b) // 2
        if _decode(middle, width, bias) <= abs(value):
            a = middle
        else:
            b = middle
    da = abs(value) - _decode(a, width, bias)
    db = _decode(b, width, bias) - abs(value)
    chosen = a if da < db or (da == db and a % 2 == 0) else b
    if chosen == stop:
        return "-inf" if value < 0 else "+inf"
    rounded = _decode(chosen, width, bias)
    return str(-rounded if value < 0 else rounded)


def _check_product(row):
    _need(set(row) == set("""
        kind format activation g u maximum overflow_at boundary_rn
        gate_lower gate_rn relu_rn product_lower product_rn down terms_rn output_rn
        scaled_up scaled_down scaled_product_rn scaled_terms_rn scaled_output_rn
        coefficient_residual
    """.split()), "product keys")
    fmt = row["format"]
    _need(fmt in ("binary16", "bfloat16"), "format")
    width, bias = (10, 15) if fmt == "binary16" else (7, 127)

    def rn(value):
        return _rn(value, width, bias)

    end = (1 << (15 - width)) - 1
    limit_bits = end << width
    last = _decode(limit_bits - 1, width, bias)
    previous = _decode(limit_bits - 2, width, bias)
    threshold = (last + _decode(limit_bits, width, bias)) / 2
    for field, number in (("maximum", last), ("overflow_at", threshold)):
        _need(type(row[field]) is int and row[field] == number, field)
    probes = [(last + previous) / 2, threshold - 1, threshold, threshold + 1]
    _need([rn(x) for x in probes] == row["boundary_rn"] ==
          [str(previous), str(last), "+inf", "+inf"], "boundary_rn")

    g, u = _rational(row["g"]), _rational(row["u"])
    _need(g == u and g >= 255 and str(g) == rn(g) == row["relu_rn"], "inputs")
    _need(row["activation"] in ("silu", "bilinear"), "activation")
    # exp(g) > 1 + g + g^2/2 and y / (1+y) is increasing for y > 0.
    exp_floor = (g * g + 2 * g + 2) / 2
    low = g if row["activation"] == "bilinear" else g * exp_floor / (1 + exp_floor)
    _need(str(low) == row["gate_lower"] and str(low * u) == row["product_lower"],
          "activation enclosure")
    _need(rn(low) == rn(g) == row["gate_rn"], "gate_rn")
    _need(row["down"] == ["1/2", "-1/4"] and row["scaled_down"] == ["1", "-1/2"],
          "down")
    smaller = _rational(row["scaled_up"])
    _need(2 * smaller == u and rn(smaller) == str(smaller), "scaled_up")
    for a, b in zip(row["down"], row["scaled_down"]):
        _need(u * Q(a) == smaller * Q(b) and rn(Q(a)) == a and rn(Q(b)) == b,
              "exact channel contribution")
    _need(row["coefficient_residual"] == ["0", "0"], "coefficient_residual")

    for prefix, up in (("", u), ("scaled_", smaller)):
        # Cover both storing the activation first and rounding the true product.
        product = rn(g * up)
        _need(rn(low * up) == product == row[prefix + "product_rn"], "product_rn")
        if product == "+inf":
            _need(not prefix and low * up >= threshold, "overflow")
            # The two checked weights have opposite, nonzero signs.
            terms, out = ["+inf", "-inf"], "NaN"
        else:
            _need(g * up < threshold, "finite product")
            terms = [rn(Q(product) * Q(v)) for v in row[prefix + "down"]]
            out = rn(Q(terms[0]) + Q(terms[1]))
            _need(out != "+inf" and Q(out) > 0, "finite down projection")
        _need(row[prefix + "terms_rn"] == terms and row[prefix + "output_rn"] == out,
              prefix + "projection")


def _matrix(table, height, width, rational=False):
    _need(type(table) is list and len(table) == height, "row count")
    for line in table:
        _need(type(line) is list and len(line) == width, "column count")
    if rational:
        return [[_rational(v) for v in line] for line in table]
    _need(all(type(v) is int for line in table for v in line), "integer matrix")
    return table


def _check_codes(entry, weights):
    _need(type(entry) is dict and set(entry) == {"step", "codes"}, "INT8 fields")
    codes = _matrix(entry["codes"], 3, 4)
    s = _rational(entry["step"])
    _need(s > 0 and 127 * s == max(abs(v) for line in weights for v in line), "step")
    for i in range(3):
        for j in range(4):
            k = codes[i][j]
            gap = 2 * abs(weights[i][j] - k * s)
            _need(-127 <= k <= 127 and (gap < s or (gap == s and k % 2 == 0)),
                  "INT8 round to nearest even")
    return [[k * s for k in line] for line in codes]


def _check_balancing(row):
    _need(set(row) == set("""
        kind x up down divisors balanced_up balanced_down output_coefficient
        original_int8 balanced_int8 weight_error2 projection_error2 output_coefficient_error2
    """.split()), "balancing keys")
    x = _matrix(row["x"], 4, 3)
    _need(all(line[0] == 1 for line in x), "common gate")
    u = _matrix(row["up"], 3, 4, True)
    d = _matrix(row["down"], 4, 3)
    v = _matrix(row["balanced_up"], 3, 4, True)
    e = _matrix(row["balanced_down"], 4, 3)
    factor = _matrix([row["divisors"]], 1, 4)[0]
    _need(min(factor) > 0 and max(factor) > 1, "positive diagonal")
    for i in range(3):
        for j, scale in enumerate(factor):
            _need(u[i][j] == scale * v[i][j] and d[j][i] * scale == e[j][i], "gauge")
    a = _check_codes(row["original_int8"], u)
    b = _check_codes(row["balanced_int8"], v)
    expected = _matrix(row["output_coefficient"], 4, 3, True)

    # Measure both weight and up-projection errors in the original coordinates.
    # Evaluate the final projection separately with each actual down matrix.
    errors = []
    for quant, down, fold in ((a, d, [1] * 4), (b, e, factor)):
        weight = sum((u[i][j] - quant[i][j] * fold[j]) ** 2
                     for i in range(3) for j in range(4))
        projection, output = Q(0), Q(0)
        for sample, reference in zip(x, expected):
            exact = [sum(sample[i] * u[i][j] for i in range(3)) for j in range(4)]
            approx = [sum(sample[i] * quant[i][j] for i in range(3)) for j in range(4)]
            projection += sum((exact[j] - fold[j] * approx[j]) ** 2 for j in range(4))
            for k, target in enumerate(reference):
                _need(target == sum(exact[j] * d[j][k] for j in range(4)), "reference")
                output += (target - sum(approx[j] * down[j][k] for j in range(4))) ** 2
        errors.append((weight, projection, output))
    keys = ("weight_error2", "projection_error2", "output_coefficient_error2")
    for key, (before, after), gain in zip(keys, zip(*errors), (256, 256, 64)):
        _need(row[key] == [str(before), str(after)] and before > gain * after, key)


def verify(row):
    _need(type(row) is dict, "record type")
    if row.get("kind") == "product":
        _check_product(row)
    elif row.get("kind") == "balancing":
        _check_balancing(row)
    else:
        raise ValueError("unknown precision record")


def _perturb(value):
    if type(value) is list:
        return [_perturb(value[0]), *value[1:]]
    if type(value) is int:
        return value + 1
    swaps = {"bilinear": "silu", "silu": "bilinear", "binary16": "bfloat16",
             "bfloat16": "binary16", "+inf": "-inf", "NaN": "0",
             "product": "balancing", "balancing": "product"}
    return swaps[value] if value in swaps else str(Q(value) + 1)


def mutations(row):
    for key, value in row.items():
        if type(value) is dict:
            changed = deepcopy(row)
            changed[key]["step"] = _perturb(value["step"])
            yield changed
            changed = deepcopy(row)
            codes = changed[key]["codes"]
            k = codes[0][0]
            codes[0][0] = k - 1 if k > 0 else k + 1
            yield changed
        else:
            changed = deepcopy(row)
            changed[key] = _perturb(changed[key])
            yield changed
    if row["kind"] == "product":
        changed = deepcopy(row)
        changed["boundary_rn"][2] = str(row["maximum"])
        yield changed
    else:
        # Flip an exact halfway case to the odd neighbour.
        for j, text in enumerate(row["balanced_up"][0]):
            q = Q(text)
            if q.denominator == 2:
                changed = deepcopy(row)
                codes = changed["balanced_int8"]["codes"][0]
                codes[j] = int(2 * q) - codes[j]
                yield changed
                break


def midpoint_checks():
    """Compare encoding search against even integer significands at every positive tie."""
    total = 0
    for bits, bias in ((10, 15), (7, 127)):
        unit = 1 << bits
        limit = 2**(bias + 1)
        for exponent in range(1 - bias, bias + 1):
            step = Q(2)**(exponent - bits)
            # At the lowest exponent the same spacing extends down to zero.
            start = 0 if exponent == 1 - bias else unit
            for k in range(start, 2 * unit):
                even = (k + k % 2) * step
                expected = "+inf" if even == limit else str(even)
                tie = Q(2 * k + 1, 2) * step
                _need(_rn(tie, bits, bias) == expected, "midpoint")
                total += 1
    return total
