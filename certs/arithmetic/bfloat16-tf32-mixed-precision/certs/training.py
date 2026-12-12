"""Exact rounding distributions, scale windows and serial reductions."""

from fractions import Fraction as Q
from hashlib import sha256

from .geometry import BF16, FP16, TF32, FP32, pow2


class CertificateError(ArithmeticError):
    """An exact identity failed."""


def require(ok, label):
    if not ok:
        raise CertificateError(label)


def rn(fmt, x):
    return fmt.decode(fmt.round(x))


def probabilities(a, b, x):
    if not a <= x <= b or a == b:
        raise ValueError("expected x in a nonempty cell")
    return Q(b - x, b - a), Q(x - a, b - a)


def moments(a, b, x, weights):
    left, right = weights
    require(min(weights) >= 0 and left + right == 1, "invalid probability")
    mean = left * a + right * b
    variance = left * (a - x)**2 + right * (b - x)**2
    require(mean == x, "biased rounding")
    require(variance == (x - a) * (b - x), "wrong conditional variance")
    require(4 * variance <= (b - a)**2, "variance exceeds bound")
    return mean, variance


def _polynomial_cell(a, b):
    # Scale to integer coordinates L,H in units of this cell's width.
    # Compare coefficients in t=(x-a)/(b-a), in ascending degree.
    gap = b - a
    require(gap > 0, "unordered cell")
    lo = a / gap
    require(lo.denominator == 1, "nonintegral cell index")
    low, high = lo.numerator, int(b / gap)
    mean = (low, high - low)
    second = (low**2, high**2 - low**2, 0)
    square = (low**2, 2*low, 1)
    var = (second[0] - square[0], second[1] - square[1], second[2] - square[2])
    require(mean == (low, 1) and var == (0, 1, -1), "moment polynomial")
    slack = (1 - 4 * var[0], -4 * var[1], -4 * var[2])
    require(slack == (1, -4, 4), "expected square (1-2t)^2")


def all_cells():
    counts = {}
    for fmt, expected in ((BF16, 65278), (FP16, 63486)):
        count = 0
        for sign in (0, fmt.sign):
            prev = fmt.decode(sign)
            for mag in range(1, fmt.inf):
                curr = fmt.decode(sign | mag)
                a, b = (curr, prev) if sign else (prev, curr)
                _polynomial_cell(a, b)
                x = (a + 2*b) / 3
                moments(a, b, x, probabilities(a, b, x))
                count += 1
                prev = curr
        require(count == expected, "incomplete SR domain")
        counts[fmt.name] = count
    return counts


def binades():
    for fmt in (BF16, FP16, TF32):
        for start in range(0, fmt.inf, fmt.unit):
            a, b = fmt.decode(start), fmt.decode(start + 1)
            last = fmt.decode(start + fmt.unit - 1)
            gap = b - a
            require(last - a == (fmt.unit - 1) * gap, "nonuniform spacing")
            x = (2*a + b) / 3
            mean, var = moments(a, b, x, probabilities(a, b, x))
            for v in (a, b, (a + b) / 2, x):
                moments(-b, -a, -v, probabilities(-b, -a, -v))
            yield dict(format=fmt.name, field=start >> fmt.frac_bits, first=str(a),
                       last=str(last), ulp=str(gap), third=str(mean), variance=str(var))


def _transition(index):
    """Return (destination, multiplicity) pairs with denominator four."""
    x = Q(index - 1, 1024)
    code = BF16.round(x)
    candidate = BF16.decode(code)
    if candidate == x:
        return ((index - 1, 4),)
    direction = 1 if candidate < x else -1
    neighbor = BF16.decode(code + (-direction if code & BF16.sign else direction))
    a, b = sorted((candidate, neighbor))
    weights = probabilities(a, b, x)
    moments(a, b, x, weights)
    result = []
    for destination, prob in zip((a, b), weights):
        unit, mult = 1024 * destination, 4 * prob
        require(unit.denominator == mult.denominator == 1, "invalid transition grid")
        result.append((int(unit), int(mult)))
    return tuple(result)


def _check_state(t, state):
    require(all(type(m) is int and m > 0 for m in state.values()), "invalid mass")
    require(sum(state.values()) == 4**t, "mass lost")
    total = sum(w * mass for w, mass in state.items())
    require(total == (1024 - t) * 4**t, "biased SGD step")
    return Q(total, 1024 * 4**t)


def sgd():
    delta = -pow2(-10)
    one = BF16.round(1)
    require(BF16.decode(one + 1) - 1 == pow2(-7), "upward spacing")
    require(1 - BF16.decode(one - 1) == pow2(-8), "downward spacing")
    require(set(_transition(1024)) == {(1020, 1), (1024, 3)}, "first step")
    state, transitions = {1024: 1}, {}
    deterministic = master = Q(1)
    for t in range(1025):
        mean = _check_state(t, state)
        require(deterministic == 1 and master == mean, "SGD trace")
        if t % 64 == 0:
            digest = sha256()
            for weight, mass in sorted(state.items()):
                digest.update(f"{weight} {mass}\n".encode("ascii"))
            yield dict(step=t, states=len(state), minimum=min(state), maximum=max(state),
                       mean=str(mean), distribution=digest.hexdigest())
        if t == 1024:
            require(mean == 0 and len(state) == 1025 and min(state) == -1024
                    and max(state) == 1024, "final distribution")
            require(state[1024] == 3**1024 and state[-1024] == 2**1280,
                    "endpoint path masses")
            break
        deterministic = rn(BF16, deterministic + delta)
        master = rn(FP32, master + delta)
        successor = {}
        for weight, mass in state.items():
            if weight not in transitions:
                transitions[weight] = _transition(weight)
            for new, multiplicity in transitions[weight]:
                successor[new] = successor.get(new, 0) + mass * multiplicity
        state = successor


def window(small, large, floor):
    if not 0 < small <= large or floor <= 0:
        raise ValueError("invalid magnitudes or floor")
    return Q(floor, small), Q(FP16.decode(FP16.inf - 1), large)


def windows():
    for low, high in ((-24, -15), (-21, 10), (-30, 10), (-31, 10),
                      (-24, 15), (-24, 16), (-40, -35), (3, 30)):
        small, large = pow2(low), pow2(high)
        for floor in (-24, -14):
            limit = pow2(floor)
            left, right = window(small, large, limit)
            # Bracket both ends before enumerating the admissible powers.
            require(pow2(-64) < min(left, right) <= max(left, right) < pow2(64),
                    "scale search too narrow")
            valid = [k for k in range(-64, 65)
                     if pow2(k) * small >= limit and pow2(k) * large <= 65504]
            yield dict(low=low, high=high, floor=floor, minimum=str(left),
                       maximum=str(right), powers=[min(valid), max(valid)] if valid else [])


def scaling():
    smallest = FP16.decode(1)
    normal = FP16.decode(FP16.unit)
    require((smallest, normal) == (pow2(-24), pow2(-14)), "FP16 floors")
    require(window(smallest, pow2(-15), normal) == (1024, 2146435072), "window")
    require(window(smallest, 65504, smallest) == (1, 1), "singleton scale")
    # Every eligible significand at k=10 runs from 2^-14 through 2^-5.
    # Generate independently of the FP16 decoder, including finer-than-subnormal g.
    checked = 0
    for i in range(9 * 1024 + 1):
        exponent, offset = divmod(i, 1024)
        g = (1024 + offset) * pow2(exponent - 34)
        for k in range(10, 31):
            scale = 1 << k
            code = FP16.round(g * scale)
            require(FP16.classify(code) == "normal", "scaled class")
            stored = FP16.decode(code)
            require(stored == scale * g, "scaled mantissa")
            require(rn(FP32, stored / scale) == g, "unscale")
            require(code == 1024 * (k - 9) + i, "exponent shift")
            checked += 1
    for g, original, scale in ((3 * pow2(-25), pow2(-23), 1024),
                               (pow2(-25), 0, 2048)):
        for sign in (1, -1):
            require(rn(FP16, sign * g) == sign * original, "unscaled rounding")
            saved = rn(FP16, sign * g * scale)
            require(rn(FP32, saved / scale) == sign * g, "recovered gradient")
    # A finer FP32 significand lands on an exact tie for every allowed k.
    fine = smallest + pow2(-35)
    require(rn(FP32, fine) == fine, "counterexample must be FP32 exact")
    for k in range(10, 31):
        restored = rn(FP32, rn(FP16, fine * (1 << k)) / (1 << k))
        require(fine - restored == pow2(-35), "missing precision obstruction")
    large = pow2(10)
    pair = pow2(-21)
    require(window(pair, large, smallest) == (Q(1, 8), Q(2047, 32)), "feasible pair")
    require(window(pair, large, normal) == (128, Q(2047, 32)), "normal collapse")
    require(rn(FP16, pair) == pair and rn(FP16, large) == large, "scale one")
    for e in (-30, -31):
        left, right = window(pow2(e), large, smallest)
        require(left > right, "subnormal floor collapse")
    for g in (large, pair, pow2(-30), pow2(-31)):
        require(rn(BF16, g) == g and BF16.classify(BF16.round(g)) == "normal",
                "unscaled BF16 representation")
    # With gradual underflow, nonzero finite rounding uses strict midpoint limits.
    require(FP16.round(pow2(-25)) == 0 and FP16.round(65520) == FP16.inf,
            "endpoint ties")
    require(rn(FP16, 63 * pow2(-30)) == smallest and rn(FP16, 63 * large) == 64512,
            "nonzero outside the conservative envelope")
    require(pow2(-25) / pow2(-31) > Q(65520, large), "true RTNE collapse")
    return checked


def reduce_terms(fmt, terms, *, compensate):
    total = correction = Q(0)
    for term in terms:
        y = rn(fmt, term - correction) if compensate else term
        new = rn(fmt, total + y)
        if compensate:
            correction = rn(fmt, rn(fmt, new - total) - y)
        total = new
    return total


def reductions():
    for fmt in (BF16, FP16, FP32):
        one = fmt.round(1)
        term = (fmt.decode(one + 1) - 1) / 2
        # The parenthesisations of (1, term, term) differ by one upward ULP.
        left = rn(fmt, rn(fmt, 1 + term) + term)
        right = rn(fmt, 1 + rn(fmt, term + term))
        require(left == 1 and right == 1 + 2 * term, "nonassociativity")
        for count, cancel in ((256, False), (256, True), (1, True)):
            step = term if count == 256 else term / 2
            terms = [Q(1)] + [step] * count + ([-Q(1)] if cancel else [])
            exact = sum(terms)
            naive = reduce_terms(fmt, terms, compensate=False)
            kahan = reduce_terms(fmt, terms, compensate=True)
            if fmt is not FP32:
                require(reduce_terms(FP32, terms, compensate=False) == exact,
                        "wide accumulation")
            require(naive == 1 - int(cancel), "naive accumulation")
            require(kahan == (exact if count == 256 else 0), "Kahan result")
            yield dict(format=fmt.name, count=count, term=str(step), cancel=cancel,
                       exact=str(exact), naive=str(naive), kahan=str(kahan))
