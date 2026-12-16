"""Exact round-to-nearest-even witnesses for scaled integer group reductions."""

from fractions import Fraction
from struct import pack, unpack


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rounded(x, bits):
    """Return a finite rational value, identifying both encodings of zero."""
    precision, emin, emax = {16: (11, -14, 15), 32: (24, -126, 127)}[bits]
    n, d = abs(x.numerator), x.denominator
    if not n:
        return Fraction(0)

    # The bit-length difference overestimates floor(log2(n/d)) by at most one.
    exponent = n.bit_length() - d.bit_length()
    if (n << max(0, -exponent)) < (d << max(0, exponent)):
        exponent -= 1
    # The spacing stays constant from the smallest normal down to zero.
    shift = max(exponent, emin) + 1 - precision
    unit_num, unit_den = 1 << max(0, shift), 1 << max(0, -shift)
    quotient, remainder = divmod(n * unit_den, d * unit_num)
    if 2 * remainder > d * unit_num or (2 * remainder == d * unit_num and quotient % 2):
        quotient += 1
    if exponent > emax or (exponent == emax and quotient == 1 << precision):
        raise OverflowError("rounded result is infinite")
    return Fraction((-quotient if x < 0 else quotient) * unit_num, unit_den)


def check_formats():
    # All values decoded here are exactly representable in binary64.
    finite = midpoints = 0
    for sign in (0, 0x8000):
        previous = None
        for code in range(0x7C00):
            x = Fraction(unpack(">e", (sign | code).to_bytes(2, "big"))[0])
            require(rounded(x, 16) == x, "half fixed point")
            finite += 1
            if previous is not None:
                nearest = previous if code % 2 else x
                require(rounded((previous + x) / 2, 16) == nearest, "half tie")
                midpoints += 1
            previous = x

    for bits, power, precision, subnormal_exp in ((16, 16, 11, -24), (32, 128, 24, -149)):
        gap = 1 << (power - precision)
        threshold = (1 << power) - gap // 2
        require(rounded(threshold - 1, bits) == threshold - gap // 2, "largest finite")
        try:
            rounded(threshold, bits)
        except OverflowError:
            pass
        else:
            raise ValueError("missed overflow at the last midpoint")

        # Distinguish values that would coincide after a binary64 conversion.
        tiny = Fraction(1, 1 << 256)
        for base, exponent in ((1, 1 - precision), (0, subnormal_exp)):
            step = Fraction(1, 1 << -exponent)
            tie = base + step / 2
            require(rounded(tie - tiny, bits) == rounded(tie, bits) == base, "lower neighbor")
            require(rounded(tie + tiny, bits) == base + step, "upper neighbor")
    return finite, midpoints


def group(q):
    u, za = [-1] * 32, -2
    w, z = [q] * 32, 9
    dot = sum((a - za) * (b - z) for a, b in zip(u, w))
    raw = sum(a * b for a, b in zip(u, w))
    terms = [-z * sum(u), -za * sum(w), len(u) * za * z]
    require(raw + sum(terms) == dot, "asymmetric dot")
    # Omit each correction independently. Bias is measured in integer units.
    for i, bias in enumerate((-288, -64 * q, 576)):
        faulty_dot = raw + sum(terms[:i] + terms[i + 1:])
        require(faulty_dot - dot == bias != 0, "omitted correction")
    return dot


def fold(groups, bits, cast):
    total = 0
    for dot, scale in groups:
        contribution = cast(dot * cast(scale, bits), bits)
        total = cast(total + contribution, bits)
    return total


def witnesses(cast):
    pos, neg = group(10), group(8)
    require((pos, neg) == (32, -32), "centered integer partials")
    one, tail = (pos, Fraction(1, 32)), (pos, Fraction(1, 1 << 17))
    minus_one = (neg, Fraction(1, 32))
    cases = [
        ([one, tail], 1),
        ([one, tail, minus_one], 0),
        ([one, minus_one, tail], Fraction(1, 4096)),
        ([(pos, Fraction(1, 1 << 24))], Fraction(1, 1 << 19)),
        ([(pos, Fraction(1, 1 << 25))], 0),
        ([(pos, Fraction(1, 1 << 26))], 0),
    ]
    for groups, half in cases:
        exact = sum(dot * scale for dot, scale in groups)
        require(fold(groups, 16, cast) == half, "half reduction")
        require(fold(groups, 32, cast) == exact, "single reduction")
        # Delaying the sole half conversion is exact for these particular totals
        # except 1 + 2^-12, whose correctly rounded half value is 1.
        deferred = 1 if exact == 1 + Fraction(1, 4096) else exact
        require(cast(exact, 16) == deferred, "deferred rounding")
    return len(cases)


def via_struct(x, bits):
    # Only used on small dyadics from the examples. No double rounding here.
    fmt = {16: ">e", 32: ">f"}[bits]
    return Fraction(unpack(fmt, pack(fmt, float(x)))[0])


def mutations():
    def flush(x, bits):
        y = rounded(x, bits)
        return 0 if bits == 16 and abs(y) < Fraction(1, 1 << 14) else y

    def clamp_scale(x, bits):
        if bits == 16 and 0 < x < Fraction(1, 1 << 24):
            return Fraction(1, 1 << 24)
        return rounded(x, bits)

    faulty = [
        flush,
        clamp_scale,
        lambda x, bits: rounded(x, 16),  # narrow both accumulators
        lambda x, bits: rounded(x, 32),  # miss the half additions
    ]
    for cast in faulty:
        try:
            witnesses(cast)
        except ValueError:
            continue
        raise ValueError("undetected rounding fault")
    return len(faulty)


if __name__ == "__main__":
    encodings, ties = check_formats()
    count = witnesses(rounded)
    require(witnesses(via_struct) == count, "independent reductions")
    print(f"binary16 finite={encodings} midpoints={ties} reductions={count} "
          f"omitted_offsets=6 rounding_mutants={mutations()} "
          "left_fold16([1,2^-12,-1])=0 exact=2^-12 half(2^-25)=0")
