"""Exact binary formats. TF32 codes are packed in the low 19 bits."""

from fractions import Fraction


class GeometryError(ArithmeticError):
    """A bit pattern or its arithmetic interpretation failed validation."""


def pow2(e):
    return Fraction(1 << e) if e >= 0 else Fraction(1, 1 << -e)


class BinaryFormat:
    def __init__(self, name, exp_bits, frac_bits):
        self.name = name
        self.exp_bits = exp_bits
        self.frac_bits = frac_bits
        self.bias = (1 << (exp_bits - 1)) - 1
        self.emin = 1 - self.bias
        self.emax = self.bias
        self.unit = 1 << frac_bits
        self.sign = 1 << (exp_bits + frac_bits)
        self.inf = self.sign - self.unit

    def classify(self, code):
        if type(code) is not int or not 0 <= code < 2 * self.sign:
            raise ValueError("code outside format")
        mag = code & (self.sign - 1)
        if mag < self.unit:
            return "subnormal" if mag else "zero"
        if mag < self.inf:
            return "normal"
        return "infinity" if mag == self.inf else "nan"

    def decode(self, code):
        """Return a finite dyadic. Both signed zeros map to Fraction(0)."""
        if type(code) is not int or not 0 <= code < 2 * self.sign:
            raise ValueError("code outside format")
        exponent, sig = divmod(code & (self.sign - 1), self.unit)
        if exponent == (1 << self.exp_bits) - 1:
            raise ValueError("nonfinite code has no rational value")
        if exponent:
            sig += self.unit
        else:
            exponent = 1
        if code & self.sign:
            sig = -sig
        shift = exponent - self.bias - self.frac_bits
        return Fraction(sig << shift) if shift >= 0 else Fraction(sig, 1 << -shift)

    def round(self, x, *, negative_zero=False):
        """Encode an exact real with nearest-even ties and overflow to infinity."""
        if type(x) not in (Fraction, int):
            raise TypeError("expected an integer or Fraction")
        n, d = x.numerator, x.denominator
        if not n:
            return self.sign if negative_zero else 0
        sign = self.sign if n < 0 else 0
        n = abs(n)

        # Find floor(log2(n/d)) without converting the ratio to a float.
        e = n.bit_length() - d.bit_length()
        below = n < (d << e) if e >= 0 else (n << -e) < d
        if below:
            e -= 1
        if e > self.emax:
            return sign | self.inf
        e = max(e, self.emin)
        shift = self.frac_bits - e
        if shift >= 0:
            n <<= shift
        else:
            d <<= -shift
        q, r = divmod(n, d)
        if 2 * r > d or (2 * r == d and q & 1):
            q += 1
        # q includes the hidden bit. A carry can cross a binade or overflow.
        return sign | ((e - self.emin) * self.unit + q)


BF16 = BinaryFormat("BF16", 8, 7)
FP16 = BinaryFormat("FP16", 5, 10)
TF32 = BinaryFormat("TF32", 8, 10)
FP32 = BinaryFormat("FP32", 8, 23)


def narrow(word, fmt, *, truncate=False):
    """Narrow an FP32 word, quieting NaNs and retaining the high payload bits."""
    if fmt not in (BF16, TF32) or type(word) is not int or not 0 <= word < 1 << 32:
        raise ValueError("expected an FP32 word and a BF16 or TF32 destination")
    shift = 23 - fmt.frac_bits
    high = word >> shift
    if (word & 0x7FFFFFFF) > 0x7F800000:
        return high | (fmt.unit >> 1)
    if truncate:
        return high
    return (word + (1 << (shift - 1)) - 1 + (high & 1)) >> shift


# Independent counts, smallest subnormal exponent, largest significand and
# its binary scale exponent. Class order follows increasing unsigned magnitude.
_SPECS = {
    BF16: ((2, 254, 65024, 2, 254), -133, 255, 120),
    FP16: ((2, 2046, 61440, 2, 2046), -24, 2047, 5),
    TF32: ((2, 2046, 520192, 2, 2046), -136, 2047, 117),
}
_KINDS = ("zero", "subnormal", "normal", "infinity", "nan")


def _equal(actual, expected, label, code):
    if actual != expected:
        raise GeometryError(f"{label} at {code:#x}: got {actual}, expected {expected}")


def _finite(fmt, code, value, index, denominator):
    # The reference index is a running sum of ULPs in minimum-subnormal units.
    _equal(value.numerator * denominator, index * value.denominator, "grid", code)
    _equal(fmt.round(value, negative_zero=code == fmt.sign), code, "round trip", code)


def _boundaries(fmt, code, residues, convert):
    """Compare both narrowing operations to interval decisions at each edge."""
    shift = FP32.frac_bits - fmt.frac_bits
    base = code << shift
    for low in residues:
        word = base | low
        if (word & 0x7FFFFFFF) > FP32.inf:
            truncated = nearest = code | (1 << (fmt.frac_bits - 1))
        else:
            truncated = code
            twice = low * 2
            width = 1 << shift
            nearest = code + int(twice > width or (twice == width and code % 2))
        _equal(convert(word, fmt), nearest, "RTNE", word)
        _equal(convert(word, fmt, truncate=True), truncated, "truncation", word)


def _verify_format(fmt):
    counts, quantum, last_sig, last_shift = _SPECS[fmt]
    _equal(2 * fmt.sign, sum(counts), "code count", 0)
    denominator = 1 << -quantum
    bound = Fraction(1, last_sig + 1)
    _equal(fmt.decode(1), pow2(quantum), "minimum", 1)
    _equal(fmt.decode(fmt.inf - 1), last_sig << last_shift, "maximum", fmt.inf - 1)

    aligned = fmt in (BF16, TF32)
    shift = FP32.frac_bits - fmt.frac_bits
    half = 1 << (shift - 1)
    residues = (0, 1, half - 1, half, half + 1, 2 * half - 1)
    total = dict.fromkeys(_KINDS, 0)
    midpoints = 0
    # The first normal interval uses the same step as the subnormals.
    # At each subsequent power of two, double the step before advancing.
    width = counts[1] // 2 + 1
    for sign in (0, fmt.sign):
        index, step = 0, 1
        for mag in range(fmt.sign):
            code = sign | mag
            kind = fmt.classify(code)
            total[kind] += 1
            if aligned:
                _boundaries(fmt, code, residues, narrow)
            if mag >= fmt.inf:
                _equal(kind, "infinity" if mag == fmt.inf else "nan", "special", code)
                try:
                    fmt.decode(code)
                except ValueError:
                    continue
                raise GeometryError(f"nonfinite {code:#x} decoded as rational")

            expected = ("subnormal" if mag else "zero") if mag < width else "normal"
            _equal(kind, expected, "class", code)
            offset = mag % width
            if mag and offset == 0:
                if mag > width:
                    step *= 2
                # Half a step over the binade minimum bounds the relative
                # error for normal inputs rounded to finite results.
                _equal(Fraction(step, 2 * index), bound, "unit roundoff", code)

            # Probe both sides of a tie with non-dyadics at every transition,
            # including signed underflow and the threshold for overflow.
            if offset in (0, width - 1):
                for thirds in (1, 2):
                    scaled = 3 * index + thirds * step
                    x = Fraction(-scaled if sign else scaled, 3 * denominator)
                    _equal(fmt.round(x), code + (thirds == 2), "thirds", code)

            value = fmt.decode(code)
            _finite(fmt, code, value, -index if sign else index, denominator)
            midpoint = 2 * index + step
            tie = Fraction(-midpoint if sign else midpoint, 2 * denominator)
            _equal(fmt.round(tie), code + (mag & 1), "midpoint", code)
            midpoints += 1
            if aligned:
                embedded = FP32.round(value, negative_zero=code == fmt.sign)
                _equal(embedded, code << shift, "FP32 encoding", code)
                _equal(FP32.decode(code << shift), value, "exact embedding", code)
                _equal(FP32.decode((code << shift) | half), tie, "embedded tie", code)
            index += step

    _equal(tuple(total.values()), counts, "classification counts", 0)
    _equal(midpoints, sum(counts[:3]), "finite midpoints", 0)
    return dict(total, codes=sum(counts), midpoints=midpoints,
                aligned=midpoints if aligned else 0,
                boundary_words=sum(counts) * len(residues) if aligned else 0,
                unit_roundoff=str(bound))


def verify():
    result = {fmt.name: _verify_format(fmt) for fmt in _SPECS}
    _equal((TF32.emin, TF32.emax), (FP32.emin, FP32.emax), "exponents", 0)
    _equal(TF32.frac_bits, FP16.frac_bits, "precision", 0)
    ratio = Fraction(result["BF16"]["unit_roundoff"]) / Fraction(result["TF32"]["unit_roundoff"])
    _equal(ratio, 8, "unit roundoff ratio", 0)
    return result


def mutations():
    """Demand rejection of faulty values and alternative narrowing algorithms."""
    def reject(validator, *args):
        try:
            validator(*args)
        except GeometryError:
            return 1
        raise GeometryError("undetected geometry mutation")

    detected = 0
    for fmt, (_, quantum, _, _) in _SPECS.items():
        denominator = 1 << -quantum
        _finite(fmt, 1, fmt.decode(1), 1, denominator)
        detected += reject(_finite, fmt, 1, Fraction(0), 1, denominator)
        detected += reject(_finite, fmt, fmt.sign | 1, fmt.decode(1), -1, denominator)
        detected += reject(_finite, fmt, fmt.unit, fmt.decode(fmt.unit - 1), fmt.unit, denominator)
    for fmt in (BF16, TF32):
        shift = FP32.frac_bits - fmt.frac_bits
        half = 1 << (shift - 1)

        def chop(word, dst, *, truncate=False):
            return word >> shift

        def ties_up(word, dst, *, truncate=False):
            return (word + (0 if truncate else half)) >> shift

        def round_on_chop(word, dst, *, truncate=False):
            return narrow(word, dst)

        detected += reject(_boundaries, fmt, 1, (half,), chop)
        detected += reject(_boundaries, fmt, 2, (half,), ties_up)
        detected += reject(_boundaries, fmt, fmt.inf, (1,), chop)
        detected += reject(_boundaries, fmt, fmt.inf - 1, (half + 1,), round_on_chop)
    return detected
