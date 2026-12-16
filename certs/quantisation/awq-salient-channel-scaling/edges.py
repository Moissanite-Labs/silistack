"""Exact range comparisons and a binary16 rescaling obstruction."""

import math
import struct
from fractions import Fraction as F


def _require(test):
    if not test:
        raise ValueError("invalid range certificate")


def _half(code):
    """Decode a nonnegative finite binary16 word as a rational."""
    _require(0 <= code < 0x7C00)
    e, f = divmod(code, 1024)
    return F(1024 + f) * F(2) ** (e - 25) if e else F(f, 1 << 24)


def _bits(x):
    """Round a nonnegative rational to binary16, including carries and overflow."""
    _require(x >= 0)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < F(2) ** e:
        e -= 1
    e = max(e, -14)
    significand = round(x * F(2) ** (10 - e))
    return min(0x7C00, (e + 14) * 1024 + significand)


def _packed(x):
    # The half encoder raises on overflow. Use the positive infinity word
    # for the IEEE default result and check it against rational rounding.
    try:
        return struct.pack(">e", float(x))
    except OverflowError:
        return bytes.fromhex("7c00")


def _product(w, x):
    a, b = _packed(w), _packed(x)
    _require(int.from_bytes(a, "big") == _bits(w))
    _require(int.from_bytes(b, "big") == _bits(x))
    return struct.unpack(">e", a)[0] * struct.unpack(">e", b)[0]


def _binary16(c):
    w, x, s = F(c["w"]), F(c["x"]), c["s"]
    lo, hi = F(c["lo"]), F(c["hi"])
    _require(s == 1 << 14)
    for v in (w, x, s, lo, hi):
        _require(v > 0 and _half(_bits(v)) == v)
    _require(str(w * x) == c["wx"])
    _require(str(w * s) == c["scaled_w"] and str(x / s) == c["scaled_x"])
    _require((w * s) * (x / s) == w * x)
    _require(w * s >= 65520 and x / s == F(1, 1 << 25))
    _require(math.isnan(_product(w * s, x / s)))

    # The nonzero finite rounding cell union is the open interval
    # (2^-25, 65520). Adjacent half words certify tight scale endpoints.
    lower = max(F(1, 1 << 25) / w, x / 65520)
    upper = min(F(65520) / w, x * (1 << 25))
    _require(_half(_bits(lo) - 1) <= lower < lo <= hi < upper)
    _require(upper <= _half(_bits(hi) + 1))
    clamp = max(lo, min(s, hi))
    a, b = w * clamp, x / clamp
    _require(str(a) == c["clamped_w"] and str(b) == c["clamped_x"])
    _require(_half(_bits(a)) * _half(_bits(b)) == w * x)
    _require(_product(a, b) == w * x)


def _nearest(y, z):
    # Certify nearest-even membership without calling round.
    d = 2 * abs(y - z)
    return d < 1 or (d == 1 and z % 2 == 0)


def _span(c):
    bits, lo, hi, q = c["bits"], c["low"], c["high"], c["q"]
    _require(bits in (3, 4, 8) and lo <= 0 <= hi and lo < hi)
    _require(2 * q + 2 == 1 << bits)
    sym, ratio = F(c["sym"]), F(c["next_ratio"])
    m = max(-lo, hi)
    _require(sym * q == m)
    _require(sym * ratio * ((1 << bits) - 1) == m and 2 * ratio < 1)
    for name, n in (("matched", 2 * q), ("full", (1 << bits) - 1)):
        step, z = F(c[name]), c["z_" + name]
        _require(step * n == hi - lo and 0 <= z <= n)
        _require(_nearest(-lo / step, z))
        _require(n * step <= 2 * q * sym <= 2 * n * step)
        _require((2 * q * sym == n * step) == (lo == -hi))
        _require((q * sym == n * step) == (lo * hi == 0))
    if lo * hi == 0:
        _require(sym == 2 * F(c["matched"]) and sym > 2 * F(c["full"]))


def verify(case):
    """Validate a certificate without regenerating its expected fields."""
    try:
        _require(type(case) is dict and len(case) == 11)
        kind = case["kind"]
        _require(kind in ("binary16", "span"))
        integers = {"s"} if kind == "binary16" else {
            "bits", "low", "high", "q", "z_matched", "z_full"
        }
        for key, value in case.items():
            if key in integers:
                _require(type(value) is int)
            elif key != "kind":
                _require(type(value) is str and str(F(value)) == value)
        if kind == "binary16":
            _binary16(case)
        else:
            _span(case)
    except (KeyError, ArithmeticError, TypeError) as exc:
        raise ValueError("malformed range certificate") from exc


def sweep(rows):
    ties = scales = samples = 0
    w, x = F(2047, 256), F(1, 2048)
    for code in range(0x7C00):
        v = _half(code)
        above = _half(code + 1) if code < 0x7BFF else F(65536)
        mid = (v + above) / 2
        expected = code + (code & 1)
        _require(_bits(mid) == expected == int.from_bytes(_packed(mid), "big"))
        ties += 1
        if code:
            a, b = _bits(w * v), _bits(x / v)
            _require((0 < a < 0x7C00 and 0 < b < 0x7C00) == (v <= 8192))
            scales += 1

    # Include ties and clipped upper endpoints after zero-point rounding.
    for c in rows:
        if c["kind"] != "span":
            continue
        for name, n in (("sym", c["q"]), ("matched", 2 * c["q"]),
                        ("full", 2 * c["q"] + 1)):
            step, z = F(c[name]), c.get("z_" + name, 0)
            left = -n if name == "sym" else 0
            for t in range(2 * (left - z) - 1, 2 * (n - z) + 2):
                v = t * step / 2
                if c["low"] <= v <= c["high"]:
                    raw = round(v / step) + z
                    code = min(n, max(left, raw))
                    _require(_nearest(v / step, raw - z))
                    _require(2 * abs(v - (code - z) * step) <= step)
                    samples += 1
    return {"binary16_scales": scales, "binary16_ties": ties, "span_samples": samples}


def mutations(rows):
    killed = 0
    for case in rows:
        for key, value in case.items():
            mutant = case.copy()
            if key == "kind":
                mutant[key] = "invalid"
            elif type(value) is int:
                mutant[key] = value + 1
            else:
                mutant[key] = str(F(value) + 1)
            try:
                verify(mutant)
            except ValueError:
                killed += 1
            else:
                raise ValueError(f"surviving range mutation in {key}")
    return killed
