"""Produce exact update traces by rounding rational significands."""

from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
from struct import pack


@cache
def power(exponent):
    return Fraction(2) ** exponent


@dataclass(frozen=True)
class Binary:
    width: int
    fraction: int

    @property
    def bias(self):
        return (1 << (self.width - self.fraction - 2)) - 1

    @cache
    def decode(self, word):
        high, tail = divmod(word, 1 << self.fraction)
        sign, exponent = divmod(high, 2 * (self.bias + 1))
        mantissa = tail + ((1 << self.fraction) if exponent else 0)
        scale = power(max(exponent, 1) - self.bias - self.fraction)
        return (-mantissa if sign else mantissa) * scale

    def encode(self, value):
        """Round finite rationals within range, retaining signed underflow."""
        if not value:
            return 0
        sign = int(value < 0) << (self.width - 1)
        value = abs(value)
        index = value.numerator.bit_length() - value.denominator.bit_length()
        if power(index) > value:
            index -= 1
        exponent = max(index + self.bias, 1)
        scaled = value / power(exponent - self.bias - self.fraction)
        q, r = divmod(scaled.numerator, scaled.denominator)
        if 2 * r > scaled.denominator or (2 * r == scaled.denominator and q & 1):
            q += 1
        implicit = 1 << self.fraction
        if q == 2 * implicit:
            exponent += 1
            q = implicit
        if exponent > 2 * self.bias:
            raise OverflowError("outside the finite test domain")
        if q < implicit:
            exponent = 0
        return sign | (exponent << self.fraction) | (q % implicit)


MASTER = Binary(32, 23)


def run(name, low, start, gradient, rate, steps):
    # With constant nonzero gradient and zero epsilon, sqrt(v_hat) = |g|.
    delta = rate * gradient / abs(gradient)
    stored = start
    master = MASTER.encode(low.decode(start))
    stalls = 0
    trace = sha256()
    for _ in range(steps):
        new = low.encode(low.decode(stored) - delta)
        stalls += int(new == stored)
        stored = new
        master = MASTER.encode(MASTER.decode(master) - delta)
        trace.update(pack(">HI", stored, master))
    return {
        "format": name, "start": start, "gradient": str(gradient),
        "eta": str(rate), "steps": steps, "delta_bits": low.encode(delta),
        "direct": stored, "stalls": stalls, "master": master,
        "refreshed": low.encode(MASTER.decode(master)),
        "truth": str(low.decode(start) - steps * delta),
        "trace_sha256": trace.hexdigest(),
    }


def records(name, low):
    least = low.decode(1)
    for polarity in (1, -1):
        for g in (Fraction(3, 4), Fraction(-3, 4)):
            yield run(name, low, low.encode(polarity * Fraction(5, 4)), g,
                      power(-13), 4096)
            if polarity * g < 0:
                yield run(name, low, low.encode(polarity * 3 * least), g,
                          least / 4, 4096)
        edge = power(1 - low.bias)
        for x in (least, edge - least, edge, Fraction(1), 1 + power(-low.fraction)):
            start = low.encode(polarity * x)
            for direction in (-1, 1):
                gap = abs(low.decode(start + direction) - polarity * x)
                g = Fraction(-3 * polarity * direction, 4)
                for quarter in (1, 2, 3):
                    yield run(name, low, start, g, gap * quarter / 4, 1)


if __name__ == "__main__":
    for label, fmt in (("bf16", Binary(16, 7)), ("fp16", Binary(16, 10))):
        for row in records(label, fmt):
            print(json.dumps(row, sort_keys=True, separators=(",", ":")))
