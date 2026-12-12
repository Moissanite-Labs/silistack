"""Exact round-to-nearest-even certificates for two-class natural-log loss."""

from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
from math import factorial


class InvalidCertificate(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidCertificate(message)


@dataclass(frozen=True)
class Case:
    name: str
    overflow: int
    half_subnormal: Fraction
    peak: int
    gap: int
    fused: int


# Precision includes the hidden bit. The second logit is peak - gap.
FORMATS = {"binary16": (11, 15), "bfloat16": (8, 127)}
CASES = (
    Case("binary16", 65520, Fraction(1, 2**25), 12, 18, 18),
    Case("bfloat16", 511 * 2**119, Fraction(1, 2**134), 89, 93, 93),
)


def verify(case):
    p, emax = FORMATS[case.name]
    emin = 1 - emax
    # Midpoints between the largest finite value and the next power of two,
    # and between zero and the smallest positive subnormal.
    largest = (2**p - 1) * 2**(emax - p + 1)
    require(2 * case.overflow == largest + 2**(emax + 1), "overflow threshold")
    require(2 * case.half_subnormal == Fraction(2)**(emin - p + 1), "zero threshold")

    # After 1/7! each term has ratio at most 1/8 to its predecessor.
    lo = sum(Fraction(1, factorial(i)) for i in range(7))
    hi = lo + Fraction(8, 7 * factorial(7))
    x, d = case.peak, case.gap
    require(0 < x < d < 2**p, "exact integer inputs")
    require(hi**(x - 1) < case.overflow < lo**x, "first integer overflow")
    require(lo**(-d) < case.half_subnormal < hi**(1 - d), "first integer zero")

    # The inequalities fix the rounded exponentials. Decimal supplies only
    # exact operations and exceptional values, with invalid operations untrapped.
    with localcontext() as ctx:
        ctx.traps[InvalidOperation] = False
        peak_weight = Decimal("Infinity")
        # The other logit is negative, so adding its finite weight leaves +inf.
        require((peak_weight / peak_weight).is_qnan(), "unshifted peak probability")
        target_weight = Decimal(0)
        partition = Decimal(1) + target_weight
        require((target_weight / partition).ln() == Decimal("-Infinity"), "log zero")
        fused = x + partition.ln() - (x - d)
        require(fused == case.fused, "fused loss")

    # The exact real loss is d + log(1 + exp(-d)). Its positive correction
    # is strictly below exp(-d), hence below half an ulp at the integer d.
    half_ulp = Fraction(2)**(d.bit_length() - 1 - p)
    require(lo**(-d) < half_ulp and case.fused == d, "correctly rounded loss")


def reduce_losses(tokens):
    kept = [loss for target, loss in tokens if target != -100]
    return sum(kept), len(kept)


def guarded_mean(total, count):
    return None if count == 0 else Fraction(total, count)


def verify_ignored(totals):
    total, count = totals
    require((total, count) == (0, 0), "ignored tokens contributed to the reduction")
    with localcontext() as ctx:
        ctx.traps[InvalidOperation] = False
        require((Decimal(total) / Decimal(count)).is_qnan(), "empty mean must be NaN")
    require(guarded_mean(total, count) is None, "skip the empty update")


def reject(check, altered):
    try:
        check(altered)
    except InvalidCertificate:
        return
    raise RuntimeError(f"mutation survived for {altered}")


def main():
    rejected = 0
    for case in CASES:
        verify(case)
        for altered in (
            replace(case, overflow=case.overflow + 1),
            replace(case, half_subnormal=2 * case.half_subnormal),
            replace(case, peak=case.peak - 1),
            replace(case, peak=case.peak + 1),
            replace(case, gap=case.gap - 1),
            replace(case, gap=case.gap + 1),
            replace(case, fused=case.fused + 1),
        ):
            reject(verify, altered)
            rejected += 1

    ignored = [(-100, 3), (-100, 7)]
    verify_ignored(reduce_losses(ignored))
    mixed = reduce_losses(ignored + [(1, 2), (0, 5)])
    require(mixed == (7, 2) and guarded_mean(*mixed) == Fraction(7, 2), "mixed mask")
    reject(verify_ignored, (0, len(ignored)))
    reject(verify_ignored, (10, 0))
    peaks = ",".join(str(c.peak) for c in CASES)
    gaps = ",".join(str(c.gap) for c in CASES)
    print(f"formats={len(CASES)} first_overflow={peaks} first_zero_gap={gaps} "
          f"all_ignored=NaN mutations_rejected={rejected + 2}")


if __name__ == "__main__":
    main()
