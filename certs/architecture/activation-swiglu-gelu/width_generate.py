"""Construct bias-free parameter and projection work budgets."""

from fractions import Fraction


def rows():
    # The last three budgets exercise exact halfway cases.
    widths = (256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 3584, 4096,
              4608, 5120, 6144, 6656, 7168, 8192, 9216, 10240, 12288, 16384)
    shapes = [(d, 4 * d) for d in widths] + [(512, 1536 + 3 * m // 4)
                                            for m in (64, 128, 256)]
    for d, dense in shapes:
        target = Fraction(2 * dense, 3)
        budget = 2 * dense * d
        for multiple in (64, 128, 256):
            lo, remainder = divmod(2 * dense, 3 * multiple)
            hi = lo + int(bool(remainder))
            near = lo + int(2 * remainder >= 3 * multiple)
            options = {}
            for policy, units in (("floor", lo), ("ceil", hi), ("nearest", near)):
                h = units * multiple
                n = 3 * h * d
                options[policy] = dict(width=h, params=n, flops=2 * n,
                                       delta=n - budget, relative=str(Fraction(n - budget, budget)))
            yield dict(d=d, dense=dense, multiple=multiple, ideal=str(target),
                       ratio=str(target / d), params=budget, flops=2 * budget,
                       aligned=options)
