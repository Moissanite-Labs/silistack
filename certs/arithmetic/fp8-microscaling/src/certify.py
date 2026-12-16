"""Regenerate or verify canonical exact certificates without file-derived inputs."""

import argparse
import json
import sys
from fractions import Fraction as Q
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))

from microscale import (BLOCKS, FORMATS, E2M1, E4M3, E5M2, E8M0, MXFP4, NVFP4,
                        BlockFormat, Format, hadamard)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def split_dyadic(q: Q) -> tuple[int, int]:
    """Factor a nonzero dyadic midpoint into an odd coefficient times 2**e."""
    n, d = q.as_integer_ratio()
    check(n != 0 and d & (d - 1) == 0, "invalid midpoint")
    low_bit = abs(n) & -abs(n)
    return n // low_bit, low_bit.bit_length() - d.bit_length()


def rows(fmt: Format):
    for code in range(1 << fmt.width):
        yield "C", fmt.name, code, *fmt.parts(code)
    for mask in ((0, fmt.sign) if fmt.sign else (0,)):
        for i in range(len(fmt.values) - 1):
            lo, hi = mask | i, mask | (i + 1)
            a, b = fmt.decode(lo), fmt.decode(hi)
            mid = (a + b) / 2
            even = fmt.rne(mid)
            check(even in (lo, hi) and even % 2 == 0, "incorrect tie")
            target = (5 * a + 2 * b) / 7
            near, far, p = fmt.sr(target)
            check((near, far) == (lo, hi) and 0 < p < 1, "invalid SR support")
            check((1 - p) * a + p * b == target, "biased SR")
            yield ("T", fmt.name, lo, hi, *split_dyadic(mid), even,
                   p.numerator, p.denominator)


@cache
def lattice() -> bytes:
    return "".join("\t".join(map(str, row)) + "\n"
                   for fmt in FORMATS for row in rows(fmt)).encode("ascii")


def validate_lattice(payload: bytes) -> None:
    check(payload == lattice(), "noncanonical lattice certificate")


@cache
def bounds(fmt: Format, normal: bool) -> dict:
    """Maximize over continuous input intervals, measuring distance in scale units."""
    v = fmt.values
    first = 1 << fmt.mbits
    cells = range(first, len(v) - 1) if normal else range(first)
    absolute, relative = [], []
    for i in cells:
        a, b = v[i:i + 2]
        mid = (a + b) / 2
        err = abs(fmt.decode(fmt.rne(mid)) - mid)
        check(err == (b - a) / 2, "half-step bound")
        absolute.append((err, mid))
        relative.append((err / mid, mid))
    ae, xa = max(absolute)
    re, xr = max(relative)
    return dict(kind="bounds", format=fmt.name, region="normal" if normal else "tiny",
                cells=len(cells), absolute=ae, at_absolute=xa, relative=re, at_relative=xr)


def block_case(spec: BlockFormat, code: int) -> tuple:
    """Pin an exact full-scale extremum. Rotate the other lanes through the cells."""
    fmt, s = spec.element, spec.factor(code)
    v = fmt.values
    xs = [s * v[-1]]
    for i in range(1, spec.size):
        j = (code * (spec.size - 1) + i - 1) % (len(v) - 1)
        p = (Q(1, 2), Q(3, 7), Q(4, 7))[i % 3]
        x = s * ((1 - p) * v[j] + p * v[j + 1])
        xs.append(-x if i % 2 and j else x)
    packed = spec.encode(xs)
    ys = spec.decode(packed)
    check(packed[0] == code and spec.encode(ys) == packed, "block round trip")
    for x, y in zip(xs, ys, strict=True):
        limits = bounds(fmt, abs(x) >= s * v[1 << fmt.mbits])
        check(abs(y - x) <= s * limits["absolute"], "absolute error")
        check(abs(y - x) <= abs(x) * limits["relative"], "relative error")
    # The steps are multiples of the smallest subnormal and p has denominator
    # 2 or 7. Factoring out this unit keeps the certificate integral.
    unit = s * v[1] / 14
    error = squared((x - y) / unit for x, y in zip(xs, ys, strict=True))
    check(error.denominator == 1, "nonintegral error in lattice units")
    return "B", spec.name, code, packed.hex(), error.numerator


@cache
def blocks() -> bytes:
    rows = (block_case(spec, code) for spec in BLOCKS
            for code, scale in enumerate(spec.scale.values) if scale > 0)
    return "".join("\t".join(map(str, row)) + "\n" for row in rows).encode("ascii")


def validate_blocks(payload: bytes) -> None:
    check(payload == blocks(), "noncanonical block certificate")


def squared(xs):
    return sum(x * x for x in xs)


def energy_variance(xs, divisor):
    energies = tuple(x * x / divisor for x in xs)
    mean = sum(energies) / len(xs)
    return squared(x - mean for x in energies) / len(xs)


def smoothing(peak: int, tail: Q, gain: Q = Q(1)) -> dict:
    xs = (Q(peak),) + (tail,) * 31
    hx = hadamard(xs)
    check(hadamard(hx) == tuple(32 * x for x in xs), "inverse transform")
    check(squared(hx) == 32 * squared(xs), "energy identity")
    raw = MXFP4.encode(xs)
    rotated = MXFP4.encode(gain * x for x in hx)
    direct = MXFP4.decode(raw)
    inverse = tuple(x / (32 * gain) for x in hadamard(MXFP4.decode(rotated)))
    before = squared(x - y for x, y in zip(xs, direct, strict=True))
    after = squared(x - y for x, y in zip(xs, inverse, strict=True))
    lost = sum(x != 0 and y == 0 for x, y in zip(xs, direct, strict=True))
    check(after > 0, "expected nonzero residual")
    if tail == 0:
        check(hx == (peak,) * 32 and lost == 0, "one-sparse identity")
        if gain == 1:
            check(before == after, "a pure spike cannot improve")
    else:
        check(lost == 31 and before == 32 * after, "small-tail witness")
    return dict(kind="hadamard", peak=peak, tail=tail, gain=gain, lost=lost,
                raw=raw.hex(), transformed=rotated.hex(), raw_sse=before,
                inverse_sse=after, ratio=before / after,
                raw_energy_variance=energy_variance(xs, 1),
                transformed_energy_variance=energy_variance(hx, 32))


def hazards():
    x = Q(81, 64)
    via = E4M3.decode(E4M3.rne(x))
    direct, twice = (E2M1.decode(E2M1.rne(y)) for y in (x, via))
    check((via, direct, twice) == (Q(5, 4), Q(3, 2), 1), "double rounding")
    yield dict(kind="double_rounding", x=x, via=via, direct=direct, twice=twice)

    peak = Q(49, 8)
    pre = MXFP4.encode([6] + [Q(3, 8)] * 31)
    post = MXFP4.encode([peak] + [Q(7, 16)] * 31)
    fine = NVFP4.encode([peak] + [Q(7, 16)] * 15)
    scales = E8M0.decode(pre[0]), E8M0.decode(post[0]), E4M3.decode(fine[0])
    check(scales == (1, 2, Q(9, 8)), "binning gap")
    check(MXFP4.scale_code(peak, "ocp") == 127, "unexpected reference scale")
    yield dict(kind="headroom", peak=peak, scales=scales,
               minimum_steps=[s / 2 for s in scales], ocp_scale=1)
    lanes = MXFP4.decode(pre)[1], MXFP4.decode(post)[1], NVFP4.decode(fine)[1]
    check(lanes == (Q(1, 2), 0, Q(9, 16)), "adaptive dequantization")
    yield dict(kind="order_reversal", inputs=[Q(3, 8), Q(7, 16)], outputs=lanes,
               before=pre.hex(), after=post.hex(), fine=fine.hex())

    x = 61440
    codes = E4M3.rne(x), E5M2.rne(x, saturate=False), E5M2.rne(x)
    check(codes == (126, 124, 123), "overflow modes")
    yield dict(kind="overflow", x=x, e4_sat=codes[0], e5_over=codes[1], e5_sat=codes[2])
    check(E2M1.rne(Q(5, 4)) == 2 and E2M1.decode(3) == Q(3, 2), "tie forgery")
    yield dict(kind="odd_tie", x=Q(5, 4), valid=2, forged=3)
    for fmt, code in ((E4M3, 127), (E4M3, 255), (E8M0, 255)):
        check(fmt.parts(code)[0] == "nan", "reserved code")
        try:
            fmt.decode(code)
        except ValueError:
            yield dict(kind="reserved", format=fmt.name, code=code, forged="normal")
        else:
            raise ValueError("NaN decoded as finite")


def witnesses():
    for fmt in FORMATS[:-1]:
        for normal in (False, True):
            yield bounds(fmt, normal)
    yield smoothing(5, Q(0))
    yield smoothing(5, Q(0), Q(3, 16))
    yield smoothing(6, Q(2, 31))
    yield from hazards()


def certificates() -> bytes:
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
                   + "\n" for row in witnesses()).encode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="replace certificate files")
    args = parser.parse_args()
    for name, content in (("lattice.tsv", lattice()), ("blocks.tsv", blocks()),
                          ("witnesses.jsonl", certificates())):
        path = ROOT / "data" / name
        if args.write:
            path.write_bytes(content)
        check(path.read_bytes() == content, f"{name} differs from exact regeneration")
        print(name, len(content.splitlines()), "records")


if __name__ == "__main__":
    main()
