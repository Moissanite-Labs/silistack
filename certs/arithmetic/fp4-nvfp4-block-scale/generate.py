"""Write deterministic rational witnesses and a byte-for-byte checksum manifest."""

import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def magnitude(code, mantissa_bits, bias):
    """Decode a finite magnitude with gradual underflow."""
    exponent, fraction = divmod(code, 1 << mantissa_bits)
    significand = (1 if exponent else 0) + F(fraction, 1 << mantissa_bits)
    return significand * F(2) ** (max(1, exponent) - bias)


FP4 = tuple(magnitude(i, 1, 1) for i in range(8))
E4M3 = tuple(magnitude(i, 3, 7) for i in range(127))
E8M0 = tuple(F(2) ** (i - 127) for i in range(255))


def lattice():
    for code in range(16):
        sign = "-" if code >= 8 else ""
        yield {"format": "e2m1", "code": code, "value": sign + str(FP4[code % 8])}
    for fmt, levels in (("e4m3", E4M3), ("e8m0", E8M0)):
        for code, level in enumerate(levels):
            yield {"format": fmt, "code": code, "value": str(level)}
        yield {"format": fmt, "code": len(levels), "value": "nan"}


def nearest(x, levels):
    return min(range(len(levels)), key=lambda i: (abs(x - levels[i]), i % 2))


def encode(x):
    return nearest(abs(x), FP4) + (8 if x < 0 else 0)


def ties():
    step = F(1, 1 << 80)
    probes = {F(0), step, F(7)}
    for left, right in zip(FP4, FP4[1:]):
        midpoint = (left + right) / 2
        probes.update((midpoint - step, midpoint, midpoint + step))
    for x in sorted(probes | {-p for p in probes}):
        yield {"x": str(x), "code": encode(x)}


def binary32(x):
    """Round a rational to a finite binary32 word and its exact dyadic value."""
    a = abs(x)
    exponent = a.numerator.bit_length() - a.denominator.bit_length()
    if a < F(2) ** exponent:
        exponent -= 1
    exponent = max(exponent, -126)
    unit = F(2) ** (exponent - 23)
    ticks = a / unit
    count, remainder = divmod(ticks.numerator, ticks.denominator)
    if 2 * remainder > ticks.denominator or (2 * remainder == ticks.denominator and count % 2):
        count += 1

    # Include the leading bit in count. It carries naturally into the
    # exponent field, including at the subnormal-to-normal transition.
    bits = ((exponent + 126) << 23) + count
    if bits >= 255 << 23:
        raise ValueError("binary32 overflow")
    if x < 0:
        bits |= 1 << 31
        count = -count
    return f"{bits:08x}", count * unit


def flips():
    # Scaling by a quarter is exact for normal operands without underflow.
    # Put x in the subnormal range so the first rounding loses a low bit.
    small = (2**23 + F(10, 3)) * F(2) ** -149
    scales = (small, F(3, 5), F(7, 3), F(1, 3), F(7, 3), F(1, 3), F(7, 3))
    for i, scale in enumerate(scales):
        scale_bits, stored_scale = binary32(scale)
        for sign in (1, -1):
            x = sign * scale * (FP4[i] + FP4[i + 1]) / 2
            x_bits, stored_x = binary32(x)
            quotient_bits, quotient = binary32(stored_x / stored_scale)
            yield {
                "x": str(x), "scale": str(scale),
                "exact_code": encode(x / scale), "x_bits": x_bits,
                "scale_bits": scale_bits, "quotient_bits": quotient_bits,
                "rounded_code": encode(quotient),
            }


def store_scale(ideal, policy):
    if policy in ("exact16", "exact32"):
        return None, ideal
    levels = E8M0 if policy == "mx32" else E4M3
    if ideal > levels[-1]:
        raise ValueError("scale outside finite lattice")
    if policy in ("mx32", "ceil16"):
        code = next(i for i, value in enumerate(levels) if value >= ideal)
    elif policy in ("nv16", "near16"):
        code = nearest(ideal, levels)
    else:
        raise ValueError("unknown scale policy")
    return code, levels[code]


def errors(x, y):
    residuals = [abs(a - b) for a, b in zip(x, y)]
    return {
        "mse": str(sum(r * r for r in residuals) / len(x)),
        "linf": str(max(residuals)),
    }


def quantize(block, policy, global_scale):
    ideal = max(map(abs, block)) / (6 * global_scale)
    code, scale = store_scale(ideal, policy)
    factor = global_scale * scale
    nibbles = [encode(a / factor) if factor else 0 for a in block]
    packed = bytes(low | (high << 4) for low, high in zip(nibbles[::2], nibbles[1::2]))
    decoded = [(-factor if c >= 8 else factor) * FP4[c % 8] for c in nibbles]
    row = {
        "ideal": str(ideal), "scale": str(scale), "code": code,
        "packed": packed.hex(), **errors(block, decoded),
    }
    return row, decoded


def tensor(name, policy, values):
    x = list(map(F, values))
    size = int(policy[-2:])
    if not x or len(x) % size:
        raise ValueError("incomplete block")
    peak = max(map(abs, x))
    global_scale = peak / 2688 if policy == "nv16" and peak else F(1)
    blocks, restored = [], []
    for start in range(0, len(x), size):
        block, decoded = quantize(x[start:start + size], policy, global_scale)
        blocks.append(block)
        restored.extend(decoded)
    row = {
        "name": name, "policy": policy, "x": list(map(str, x)),
        "global": str(global_scale), "blocks": blocks, **errors(x, restored),
    }
    return row, restored


def batch(index):
    """Signed rational data with four distinct local peaks and small denominators."""
    denominator = (2, 3, 5, 7)[index % 4]
    for group in range(4):
        divisor = denominator * (1 << ((index + group) % 3))
        peak = 80 + (index + 7 * group) % 17
        yield F((-1) ** (index + group) * peak, divisor)
        for j in range(1, 16):
            k = 16 * group + j
            value = ((index + 1) * k * k + 13 * k + 7 * index**2) % 159 - 79
            yield F(value, divisor)


def impulses(peaks):
    return [value for peak in peaks for value in [peak] + [0] * 15]


def blocks():
    yield tensor("collapse", "exact16", [48] + [1] * 15)[0]
    for name, x in (
        ("isolation", [48] + [1] * 31),
        ("resolution", ([6 * F(1025, 1024)] + [F(1, 2)] * 15) * 2),
    ):
        for policy in ("exact16", "exact32", "mx32", "nv16", "ceil16", "near16"):
            yield tensor(name, policy, x)[0]

    # Overflow without the global factor, smallest normal, smallest positive,
    # exact tie to zero, strict underflow and an all-zero block.
    peaks = [5376, F(3, 16), F(3, 128), F(3, 256), F(3, 1024), 0]
    yield tensor("range", "nv16", impulses(peaks))[0]
    normal = ([100] + [1] * 15 + [-74] + [-1] * 15
              + [1] + [F(1, 2)] * 15 + [-6] + [F(1, 4)] * 15)
    yield tensor("normal", "nv16", normal)[0]
    targets = [3 * (a + b) for a, b in zip(E4M3, E4M3[1:])]
    yield tensor("scale-ties", "near16", impulses(targets))[0]
    for policy in ("mx32", "nv16"):
        yield tensor("zero", policy, [0] * 32)[0]
        for index in range(32):
            yield tensor(f"batch-{index:02d}", policy, batch(index))[0]


def rotate(x):
    """Four stages of butterflies followed by the orthogonal normalization."""
    y = list(map(F, x))
    for stride in (1, 2, 4, 8):
        for start in range(0, 16, 2 * stride):
            for i in range(start, start + stride):
                a, b = y[i], y[i + stride]
                y[i], y[i + stride] = a + b, a - b
    return [a / 4 for a in y]


def rotations():
    for name, peak, rest in (
        ("spike", 48, 0), ("dense", 33, 1), ("adverse", 48, 1), ("negative", 48, -1),
    ):
        x = [peak] + [rest] * 15
        y = rotate(x)
        before, _ = tensor(name, "exact16", x)
        after, decoded = tensor(name, "exact16", y)
        yield {
            "name": name, "x": list(map(str, x)), "y": list(map(str, y)),
            "before": before, "after": after, "restored": list(map(str, rotate(decoded))),
        }


def render():
    files = {}
    for name, records in (
        ("binary32", flips), ("blocks", blocks), ("lattice", lattice),
        ("rotations", rotations), ("ties", ties),
    ):
        lines = [json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                 for row in records()]
        files[name + ".jsonl"] = "".join(lines).encode("ascii")
    manifest = "".join(f"{hashlib.sha256(raw).hexdigest()}  data/{name}\n"
                       for name, raw in files.items())
    files["SHA256SUMS"] = manifest.encode("ascii")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    args = parser.parse_args()
    files = render()
    if args.check:
        if {p.name for p in DATA.glob("*.jsonl")} != set(files) - {"SHA256SUMS"}:
            raise SystemExit("unexpected dataset file list")
        for name, contents in files.items():
            if (DATA / name).read_bytes() != contents:
                raise SystemExit(f"regeneration mismatch in {name}")
        print("deterministic regeneration PASS")
    else:
        DATA.mkdir(exist_ok=True)
        for name, contents in files.items():
            (DATA / name).write_bytes(contents)


if __name__ == "__main__":
    main()
