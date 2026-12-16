"""Check sharp accumulator limits and nearest-grid error certificates."""

import json
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def extrema(bits, kind):
    # Differences of two complete integer intervals have no holes.
    half = 1 << (bits - 1)
    if kind == "centered":
        activations = range(1 - 2 * half, 2 * half)
        weights = range(-15, 16)
    else:
        activations = range(-half, half)
        weights = range(-8, 8) if kind == "signed" else range(16)
    # Sweep all attainable single-product values, independently of the generator.
    low = high = 0
    for w in weights:
        row = [w * a for a in activations]
        low, high = min(low, min(row)), max(high, max(row))
    return low, high


def verify_limit(r, extremes):
    require(set(r) == {"bits", "kind", "width", "low", "high", "safe", "operands",
                       "total", "wrap"}, "limit fields")
    numbers = [r[k] for k in r if k not in ("kind", "operands")] + r["operands"]
    require(all(type(x) is int for x in numbers), "integer record")
    low, high = extremes
    require((r["low"], r["high"]) == extremes, "product range")
    width, k = r["width"], r["safe"]
    sign = 1 << (width - 1)
    require(k >= 0 and -sign <= k * low <= k * high < sign, "unsafe prefix")

    u, q, za, z = r["operands"]
    half = 1 << (r["bits"] - 1)
    require(-half <= u < half and -half <= za < half, "activation range")
    require(0 <= q <= 15 and 0 <= z <= 15, "weight range")
    if r["kind"] != "centered":
        require(za == 0 and z == (8 if r["kind"] == "signed" else 0), "offsets")
    dot = (k + 1) * (q - z) * (u - za)
    require(dot == r["total"] and not -sign <= dot < sign, "sharpness")
    masked = dot & ((1 << width) - 1)
    wrapped = int.from_bytes(masked.to_bytes(width // 8, "little"), "little", signed=True)
    require(wrapped == r["wrap"], "wrap")


def limits():
    ranges = {(b, t): extrema(b, t)
              for b, t in product((8, 16), ("signed", "unsigned", "centered"))}
    expected = {(b, t, w) for b, t in ranges for w in (16, 32, 64)}
    safe = {}
    faults = 0
    for line in (Path(__file__).parent / "data/limits.jsonl").read_text("ascii").splitlines():
        r = json.loads(line)
        key = r["bits"], r["kind"], r["width"]
        require(key in expected and key not in safe, "unexpected or repeated limit")
        extremes = ranges[key[:2]]
        verify_limit(r, extremes)
        safe[key] = r["safe"]
        for field, delta in (("safe", 1), ("safe", -1), ("low", 1), ("high", -1),
                             ("total", 1), ("wrap", -1)):
            try:
                verify_limit({**r, field: r[field] + delta}, extremes)
            except ValueError:
                faults += 1
            else:
                raise ValueError(f"surviving {field} mutation at {key}")
    require(safe.keys() == expected, "missing limits")
    for bits in (8, 16):
        for group in (32, 64, 128):
            require(group <= safe[bits, "centered", 32], "centered group too large")
            # Each term in the expanded correction is bounded by G * 15 * half.
            require(4 * group * 15 * (1 << (bits - 1)) < 2**31, "correction intermediate")
        require(1024 * 1_000_000 <= safe[bits, "centered", 64], "scaled sum too large")
    print(f"limits={len(safe)} mutations_rejected={faults} "
          f"W4A8_int32_safe_K={tuple(safe[8, t, 32] for t in ('signed','unsigned','centered'))}")


def nearest(x, step, zero):
    code = round(x / step + zero)
    require(0 <= code <= 15, "saturation required")
    return (code - zero) * step


def grid():
    # Eight subdivisions per grid interval, including every tie and both ends.
    cases = ties = 0
    for zero, step, i in product(range(16), (F(1, 7), F(3, 8), F(100, 3)), range(121)):
        x = (F(i, 8) - zero) * step
        restored = nearest(x, step, zero)
        err = abs(x - restored)
        require(2 * err <= step, "nearest-grid envelope")
        require((2 * err == step) == (i % 8 == 4), "sharp half-step")
        if i % 8 == 4:
            require((restored / step + zero) % 2 == 0, "tie parity")
            ties += 1
        cases += 1
    # A saturated code cannot provide an unconditional half-step bound.
    for x in (F(-1), F(16)):
        try:
            nearest(x, F(1), 0)
        except ValueError:
            clipped = max(0, min(15, round(x)))
            require(abs(x - clipped) > F(1, 2), "clipping obstruction")
        else:
            raise ValueError("out-of-range code accepted")
    print(f"grid_points={cases} tight_ties={ties}")


def outlier(zero):
    # Symmetric absmax or unsigned positive range anchored at zero.
    levels = 15 - zero
    block = [F(1 + i % levels, levels) * (-1 if zero and i % 2 else 1)
             for i in range(32)]
    baseline = block * 4
    row = baseline.copy()
    index = 32 + levels - 1
    require(row[index] == 1, "outlier location")
    row[index] *= 100

    def quantize(xs, size):
        steps, decoded = [], []
        for start in range(0, len(xs), size):
            chunk = xs[start:start + size]
            step = max(map(abs, chunk)) / levels
            decoded_chunk = [nearest(x, step, zero) for x in chunk]
            error = max(abs(a - b) for a, b in zip(chunk, decoded_chunk))
            require(2 * error <= step, "block infinity norm")
            steps.append(step)
            decoded.extend(decoded_chunk)
        return steps, decoded

    base_step = F(1, levels)
    require(quantize(baseline, 128) == ([base_step], baseline), "baseline tensor")
    require(quantize(baseline, 32) == ([base_step] * 4, baseline), "baseline groups")
    tensor, coarse = quantize(row, 128)
    groups, local = quantize(row, 32)
    require(tensor == [base_step * 100], "tensor inflation")
    require(groups == [base_step, 100 * base_step, base_step, base_step], "group inflation")
    for i, x in enumerate(row):
        require(coarse[i] == (x if i == index else 0), "tensor collapse")
        require(local[i] == (0 if i != index and i // 32 == 1 else x), "group collapse")
    print(f"outlier_z={zero} step={base_step}->{tensor[0]} "
          f"tensor_zeroed={coarse.count(0)} group_zeroed={local.count(0)}")


if __name__ == "__main__":
    limits()
    grid()
    outlier(8)
    outlier(0)
