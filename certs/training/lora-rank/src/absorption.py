"""Single-round binary arithmetic and rank-one absorption witnesses."""

from fractions import Fraction

# Fraction bits and unbiased normal exponent range.
_FORMATS = {"bf16": (7, -126, 127), "fp16": (10, -14, 15)}


def round_binary(x, fmt):
    """Round an int or Fraction to nearest, ties to even, with gradual underflow.

    Return a Fraction (both zeros coincide). Raise OverflowError if the
    nearest result would be infinite. No wider floating-point round precedes
    this one, even when x lies just to one side of a midpoint.
    """
    if type(fmt) is not str or fmt not in _FORMATS:
        raise ValueError("unknown binary format")
    if type(x) not in (int, Fraction):
        raise TypeError("expected an int or Fraction")
    if x == 0:
        return Fraction(0)
    bits, emin, emax = _FORMATS[fmt]
    magnitude = abs(Fraction(x))
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if exponent > emax + 1:
        raise OverflowError("binary overflow")
    # The bit-length difference can overestimate floor(log2(magnitude)) by one.
    if exponent > emin and magnitude < Fraction(2) ** exponent:
        exponent -= 1
    quantum = Fraction(2) ** (max(exponent, emin) - bits)
    result = round(magnitude / quantum) * quantum
    if result >= 1 << (emax + 1):
        raise OverflowError("binary overflow")
    return -result if x < 0 else result


def examples():
    """Exact integer claims with a cancellation in each base dot product."""
    return [
        {
            "kind": "absorption",
            "format": fmt,
            "w0": [[h, h], [-h, -h]],
            "a": [[1, -1]],
            "b": [[1], [-1]],
            "x": [1, -1],
            "delta": [[1, -1], [-1, 1]],
            "merged": [[h, h], [-h, -h]],
            "base_y": [0, 0],
            "exact_y": [2, -2],
            "merged_y": [0, 0],
            "fused_y": [2, -2],
        }
        for fmt, h in (("bf16", 1024), ("fp16", 8192))
    ]


def _vector(values, n):
    return (type(values) is list and len(values) == n
            and all(type(v) is int for v in values))


def verify(record):
    """Verify a 2×2 rank-one integer example, including rounded execution."""
    matrices = {"w0": (2, 2), "a": (1, 2), "b": (2, 1),
                "delta": (2, 2), "merged": (2, 2)}
    vectors = {"x", "base_y", "exact_y", "merged_y", "fused_y"}
    keys = set(matrices) | vectors | {"kind", "format"}
    if type(record) is not dict or record.keys() != keys or record["kind"] != "absorption":
        raise ValueError("invalid absorption record")
    for key, (m, n) in matrices.items():
        rows = record[key]
        if type(rows) is not list or len(rows) != m or not all(_vector(r, n) for r in rows):
            raise ValueError(f"invalid {key} matrix")
    if not all(_vector(record[key], 2) for key in vectors):
        raise ValueError("invalid absorption vector")

    def rnd(value):
        try:
            return round_binary(value, record["format"])
        except OverflowError as exc:
            raise ValueError("nonfinite operation in witness") from exc

    def dot(row, x):
        # Multiply and add separately in the target format.
        total = 0
        for weight, value in zip(row, x):
            total = rnd(total + rnd(weight * value))
        return total

    w, a, b, x = record["w0"], record["a"], record["b"], record["x"]
    delta = [[row[0] * v for v in a[0]] for row in b]
    if record["delta"] != delta or any(0 in row for row in delta):
        raise ValueError("expected four nonzero rank-one update entries")
    if any(rnd(v) != v for row in w + a + b + [x] + delta for v in row):
        raise ValueError("input or update is already rounded")
    exact = [[u + v for u, v in zip(row, update)] for row, update in zip(w, delta)]
    merged = [[rnd(v) for v in row] for row in exact]
    if merged != w or record["merged"] != merged:
        raise ValueError("incomplete absorption")

    base_y = [sum(u * v for u, v in zip(row, x)) for row in w]
    exact_y = [sum(u * v for u, v in zip(row, x)) for row in exact]
    merged_y = [dot(row, x) for row in merged]
    ax = [dot(a[0], x)]
    fused_y = [rnd(dot(row, x) + dot(factor, ax)) for row, factor in zip(w, b)]
    if base_y == exact_y or merged_y != base_y or fused_y != exact_y:
        raise ValueError("expected total loss after merging and exact recovery when separate")
    if (record["base_y"], record["exact_y"], record["merged_y"], record["fused_y"]) != (
            base_y, exact_y, merged_y, fused_y):
        raise ValueError("incorrect output claim")
