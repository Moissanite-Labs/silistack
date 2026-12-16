"""Exact traffic and arithmetic for single-query content scoring."""

from fractions import Fraction

# Heads, grouped heads, head width, latent width, rotary width, hidden width.
GEOMETRIES = (
    (128, 8, 128, 512, 64, 7168),
    (64, 8, 128, 512, 64, 8192),
    (48, 6, 96, 384, 48, 4608),
    (32, 8, 128, 256, 64, 4096),
    (32, 4, 64, 256, 32, 2048),
    (32, 1, 128, 512, 64, 4096),  # grouped storage wins
    (16, 4, 128, 64, 32, 2048),
    (16, 4, 64, 64, 32, 1024),    # FLOP tie at one token
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def costs(h, d, c, b, hidden, mode, length):
    """Return (FLOPs, bytes) pairs. Count each MAC as two FLOPs."""
    if mode == "folded":
        common = hidden + length * (c + h)
        full = (2 * h * d * (hidden + length * (c + 1)),
                b * (common + h * d * (hidden + c + 2 * length)))
        latent = (2 * h * c * (hidden + length), b * (common + h * c * hidden))
        return full, latent
    # Start from q. The query projection is common and excluded here.
    spill = int(mode == "spill")
    common = h * d * (c + 1) + length * (c + h)
    full = 2 * h * d * length * (c + 1), b * (common + 2 * length * h * d)
    latent = 2 * h * c * (length + d), b * (common + 2 * spill * h * c)
    return full, latent


def thresholds(h, d, c, b, hidden, mode):
    # The two costs have different units. Require strict improvement in both.
    if mode == "folded":
        extra_macs = hidden * (c - d)
        extra_words = extra_macs - d * c
    else:
        extra_macs = d * c
        extra_words = 2 * c if mode == "spill" else 0
    flops = max(1, extra_macs // (d * c + d - c) + 1)
    traffic = max(1, extra_words // (2 * d) + 1)

    def higher_intensity(length):
        (fm, bm), (fa, ba) = costs(h, d, c, b, hidden, mode, length)
        return fm * ba > fa * bm

    # FM*BA - FA*BM has a negative constant and positive leading coefficient
    # on this domain, hence exactly one positive root.
    (fm, bm), (fa, ba) = costs(h, d, c, b, hidden, mode, 0)
    require(fm * ba < fa * bm
            and d * (c + 1) * (c + h) > c * (c + h + 2 * h * d),
            "geometry outside intensity domain")
    low, high = 0, 1
    while not higher_intensity(high):
        high *= 2
    while high - low > 1:
        mid = (low + high) // 2
        if higher_intensity(mid):
            high = mid
        else:
            low = mid
    return dict(flops=flops, bytes=traffic, joint=max(flops, traffic),
                materialized_higher_intensity=high)


def records():
    for h, g, d, c, r, hidden in GEOMETRIES:
        for b in (1, 2, 4):
            for mode in ("local", "spill", "folded"):
                first = thresholds(h, d, c, b, hidden, mode)
                full, latent = costs(h, d, c, b, hidden, mode, first["joint"])
                yield dict(
                    kind="cache", heads=h, groups=g, width=d, latent=c,
                    rotary=r, scalar_bytes=b, hidden=hidden, mode=mode,
                    cache_bytes=[2 * b * h * d, 2 * b * g * d, b * (c + r)],
                    factors=[str(Fraction(2 * n * d, c + r)) for n in (h, g)],
                    first=first, intensity_at_joint=[
                        str(Fraction(*full)), str(Fraction(*latent))])


def verify(row):
    h, g, d, c, r, b, hidden, mode = (row[k] for k in (
        "heads", "groups", "width", "latent", "rotary", "scalar_bytes",
        "hidden", "mode"))
    require(min(h, g, d, c, r, b, hidden) > 0 and h % g == 0 and r % 2 == 0
            and mode in ("local", "spill", "folded"), "invalid geometry")
    byte_counts = [(d + d) * n * b for n in (h, g)] + [b * c + b * r]
    require(row["cache_bytes"] == byte_counts, "cache bytes")
    for n, ratio in zip(byte_counts[:2], row["factors"], strict=True):
        require(n == Fraction(ratio) * byte_counts[2], "compression factor")

    def evaluate(length):
        # Count each operator and its transfers separately from the formulas.
        read = length * c
        if mode == "folded":
            read += hidden
            full_weights = h * (hidden * d + d * c)
            latent_weights = h * hidden * c
            full_setup = 2 * h * hidden * d
            latent_setup = 2 * h * hidden * c
        else:
            read += h * d
            full_weights = latent_weights = h * d * c
            full_setup = 0
            latent_setup = 2 * h * d * c
        spill = int(mode == "spill")
        write = length * h
        bm = b * (full_weights + read + length * h * d + write + length * h * d)
        ba = b * (latent_weights + read + spill * h * c + write + spill * h * c)
        fm = full_setup + h * (length * (2 * c * d) + length * (2 * d))
        fa = latent_setup + h * length * (2 * c)
        return fm - fa, bm - ba, Fraction(fm, bm), Fraction(fa, ba)

    def tests(length):
        f, m, im, ia = evaluate(length)
        return dict(flops=f > 0, bytes=m > 0, joint=f > 0 and m > 0,
                    materialized_higher_intensity=im > ia)

    first = row["first"]
    require(first.keys() == tests(1).keys(), "missing threshold")
    for name, length in first.items():
        require(length >= 1 and tests(length)[name]
                and (length == 1 or not tests(length - 1)[name]),
                "nonminimal threshold " + name)
    *_, im, ia = evaluate(first["joint"])
    require([str(im), str(ia)] == row["intensity_at_joint"], "intensity")


def mutations():
    count = 0
    for row in records():
        verify(row)
        for field, key, delta in (
                ("cache_bytes", 2, 1), ("factors", 1, "0"),
                ("first", "bytes", -1), ("first", "flops", 1),
                ("first", "joint", -1),
                ("first", "materialized_higher_intensity", 1),
                ("intensity_at_joint", 0, "1/7")):
            target = row[field]
            original = target[key]
            target[key] = original + delta if isinstance(delta, int) else delta
            try:
                verify(row)
            except ValueError:
                count += 1
            else:
                raise ValueError("undetected cost mutation")
            finally:
                target[key] = original
    return count
