"""Exact binary entropy bounds and a binary32 interval counterexample."""

from fractions import Fraction


def bounds():
    """Enclose both entropies between successive fractions of a bit."""
    denominator = 100_000  # A multiple of both totals
    sources = []
    for m in (5, 4):
        total = 1 << m
        common = total - 1
        # D H = m D - log2(common ** (common D / total)).
        # The odd power exceeds one, so its logarithm cannot be integral.
        power = common ** (common * denominator // total)
        lower = m * denominator - power.bit_length()
        sources.append({
            "frequencies": [common, 1],
            "entropy_lower": lower,
            "entropy_upper": lower + 1,
            "lengths": [1, 1],  # The single Huffman merge joins the two leaves.
            "huffman_bits": 1,
        })
    return {"denominator": denominator, "sources": sources}


def _integer_list(values):
    return type(values) is list and all(type(v) is int for v in values)


def verify_bounds(evidence):
    """Check the power inequalities directly and certify prefix optimality."""
    if type(evidence) is not dict or evidence.keys() != {"denominator", "sources"}:
        raise ValueError("expected entropy bounds for two sources")
    d, sources = evidence["denominator"], evidence["sources"]
    if type(d) is not int or d != 100_000 or type(sources) is not list or len(sources) != 2:
        raise ValueError("wrong precision or source count")
    fields = {"frequencies", "entropy_lower", "entropy_upper", "lengths", "huffman_bits"}
    for row, common in zip(sources, (31, 15)):
        if type(row) is not dict or row.keys() != fields:
            raise ValueError("incomplete source certificate")
        freq, lengths = row["frequencies"], row["lengths"]
        if not _integer_list(freq) or freq != [common, 1]:
            raise ValueError("unexpected source")
        total = sum(freq)
        lo, hi = row["entropy_lower"], row["entropy_upper"]
        if not _integer_list([lo, hi]) or not (0 <= lo < hi <= d and hi == lo + 1):
            raise ValueError("invalid entropy bracket")
        # Clearing denominators gives 2^(D H) = total^D / product(f^(f D / total)).
        product = 1
        for f in freq:
            product *= f ** (f * d // total)
        if not (product << lo) < total ** d < (product << hi):
            raise ValueError("false entropy bracket")

        # In a two-word prefix code the empty word excludes the other word.
        # Both lengths are thus at least one. Kraft equality at that minimum
        # witnesses attainability, and the positive weights force optimality.
        if not _integer_list(lengths) or lengths != [1, 1]:
            raise ValueError("invalid lengths for the two leaves")
        kraft = sum(Fraction(1, 1 << n) for n in lengths)
        cost = sum(f * n for f, n in zip(freq, lengths))
        bits = row["huffman_bits"]
        if kraft != 1 or type(bits) is not int or bits != Fraction(cost, total):
            raise ValueError("wrong Huffman rate")


def _rn32(value):
    """Round a positive dyadic in [2^-126, 1] to nearest, ties to even."""
    p, q = value.numerator, value.denominator
    exponent = p.bit_length() - q.bit_length()
    if p <= 0 or q & (q - 1) or not -126 <= exponent <= 0 or value > 1:
        raise ValueError("outside the binary32 witness domain")
    scale = 1 << (23 - exponent)
    sig, rem = divmod(p * scale, q)
    if 2 * rem > q or (2 * rem == q and sig & 1):
        sig += 1
    # Adding the fraction field also handles a carry into the exponent.
    bits = ((127 + exponent) << 23) + (sig - (1 << 23))
    return Fraction(sig, scale), bits


def collapse():
    """Take the upper 1/32 of [low, 1) repeatedly without rescaling."""
    low = Fraction(0)
    trace = [0]
    for step in range(1, 25):
        width, _ = _rn32(1 - low)
        offset, _ = _rn32(width * Fraction(31, 32))
        low, bits = _rn32(low + offset)
        trace.append(bits)
        if low == 1:
            return {"frequencies": [31, 1], "symbol": 1, "high_bits": 0x3F800000,
                    "low_bits": trace, "first_equal": step}
    raise ValueError("no interval collapse before 25 symbols")


def verify_collapse(evidence):
    """Derive the exact bit patterns from the width, independently of rounding code."""
    fields = {"frequencies", "symbol", "high_bits", "low_bits", "first_equal"}
    if type(evidence) is not dict or evidence.keys() != fields:
        raise ValueError("incomplete interval certificate")
    freq, trace = evidence["frequencies"], evidence["low_bits"]
    values = [evidence["symbol"], evidence["high_bits"], evidence["first_equal"]]
    one = 0x3F800000
    if not _integer_list(freq) or freq != [31, 1] or not _integer_list(trace):
        raise ValueError("invalid interval source or trace")
    if not _integer_list(values) or values != [1, one, 5]:
        raise ValueError("wrong upper interval or collapse time")

    # Widths 2^(-5i) and offsets 31 * 2^(-5i-5) are exact for i = 0..4.
    # Below one, each unit in the bit pattern denotes 2^-24 on [1/2, 1).
    expected = [0] + [one - (1 << (24 - 5 * i)) for i in range(1, 5)]
    # The fifth addition gives 1 - 2^-25, exactly halfway between the
    # odd predecessor and the even endpoint. The first four widths are positive.
    if trace != expected + [one]:
        raise ValueError("incorrect binary32 endpoint")
