"""Exact certificates. No imports from the verifier and no hardware arithmetic."""
from fractions import Fraction as F
import hashlib
import json
import struct


def check(condition, message):
    if not condition:
        raise ValueError(message)


MAX = (448, 57344)
LAST = (126, 123)
FORMAT = ("E4M3", "E5M2")
OUTSIDE, OVERFLOW, FLUSH = 256, 512, 1024


def point(code, fmt):
    """Positive finite lattice, with one virtual successor for rounding."""
    bits, bias = ((3, 7), (2, 15))[fmt]
    exponent, mantissa = divmod(code, 1 << bits)
    if exponent:
        mantissa += 1 << bits
    return mantissa * F(2) ** (max(exponent, 1) - bias - bits)


GRID = tuple(tuple(point(i, f) for i in range(LAST[f] + 2)) for f in range(2))


def decode(byte, fmt):
    code = byte & 127
    sign = "-" if byte & 128 else ""
    if fmt and code == 124:
        return sign + "Inf"
    if code > LAST[fmt]:
        return sign + "NaN"
    return sign + str(GRID[fmt][code])


def quant(value, fmt, sat, sign=0):
    """Nearest of the two bracketing rationals. Keep the sign of exact zero."""
    grid = GRID[fmt]
    last = LAST[fmt]
    flags = sign << 7
    if value > grid[last]:
        flags |= OUTSIDE
        if 2 * value > grid[last] + grid[last + 1] or (
                2 * value == grid[last] + grid[last + 1] and last % 2):
            flags |= OVERFLOW
            return flags | (last if sat else last + 1)
        return flags | last
    if value <= grid[1] / 2:
        return flags | (FLUSH if value else 0)
    lo, hi = 0, last
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if grid[mid] < value:
            lo = mid
        else:
            hi = mid
    left, right = value - grid[lo], grid[hi] - value
    upper = left > right or (left == right and lo % 2 == 1)
    return flags | (hi if upper else lo)


def finite32(bits):
    """Magnitude of a finite binary32 bit pattern as a rational."""
    exponent, mantissa = divmod(bits & 0x7fffffff, 1 << 23)
    check(exponent < 255, "non-finite operand")
    if exponent:
        mantissa += 1 << 23
    return mantissa * F(2) ** (max(1, exponent) - 150)


def normal32(value):
    """Round an exact positive rational in the binary32 normal range."""
    check(value > 0, "expected a positive binary32 witness")
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < F(2) ** exponent:
        exponent -= 1
    check(-126 <= exponent <= 127, "binary32 normal range")
    unit = F(2) ** (exponent - 23)
    significand = round(value / unit)  # Fraction rounds ties to even.
    # Addition also carries a rounded significand of 2**24 into the exponent.
    bits = ((exponent + 126) << 23) + significand
    check(0x00800000 <= bits < 0x7f800000, "binary32 normal result")
    return unit * significand, bits


def reciprocal(fmt):
    # s is the divisor, i.e. the inverse of the delayed multiplier at margin 0.
    previous_max = (3136, 401408)[fmt]
    s, s_bits = normal32(F(previous_max, (448, 57344)[fmt]))
    inv, inv_bits = normal32(1 / s)
    check(s == 7 and inv == F(9586981, 1 << 26), "reciprocal of seven")
    # Choose a midpoint whose even neighbour is below it.
    midpoint = (F(25, 16), F(13, 8))[fmt]
    x, x_bits = normal32(s * midpoint)
    quotient, div_bits = normal32(x / s)
    product, mul_bits = normal32(x * inv)
    check(x / s == quotient == midpoint, "exact division at midpoint")
    check(product - quotient == F(1, 1 << 23), "one binary32 ulp above tie")
    div_code = quant(quotient, fmt, 0)
    mul_code = quant(product, fmt, 0)
    check(div_code == (0x3c, 0x3e)[fmt] and mul_code == div_code + 1,
          "reciprocal multiplication changes the FP8 code")
    return {"previous_max": previous_max, "margin": 0, "x": x_bits,
            "s": s_bits, "inv_s": inv_bits, "quotient": div_bits,
            "product": mul_bits, "div_code": div_code, "mul_code": mul_code,
            "exact_quotient": str(quotient), "unrounded_product": str(x * inv)}


def lattice(fmt, probes):
    grid, last = GRID[fmt], LAST[fmt]
    entries = [decode(b, fmt) for b in range(256)]
    check(grid[1] == F(1, (512, 65536)[fmt]) and grid[last] == MAX[fmt], "range")
    check(entries[128] == "-0" and entries[0] == "0", "signed zero")
    check([i for i, s in enumerate(entries) if s.endswith("NaN")] ==
          ([125, 126, 127, 253, 254, 255] if fmt else [127, 255]), "NaNs")
    check([i for i, s in enumerate(entries) if s.endswith("Inf")] ==
          ([124, 252] if fmt else []), "infinities")
    rows = []
    for lo in range(last + 1):
        a, b = grid[lo:lo + 2]
        check(a < b and quant(a, fmt, 0) == lo, "finite round trip")
        tie = (a + b) / 2
        centre = normal32(tie)[1]
        check(finite32(centre) == tie, "midpoint representation")
        for sign in range(2):
            sat, nonsat = [], []
            for offset in (-1, 0, 1):
                operand = centre + offset
                probes.add(operand | (sign << 31))
                value = finite32(operand)
                upper = offset > 0 or (offset == 0 and lo % 2 == 1)
                expected = lo + int(upper)
                clipped = quant(value, fmt, 1, sign)
                unbounded = quant(value, fmt, 0, sign)
                check((clipped & 255) == (sign * 128 + min(last, expected))
                      and (unbounded & 255) == sign * 128 + expected, "tie parity")
                check(bool(unbounded & OVERFLOW) == (expected > last), "overflow edge")
                sat.append(clipped)
                nonsat.append(unbounded)
            rows.append([lo, sign, str(tie), centre, sat, nonsat])
            probes.add((normal32(a)[1] if a else 0) | (sign << 31))
    for sign in (0, 1):
        top = normal32(grid[last])[1] | sign << 31
        probes.update((top - 1, top, top + 1))
    check((grid[last] + grid[last + 1]) / 2 == (464, 61440)[fmt], "last tie")
    return {"decode": entries, "transition_columns": [
        "lower_magnitude_code", "sign", "midpoint_magnitude", "midpoint_binary32_magnitude",
        "sat_below_at_above", "nonsat_below_at_above"], "transitions": rows}


def scale(peak, fmt, margin):
    check(peak >= 0 and type(margin) is int and margin >= 0, "invalid history")
    return F(MAX[fmt], peak * (1 << margin)) if peak else F(1)


def delayed(fmt, probes):
    # For any positive peak P and any m >= 0 the two positive coefficients
    # cancel. Multiplying the headroom inequality by this scale preserves it.
    for p in (1, F(3, 7), 4096):
        for m in (0, 1, 4, 12, 127):
            edge = p * (1 << m)
            factor = scale(p, fmt, m)
            check(factor > 0 and edge * factor == MAX[fmt], "headroom identity")
            check(quant(edge * factor, fmt, 0) == LAST[fmt], "inclusive edge")
    spike = []
    for m in (0, 1):
        factor = scale(7, fmt, m)
        y = 10 * factor
        sat, nonsat = quant(y, fmt, 1), quant(y, fmt, 0)
        if not m:
            check(sat == 768 + LAST[fmt] and nonsat == sat + 1, "spike overflow")
        else:
            check(nonsat == sat and sat < 128 and GRID[fmt][sat] == y, "spike absorbed")
        probes.add(normal32(y)[1])
        spike.append({"margin": m, "history_max": 7, "next": 10, "scale": str(factor),
                      "scaled": str(y), "sat": sat, "nonsat": nonsat})

    # One spike followed by H+1 quiet samples. The scale sees only past entries.
    h, k = 5, 6
    past = [1] * h + [1 << k]
    fresh = scale(1, fmt, 0)
    step = GRID[fmt][1] / fresh
    sample = 16 * step
    records = []
    for t in range(1, h + 2):
        peak = max(past[-h:])
        factor = scale(peak, fmt, 0)
        spacing = GRID[fmt][1] / factor
        check(spacing / step == ((1 << k) if t <= h else 1), "stale resolution")
        y = sample * factor
        word = quant(y, fmt, 0)
        check(word == (FLUSH if t <= h else quant(16 * GRID[fmt][1], fmt, 0)),
              "stale flush")
        probes.add(normal32(y)[1])
        records.append([t, peak, str(factor), str(spacing), word])
        past.append(1)
    return {"spike": spike, "stale": {"H": h, "k": k, "baseline": 1,
            "sample": str(sample), "columns": ["lag", "peak", "scale", "input_step", "word"],
            "records": records}}


def masking(probes):
    factor = scale(4096, 0, 0)
    step = GRID[0][1] / factor
    half = step / 2
    check(half == F(1, 112) and quant(half * factor, 0, 0) == FLUSH, "zero tie")
    counterexample = 3 * step / 4
    check(half < counterexample < step and quant(counterexample * factor, 0, 0) == 1,
          "below one step can survive")
    for v in (half, counterexample, step):
        probes.add(normal32(v * factor)[1])

    # The worst relative error in [a,b] occurs at the midpoint. All adjacent
    # finite normal pairs satisfy (b-a)/(b+a) <= 1/17, with equality at 8:9.
    grid = GRID[0]
    errors = [(b - a) / (b + a) for a, b in zip(grid[8:126], grid[9:127])]
    check(max(errors) == F(1, 17), "normal relative error")
    blocks = []
    lost = kept = 0
    worst = F(0)
    for j in range(4):
        values = [F((448, 272, 320, 240, 384, 400, 128, 192)[i % 8], 1 << (16 + j))
                  for i in range(128)]
        if not j:
            values[0] = F(4096)
        local = scale(max(values), 0, 0)
        rows = []
        for i, x in enumerate(values):
            sign = i % 2
            whole_word = quant(x * factor, 0, 0, sign)
            block_word = quant(x * local, 0, 0, sign)
            if x != 4096:
                check(x < half and whole_word == FLUSH + 128 * sign, "tensor flush")
                lost += 1
            if j:
                check(8 <= (block_word & 127) <= 126 and grid[8] <= x * local <= 448,
                      "normal block")
                restored = grid[block_word & 127] / local
                worst = max(worst, abs(restored - x) / x)
                kept += 1
            for y in (x * local, x * factor):
                exact, bits = normal32(y)
                check(exact == y, "dyadic block fixture")
                probes.add(bits | (sign << 31))
            rows.append([str(-x if sign else x), whole_word, block_word])
        blocks.append({"scale": str(local), "samples": rows})
    check((lost, kept, worst) == (511, 384, F(1, 17)), "masking totals")
    return {"B": 128, "tensor_scale": str(factor), "first_step": str(step),
            "zero_through": str(half), "surviving_below_step": str(counterexample),
            "normal_pair_error_bounds": list(map(str, errors)),
            "flushed_small_entries": lost, "preserved_in_clean_blocks": kept,
            "worst_clean_relative_error": str(worst),
            "columns": ["input", "tensor_word", "block_word"], "blocks": blocks}


def traces():
    # Each observation is (current amax, one magnitude in that tensor, sign).
    for fmt in range(2):
        for m in (0, 1):
            yield fmt, m, 3, 7, [(10, 10, 0), (7, 1, 1)] + [(0, 0, 0)] * 4 + [(9, 9, 1)]
        yield fmt, 0, 5, 1, [(64, 64, 0)] + [(1, 1, 0)] * 6
        # With a unit scale these include ordinary and upper-bound ties.
        peak = MAX[fmt]
        yield fmt, 0, 8, peak, [(x, x, i % 2) for i, x in
                                enumerate((17, 19, 18, 22, peak, (464, 61440)[fmt]))]
        yield fmt, 0, 1, peak, [(peak + 1, peak + 1, 0)]
        for h, m in ((1, 0), (3, 1), (16, 4), (31, 7), (256, 12)):
            samples = []
            for i in range(1031):
                amax = (i * 7919 + i * i * 23 + 17) % 1000003
                magnitude = (amax, amax // 2, 0, 1, amax // 37, amax // 401)[i % 6]
                samples.append((amax, min(magnitude, amax), i % 2))
            yield fmt, m, h, 1 << 20, samples
    # Slightly above 400. Dropping the remainder creates a false tie.
    yield 0, 0, 1, 1048563, [(936217, 936217, 0)] * 17


def history():
    fixtures = list(traces())
    data = bytearray(struct.pack("<2I", 0x48535431, len(fixtures)))
    for fmt, m, h, seed, samples in fixtures:
        data.extend(struct.pack("<5I", fmt, m, h, len(samples), seed))
        past = [seed] * h
        ring = past.copy()
        for t, (amax, x, sign) in enumerate(samples):
            peak = max(past[-h:])
            check(max(ring) == peak and 0 <= x <= amax <= 1 << 20, "ring invariant")
            factor = scale(peak, fmt, m)
            value = x * factor
            sat = quant(value, fmt, 1, sign)
            non = quant(value, fmt, 0, sign)
            if peak and amax <= peak << m:
                check(value <= MAX[fmt] and sat == non and not (non & (OUTSIDE | OVERFLOW)),
                      "guaranteed safe history")
            data.extend(struct.pack("<8I", amax, x, sign, peak, factor.numerator,
                                    factor.denominator, sat, non))
            ring[t % h] = amax
            past.append(amax)
    return data


def answers(bits):
    sign = bits >> 31
    mag = bits & 0x7fffffff
    if mag > 0x7f800000:
        return [127 | (sign << 7)] * 4
    if mag == 0x7f800000:
        return [768 + sign * 128 + last + delta for last in LAST for delta in (1, 0)]
    value = finite32(bits)
    result = []
    for fmt in range(2):
        non = quant(value, fmt, 0, sign)
        sat = quant(value, fmt, 1, sign) if non & OVERFLOW else non
        result.extend((non, sat))
    return result


def batch(probes, witnesses):
    for w in witnesses:
        probes.update(w[k] for k in ("x", "s", "inv_s", "quotient", "product"))
    for mag in (0, 1, 0x007fffff, 0x00800000, 0x7f7fffff, 0x7f800000, 0x7f800001,
                0x7fc00000, 0x7fffffff):
        probes.update((mag, mag | (1 << 31)))
    # Stratify across every high half-word, then mix full-width patterns
    # with a denser sample around both formats' normal ranges.
    inputs = sorted(probes) + [i << 16 for i in range(65536)]
    state = 0x8eac35b1
    count = 196613
    while len(inputs) < count:
        state = (1664525 * state + 1013904223) & 0xffffffff
        if state & 0x4000:
            inputs.append(state)
        else:
            exponent = 108 + ((state >> 23) % 40)
            inputs.append((state & 0x807fffff) | (exponent << 23))
    out = bytearray(struct.pack("<2I", 0x46503831, count))
    for bits in inputs:
        out.extend(struct.pack("<5I", bits, *answers(bits)))
    for w in witnesses:
        out.extend(struct.pack("<7I", *(w[k] for k in (
            "x", "s", "inv_s", "quotient", "product", "div_code", "mul_code"))))
    return out


def serial(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def files(tables):
    probes = set()
    yield "lattice.json", serial({FORMAT[f]: lattice(f, probes) for f in range(2)})
    witnesses = [reciprocal(f) for f in range(2)]
    yield "scaling.json", serial({
        "delayed": {FORMAT[f]: delayed(f, probes) for f in range(2)},
        "masking": masking(probes), "reciprocal": dict(zip(FORMAT, witnesses))})
    tables["history.bin"] = history()
    tables["batch.bin"] = batch(probes, witnesses)
    metadata = {name: {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
                for name, raw in tables.items()}
    metadata["history.bin"]["traces"] = struct.unpack_from("<I", tables["history.bin"], 4)[0]
    metadata["history.bin"]["steps"] = sum(len(trace[-1]) for trace in traces())
    metadata["batch.bin"]["rows"] = struct.unpack_from("<I", tables["batch.bin"], 4)[0]
    metadata["batch.bin"]["policies"] = 4
    yield "streams.json", serial(metadata)


def certificates(tables=None):
    sums = []
    for name, data in files({} if tables is None else tables):
        path = "certificates/" + name
        sums.append(hashlib.sha256(data).hexdigest() + "  " + path + "\n")
        yield path, data
    yield "SHA256SUMS", "".join(sums).encode("ascii")


def compare(directory, generated):
    for name, expected in generated:
        with open(directory + "/" + name, "rb") as f:
            check(f.read() == expected, "certificate mismatch in " + name)


def verify():
    compare(".", certificates())
    print("PASS exact regeneration, all certificates and SHA256SUMS identical")


if __name__ == "__main__":
    verify()
