"""Produce deterministic decimal inputs and scaled reference words for the kernels."""


def inputs():
    high = 1 << 60
    # Singleton ring, simultaneous timing ties, and the upper bounds.
    yield 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0
    yield 1 << 31, 2, 2, 1 << 31, 4, 4, 1024, 49152, high, 1, -high, -2
    yield (1 << 36) - 1, 65536, 256, (1 << 32) - 1, 4096, 65536, 65536, (1 << 32) - 1, *([-high] * 4)
    for i in range(8192):
        # Dense small clusters followed by a coprime stride through 4097..65535.
        ranks = i + 3 if i < 4094 else 4097 + (i - 4094) * 8191 % 61439
        if ranks == 4:
            # The fixed-point terms in the binary32 order witness.
            yield 1 << 32, ranks, 1, 1, 4, 2, 256, 7000, 1 << 25, 1, -(1 << 25), 1
            continue
        if ranks == 8:
            # Whole-step byte budget 7/4096 * 7 * 2^30. Equality at K=3.
            yield 1 << 20, ranks, 3, 49 << 15, 8, 4, 100, 12000, high, high, high, high
            continue
        p = 1 + (982451653 * i + 17) % ((1 << 36) - 1)
        k = 1 + i * 137 % 256
        ns = 1 + i * 1000003 % ((1 << 32) - 1)
        bw = 1 + i * 131 % 4096
        batch = 1 + i * 7 % 64
        length = 1 + i * 65521 % 8192
        rate = 1 + i * 12497 % ((1 << 32) - 1)
        terms = tuple((-1) ** (i >> j & 1) * (high - (i + 1) ** (j + 1)) for j in range(4))
        yield p, ranks, k, ns, bw, batch, length, rate, *terms


def expected(p, n, k, ns, bw, batch, length, rate, *terms):
    states = [p * (local * n + 16 - local) for local in (16, 4, 2, 0)]
    leg = p * (n - 1)
    volumes = [leg * phases for phases in (2, 3, 3 * k, 2 * k + 1)]
    numerator = n * ns * bw + 4 * leg
    denominator = 6 * leg
    overlap_scale = 3 * length * bw
    return (*states, *volumes, numerator, denominator, int(k * denominator > numerator),
            overlap_scale, int(batch * overlap_scale >= rate), sum(terms), sum(terms))


if __name__ == "__main__":
    for case in inputs():
        print(*case, *expected(*case))
