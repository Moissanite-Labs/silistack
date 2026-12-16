"""Check every product and posterior using integer IEEE encoding searches."""

import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Grid:
    """Count exact units of the smallest positive subnormal."""

    def __init__(self, bits):
        self.block, self.one = {16: (1024, 0x3C00), 32: (8388608, 0x3F800000)}[bits]
        self.scale = self.units(self.one)

    def units(self, code):
        exponent, fraction = divmod(code, self.block)
        if exponent == 0:
            return fraction
        return (self.block + fraction) << (exponent - 1)

    def nearest(self, n, d):
        require(0 <= n <= d and d > 0, "outside encoding domain")
        target = n * self.scale
        low, high = 0, self.one + 1
        while low + 1 < high:
            mid = (low + high) // 2
            if self.units(mid) * d <= target:
                low = mid
            else:
                high = mid
        offset = 2 * target - d * (self.units(low) + self.units(high))
        if offset > 0 or (offset == 0 and low % 2):
            return high
        return low

    def times(self, a, b):
        return self.nearest(self.units(a) * self.units(b), self.scale**2)

    def complement(self, code):
        return self.nearest(self.scale - self.units(code), self.scale)

    def ppb(self, code, n, d):
        if code is None or n == 0:
            return None
        return (10**9 * d * self.units(code)) // (self.scale * n) - 10**9


def replay(bits):
    g = Grid(bits)
    for k in (0, 1, g.block - 1, g.one - 2, g.one - 1):
        midpoint = g.units(k) + g.units(k + 1)
        require(g.nearest(midpoint, 2 * g.scale) == k + k % 2, "bad tie rounding")

    beta = g.nearest(1, 10000)
    alpha = g.complement(beta)
    product = g.one
    variance = supplied = 0
    n = d = 1
    for t in range(1, 1001):
        # Exact product n/d. The posterior is (d_prev - n_prev)/(d - n)
        # since the beta denominator cancels the factor d/d_prev.
        previous = d - n
        n *= 9999
        d *= 10000
        gap = d - n
        require(0 < n < d, "exact product outside (0,1)")
        if t >= 2:
            require(0 < 10000 * previous < gap, "exact posterior outside (0,beta)")

        top = g.times(beta, variance)
        product = g.times(product, alpha)
        variance = g.complement(product)
        direct = g.nearest(g.units(top), g.units(variance)) if variance else None

        small = g.times(beta, supplied)
        supplied = g.nearest(gap, d)
        alternate = g.nearest(g.units(small), g.units(supplied))

        if bits == 16:
            require(product == g.one and variance == top == 0, "expected 0/0")
            require((alternate == 0) == (t <= 3), "wrong underflow interval")
            if t in (2, 3):
                require(small == 0 and supplied > 0, "underflow witness lost")
        else:
            require(0 < product < g.one and variance > 0, "binary32 saturation")
            require((direct == 0) == (t == 1), "unexpected posterior collapse")
            if t == 1000:
                require(product != g.nearest(n, d), "product drift missing")
                require(direct != g.nearest(previous, gap), "posterior drift missing")

        if t in {1, 2, 3, 4, 10, 100, 500, 1000}:
            fields = dict(alpha=alpha, beta=beta, abar=product, variance=variance,
                          posterior=direct, supplied_variance=supplied,
                          supplied_numerator=small, supplied_posterior=alternate)
            row = {k: None if v is None else v.to_bytes(bits // 8, "big").hex()
                   for k, v in fields.items()}
            row.update(bits=bits, t=t, abar_ppb=g.ppb(product, n, d),
                       posterior_ppb=g.ppb(direct, previous, gap),
                       supplied_posterior_ppb=g.ppb(alternate, previous, gap))
            yield row


def unique_fields(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate field")
    return result


def validate(rows, reference):
    require(len(rows) == len(reference), "wrong drift record count")
    for index, (actual, wanted) in enumerate(zip(rows, reference), start=1):
        require(type(actual) is dict and actual.keys() == wanted.keys(),
                f"invalid fields in row {index}")
        for key, expected in wanted.items():
            value = actual[key]
            require(type(value) is type(expected) and value == expected,
                    f"row {index} disagrees on {key}")


def mutations(rows):
    yield rows[1:]
    yield rows + [rows[0]]
    yield rows[::-1]
    yield [dict(rows[0], t=True), *rows[1:]]
    for index, row in enumerate(rows):
        for field, value in row.items():
            if isinstance(value, str):
                corrupted = format(int(value, 16) ^ 1, "x").zfill(len(value))
            else:
                corrupted = 0 if value is None else value + 1
            altered = rows.copy()
            altered[index] = {**row, field: corrupted}
            yield altered


def main():
    path = Path(__file__).resolve().parents[1] / "data" / "drift.jsonl"
    rows = [json.loads(line, object_pairs_hook=unique_fields)
            for line in path.read_text(encoding="ascii").splitlines()]
    expected = list(replay(16)) + list(replay(32))
    validate(rows, expected)
    rejected = 0
    for bad in mutations(rows):
        try:
            validate(bad, expected)
        except ValueError:
            rejected += 1
        else:
            raise RuntimeError("accepted a corrupted drift record")
    print(f"drift PASS steps=2x1000 checkpoints={len(rows)} mutations={rejected} "
          f"binary16_underflow=2,3 binary32_final_ppb="
          f"{rows[-1]['abar_ppb']},{rows[-1]['posterior_ppb']}")


if __name__ == "__main__":
    main()
