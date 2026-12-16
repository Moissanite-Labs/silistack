"""Check the log, entropy and rounding certificates without the generator."""

from fractions import Fraction as F
from functools import cache
import json
from math import factorial
from pathlib import Path
import sys

DEFAULT = Path(__file__).resolve().parent / "data" / "bounds.json"
LENGTHS = (4097, 5120, 6144, 8192, 10240, 12288, 16384, 32768, 65536, 131072, 262144)
POSITIONS = [2**17 + j for j in (-1, 0, 1, 64, 65, 192)]


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def fields(row, names):
    require(type(row) is dict and set(row) == set(names.split()), "fields")


def array(items, count):
    require(type(items) is list and len(items) == count, "row count")
    return items


def bracket(item, places, low, high, name):
    a, b = array(item, 2)
    for text in (a, b):
        require(type(text) is str and 1 <= len(text) <= 64
                and all(ch in "0123456789/" for ch in text), name)
    left, right = F(a), F(b)
    require(str(left) == a and str(right) == b, name)
    grid = 10**places
    require(grid % left.denominator == 0 and (right - left) * grid == 1, name)
    require(left < low <= high < right, name)
    return left, right


@cache
def mercator(x):
    # -log(1-w) = sum w^j/j. For w <= 1/2 the tail after 96 terms is < 2^-96.
    require(1 <= x <= 2, "log domain")
    w = 1 - F(1, x)
    total = F(0)
    for j in range(96, 0, -1):
        total = w * (F(1, j) + total)
    return total, total + F(1, 2**96)


def log_range(x):
    lower = upper = 0
    while x > 2:
        x *= F(1, 2)
        a, b = mercator(2)
        lower += a
        upper += b
    a, b = mercator(x)
    return lower + a, upper + b


@cache
def decay(gap):
    # Alternating Taylor bounds for exp(-gap/32), then five squarings.
    require(0 < gap < 32, "gap domain")
    x = -F(gap, 32)
    high = sum(x**j / factorial(j) for j in range(29))
    low = high + x**29 / factorial(29)
    require(0 < low < high, "decay")
    grid = 10**36
    for _ in range(5):
        low = F(low**2 * grid // 1, grid)
        high = F(high**2 * grid // 1 + 1, grid)
    return low, high


def check_entropy(interval, n, low=12, high=12):
    # H = ln Z - E[logit], Z = exp(gap) + n - 1.
    a = 1 + (n - 1) * decay(high)[0]
    b = 1 + (n - 1) * decay(low)[1]
    return bracket(interval, 12, low + log_range(a)[0] - high / a,
                   high + log_range(b)[1] - low / b, "entropy")


def check_temperatures(data):
    # For u=log(s) and gap g=12c, bound H'(u)/(1-p) uniformly
    # using p>1/2, g>=12 and g'>=12/5. See the entropy proof.
    b = F(4096, 4095)
    require(4095 < 2**12 and b + 6*(b - F(12, 5)) < 0, "entropy derivative")
    original = check_entropy(data["original_entropy"], 4096)
    previous = 1
    for n, row in zip(LENGTHS, array(data["temperature"], len(LENGTHS))):
        fields(row, "scale log inverse_temperature extended_entropy scaled_entropy")
        s = F(n, 4096)
        require(row["scale"] == str(s), "scale")
        a, b = log_range(s)
        bracket(row["log"], 20, a, b, "log")
        low, high = bracket(row["inverse_temperature"], 20,
                            1 + a * (20 + a) / 100, 1 + b * (20 + b) / 100, "temperature")
        require(low > previous, "temperature order")
        previous = high
        extended = check_entropy(row["extended_entropy"], n)
        scaled = check_entropy(row["scaled_entropy"], n, 12 * low, 12 * high)
        require(0 < scaled[0] < scaled[1] < original[0] < original[1] < extended[0],
                "sharpness")


def decode(bits, width, bias):
    exponent, trailing = divmod(bits, 1 << width)
    require(0 < exponent <= 2 * bias, "normal angle")
    return F((1 << width) + trailing) * F(2)**(exponent - bias - width)


def check_aliases(data):
    require(data["positions"] == POSITIONS and all(type(m) is int for m in data["positions"]),
            "positions")
    for i, row in enumerate(array(data["aliases"], 6), 10):
        fields(row, "pair step angles binary16 binary32")
        require(type(row["pair"]) is int and row["pair"] == i, "pair")
        # 4096 theta <= 4 < 2 pi, so these are low pairs at scale 32.
        step = F(1, 1 << (i + 5))
        angles = [m * step for m in POSITIONS]
        require(row["step"] == str(step) and row["angles"] == list(map(str, angles)), "angles")
        halves = array(row["binary16"], len(angles))
        singles = array(row["binary32"], len(angles))
        for x, h, b in zip(angles, halves, singles):
            require(type(h) is int and type(b) is int, "word types")
            require(decode(b, 23, 127) == x, "exact binary32")
            # Compare to the two neighbouring midpoints, including exponent changes.
            centre = decode(h, 10, 15)
            a = centre + decode(h - 1, 10, 15)
            c = centre + decode(h + 1, 10, 15)
            require(a < 2*x < c or (h % 2 == 0 and 2*x in (a, c)), "binary16 rounding")
        require(halves[0] == halves[1] == halves[2] and len(set(singles)) == len(angles),
                "adjacent alias")


def reject(value):
    raise ValueError(f"inexact number {value}")


def verify(raw):
    data = json.loads(raw.decode("ascii"), parse_float=reject, parse_constant=reject)
    canonical = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("ascii")
    require(raw == canonical, "noncanonical JSON")
    fields(data, "aliases original_entropy positions temperature")
    check_aliases(data)
    check_temperatures(data)


if __name__ == "__main__":
    if len(sys.argv) > 2:
        raise SystemExit("expected at most one certificate path")
    verify((Path(sys.argv[1]) if len(sys.argv) == 2 else DEFAULT).read_bytes())
    print("PASS temperature and entropy scales=11 binary16/binary32 pairs=6 angles=36")
