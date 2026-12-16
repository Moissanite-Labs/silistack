"""Independent exact checks of relative linear biases and geometric weights."""

import json
from pathlib import Path
import re
import struct
import sys
from fractions import Fraction as Q

FIELDS = set("heads head slope ratio span bias margin crossover first_loss stride z tail bits".split())
SIZE = 17
WINDOW = 5


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_record(stream, heads, head):
    line = stream.readline(2048)
    row = json.loads(line)
    require(type(row) is dict and row.keys() == FIELDS, "schema")
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(line == (canonical + "\n").encode("ascii"), "encoding or duplicate key")
    for name in ("heads", "head", "margin", "first_loss"):
        require(type(row[name]) is int, name)
    require((row["heads"], row["head"]) == (heads, head), "head order")
    return row


def monomial(pair):
    """Read c*t^p in the basis 1,t,t²,t³ with t the positive fourth root of 2."""
    require(type(pair) is list and len(pair) == 2, "monomial")
    c, p = pair
    require(type(p) is int and 0 <= p < 4, "basis index")
    require(type(c) is str and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", c), "coefficient")
    value = Q(c)
    require(value != 0 and str(value) == c, "unreduced or zero coefficient")
    return value, p


def product(left, right):
    a, p = left
    b, q = right
    carry, degree = divmod(p + q, 4)
    return a * b * (1 << carry), degree


def fourth(term):
    c, p = term
    return c**4 * (1 << p)


def polynomial(terms, stride):
    """Collect a sparse sum of (degree, coefficient), optionally modulo X^stride - 1/2."""
    result = {}
    for degree, coeff in terms:
        if stride is not None:
            turns, degree = divmod(degree, stride)
            coeff *= Q(1, 1 << turns)
        result[degree] = result.get(degree, 0) + coeff
    return {d: c for d, c in result.items() if c}


def binomial_times(poly, a, b, stride):
    """Multiply by X^a - X^b."""
    return polynomial(((d + shift, c * sign) for d, c in poly.items()
                       for shift, sign in ((a, 1), (b, -1))), stride)


def geometric(distances, stride=None):
    # With X = 2^(-m), 0 < X < 1. Both cleared denominators are positive.
    n = len(distances)
    total = polynomial(((d, 1) for d in distances), stride)
    if stride is not None:
        # Group equal residues independently. Each group starts with coefficient
        # one, then halves for every additional block of stride consecutive terms.
        require(polynomial([(stride, 1)], stride) == {0: Q(1, 2)}, "root relation")
        grouped = {}
        for residue in range(min(n, stride)):
            length = len(range(residue, n, stride))
            grouped[residue] = 2 - Q(2, 1 << length)
        require(total == grouped, "reduced coefficients")
    require(binomial_times(total, 0, 1, stride) == polynomial([(0, 1), (n, -1)], stride),
            "geometric sum")
    for w in range(1, n + 1):
        tail = polynomial(((d, 1) for d in distances[w:]), stride)
        require(binomial_times(tail, 0, n, stride) == binomial_times(total, w, n, stride),
                "geometric tail mass")


def matrix(c, start, length):
    # All finite entries share the factor t^p. None represents a masked future.
    positions = [c * (start + i) for i in range(length)]
    return [[key - query if j <= i else None for j, key in enumerate(positions)]
            for i, query in enumerate(positions)]


def check_bias(slope, endpoint):
    c, p = slope
    grid = matrix(c, 0, SIZE)
    require((grid[-1][0], p) == endpoint, "bias endpoint")
    require([r[:8] for r in grid[:8]] == matrix(c, 0, 8), "prefix")
    require(grid == matrix(c, 1 << 80, SIZE), "large translation")
    shifts = 0
    for i, row in enumerate(grid):
        for j, value in enumerate(row):
            require(value == (-(i - j) * c if j <= i else None), "causal entry")
            for shift in range(-min(i, j), SIZE - max(i, j)):
                require(value == grid[i + shift][j + shift], "Toeplitz shift")
                shifts += 1

        # The base-2 weights decrease strictly because these exponents do.
        exponents = row[:i + 1][::-1]
        require(all(a > b for a, b in zip(exponents, exponents[1:])), "weight order")
        distances = [-value / c for value in exponents]
        require(distances == list(range(i + 1)), "logit spacing")
        geometric([int(d) for d in distances])
    return shifts


def check_crossover(row, slope):
    query, match, local = 2, Q(7, 4), Q(1, 4)
    margin = query * (match - local)
    require(row["margin"] == margin, "score margin")
    crossing = monomial(row["crossover"])
    require(product(crossing, slope) == (margin, 0), "crossover")
    d = row["first_loss"]
    # Compare positive penalties by fourth powers, including irrational slopes.
    penalty = fourth(slope)
    require(d > 0 and (d - 1)**4 * penalty <= margin**4 < d**4 * penalty, "first loss")
    c, p = slope
    if p == 0:
        require(query * match - c * (d - 1) == query * local, "tie")
        require(query * match - c * d < query * local, "swamping")


def rational_table(step):
    """Directly sum the weights for a positive integer step in logit space."""
    require(step > 0 and step.denominator == 1, "integer exponent")
    weights = [Q(2)**(-int(step) * d) for d in range(SIZE)]
    r = weights[1]
    z = sum(weights)
    tail = sum(weights[WINDOW:]) / z
    require(z == (1 - r**SIZE) / (1 - r), "rational sum")
    require(tail == (r**WINDOW - r**SIZE) / (1 - r**SIZE), "rational tail")
    return z, tail


def binary32(value):
    return struct.unpack(">f", struct.pack(">f", float(value)))[0]


def check_absorption(c, bits):
    bias = -c * (1 << 22)
    rounded = binary32(-binary32(c) * (1 << 22))
    actual = struct.unpack(">I", struct.pack(">f", rounded))[0]
    require(type(bits) is int and bits == actual and Q(rounded) == bias, "binary32 bits")
    # At this negative power of two, the successor toward zero is one bit lower.
    successor = Q(struct.unpack(">f", struct.pack(">I", actual - 1))[0])
    gap = successor - bias
    require(gap == -bias / (1 << 24), "successor spacing")
    delta = Q(1, 10000)
    delta32 = binary32(delta)
    require(bias < bias + delta < bias + gap / 2, "exact ordering")
    require(0 < Q(delta32) < gap / 2, "rounded increment")
    require(binary32(rounded + delta32) == rounded, "absorption")


def check_tables(row, slope):
    c, p = slope
    if p:
        require(all(row[k] is None for k in ("stride", "z", "tail", "bits")), "irrational head")
        return
    stride = row["stride"]
    require(type(stride) is int and c * stride == 1, "stride")
    # The actual unit-step ratio is algebraic here, with X^stride = 1/2.
    geometric(range(SIZE), stride)
    z, tail = rational_table(c * stride)
    require((row["z"], row["tail"]) == (str(z), str(tail)), "strided table")
    rational_table(c * 256)  # Separate unit-distance table with rescaled logits.
    check_absorption(c, row["bits"])


def verify(path):
    count = dyadic = shifts = 0
    with path.open("rb") as stream:
        for heads in (4, 8, 16, 32):
            previous = Q(1), 0
            for head in range(1, heads + 1):
                try:
                    row = read_record(stream, heads, head)
                    slope = monomial(row["slope"])
                    ratio = monomial(row["ratio"])
                    span = monomial(row["span"])
                    # The fourth power distinguishes positive slopes without root extraction.
                    require(slope[0] > 0 and fourth(slope) == Q(1, 1 << (32 * head // heads)),
                            "slope")
                    require(product(previous, ratio) == slope, "geometric ratio")
                    if head == 1:
                        first = slope
                    require(product((Q(1, 256), 0), span) == first, "head span")
                    check_crossover(row, slope)
                    check_tables(row, slope)
                    shifts += check_bias(slope, monomial(row["bias"]))
                except (ValueError, RecursionError, OverflowError) as exc:
                    raise ValueError(f"H={heads} h={head} {exc}") from exc
                count += 1
                dyadic += slope[1] == 0
                previous = slope
            require(previous == (Q(1, 256), 0), "terminal slope")
        require(not stream.read(1), "extra data")
    return count, dyadic, shifts


if __name__ == "__main__":
    try:
        require(len(sys.argv) <= 2, "expected at most one input file")
        source = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / "data/bias.jsonl"
        records, rational, translations = verify(source)
    except (OSError, ValueError) as error:
        sys.exit(f"REJECT bias {error}")
    print(f"PASS bias heads={records} dyadic={rational} shifts={translations} "
          f"formal_tails={records * SIZE * (SIZE + 1) // 2} "
          f"crossovers={records} binary32={rational}")
