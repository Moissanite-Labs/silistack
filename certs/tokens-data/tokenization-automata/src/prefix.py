"""Binary prefix codes for nonempty byte samples. Rates exclude codebook and padding."""

from collections import Counter, deque
from fractions import Fraction
from hashlib import shake_256
from heapq import heapify, heappop, heappush
from math import prod


def _word(word):
    return type(word) is str and bool(word) and all(bit in "01" for bit in word)


def _words(words):
    if isinstance(words, str):
        raise ValueError("expected a sequence of codewords")
    try:
        words = tuple(words)
    except TypeError as error:
        raise ValueError("expected a sequence of codewords") from error
    if not words or not all(map(_word, words)):
        raise ValueError("expected one or more nonempty binary codewords")
    return words


def kraft(words):
    """Sum over symbols, counting duplicate codewords with multiplicity."""
    return sum((Fraction(1, 1 << len(w)) for w in _words(words)), Fraction(0))


def prefix_free(words):
    ordered = sorted(_words(words))
    return all(not b.startswith(a) for a, b in zip(ordered, ordered[1:]))


def _huffman(counts):
    # At equal weights leaves precede internal nodes. Break remaining ties by
    # byte value for leaves and creation order for internal nodes.
    heap = [(weight, symbol) for symbol, weight in counts.items()]
    heapify(heap)
    children = {}
    while len(heap) > 1:
        a, left = heappop(heap)
        b, right = heappop(heap)
        parent = 256 + len(children)
        children[parent] = (left, right)
        heappush(heap, (a + b, parent))

    codes = {}
    stack = [(heap[0][1], "")]
    while stack:
        node, path = stack.pop()
        if node < 256:
            codes[node] = path or "0"
        else:
            left, right = children[node]
            stack.extend(((left, path + "0"), (right, path + "1")))
    return codes


def _ratio(value):
    return [value.numerator, value.denominator]


def _size(data):
    if type(data) is not bytes or not data:
        raise ValueError("rates require a nonempty byte sample")
    return len(data)


def certificate(data: bytes) -> dict:
    """Enclose total empirical entropy nH between adjacent integers or exactly."""
    n = _size(data)
    counts = Counter(data)
    codes = _huffman(counts)
    bits = sum(c * len(codes[s]) for s, c in counts.items())

    # 2^(nH) = n^n / product(c^c). Taking the integer quotient preserves
    # the index of the leading bit since this ratio is at least one.
    quotient, remainder = divmod(n**n, prod(c**c for c in counts.values()))
    floor = quotient.bit_length() - 1
    ceil = floor + int(remainder != 0 or quotient != 1 << floor)
    return {
        "codebook": [[s, counts[s], codes[s]] for s in sorted(counts)],
        "bits": bits,
        "bits_per_byte": _ratio(Fraction(bits, n)),
        "compression_ratio": _ratio(Fraction(8 * n, bits)),
        "kraft": _ratio(kraft(codes.values())),
        "entropy_floor_bits": floor,
        "entropy_ceil_bits": ceil,
    }


def _optimal_cost(rows):
    """Verify siblings in increasing weight order using two monotone queues."""
    if len(rows) == 1:
        if rows[0][2] != "0":
            raise ValueError("expected one-bit singleton code")
        return rows[0][1]

    leaves = deque(sorted((c, s, w) for s, c, w in rows))
    parents = deque()

    def take():
        if leaves and (not parents or leaves[0][0] <= parents[0][0]):
            weight, _, path = leaves.popleft()
            return weight, path
        return parents.popleft()

    cost = 0
    while len(leaves) + len(parents) > 1:
        a, left = take()
        b, right = take()
        if not left.endswith("0") or right != left[:-1] + "1":
            raise ValueError("minimum weights must be ordered siblings")
        cost += a + b
        parents.append((a + b, left[:-1]))
    if take()[1] != "":
        raise ValueError("tree must reach the root")
    return cost


def _check_ratio(pair, expected):
    if (type(pair) is not list or len(pair) != 2
            or any(type(x) is not int for x in pair)
            or pair != [expected.numerator, expected.denominator]):
        raise ValueError("wrong or unreduced rational")


def verify(data: bytes, cert: dict) -> None:
    """Check all fields against the sample and the deterministic Huffman rule."""
    n = _size(data)
    numbers = {"bits", "entropy_floor_bits", "entropy_ceil_bits"}
    fields = numbers | {"codebook", "bits_per_byte", "compression_ratio", "kraft"}
    if (type(cert) is not dict or any(type(k) is not str for k in cert)
            or cert.keys() != fields or any(type(cert[k]) is not int for k in numbers)):
        raise ValueError("invalid prefix certificate schema")

    rows = cert["codebook"]
    if type(rows) is not list or not 1 <= len(rows) <= 256:
        raise ValueError("invalid codebook size")
    previous = -1
    for row in rows:
        if type(row) is not list or len(row) != 3:
            raise ValueError("invalid codebook row")
        symbol, count, word = row
        if (type(symbol) is not int or not previous < symbol < 256
                or type(count) is not int or count <= 0 or count != data.count(symbol)
                or not _word(word) or len(word) > max(1, len(rows) - 1)):
            raise ValueError("invalid symbol, frequency or codeword")
        previous = symbol
    if sum(row[1] for row in rows) != n:
        raise ValueError("codebook omits a symbol")

    words = [row[2] for row in rows]
    depth = max(map(len, words))
    mass = Fraction(sum(1 << (depth - len(w)) for w in words), 1 << depth)
    if not prefix_free(words) or mass > 1:
        raise ValueError("invalid prefix tree")
    _check_ratio(cert["kraft"], mass)
    bits = _optimal_cost(rows)
    if bits != cert["bits"] or bits != sum(c * len(w) for _, c, w in rows):
        raise ValueError("incorrect payload size")
    _check_ratio(cert["bits_per_byte"], Fraction(bits, n))
    _check_ratio(cert["compression_ratio"], Fraction(8 * n, bits))

    lo, hi = cert["entropy_floor_bits"], cert["entropy_ceil_bits"]
    if not 0 <= lo <= hi <= bits or hi - lo > 1:
        raise ValueError("invalid entropy interval")
    numerator = n**n
    denominator = prod(c**c for _, c, _ in rows)
    if lo == hi:
        if numerator != denominator << lo:
            raise ValueError("inexact entropy equality")
    elif not (denominator << lo) < numerator < (denominator << hi):
        raise ValueError("wrong entropy bounds")
    if len(rows) > 1 and bits >= hi + n:
        raise ValueError("expected less than one redundant bit per byte")


def corpora() -> dict[str, bytes]:
    """Small reproducible samples including one with exactly dyadic frequencies."""
    return {
        "structured": b'{"key":42,"ok":true}\n' * 200,
        "pseudorandom": shake_256(b"prefix sample").digest(4096),
        "dyadic": b"aaaabbcd" * 512,
    }


def obstructions() -> dict:
    """Kraft violation and a separate ambiguity at Kraft equality."""
    overfull = ["0", "1", "00"]
    words = ["0", "01", "10"]
    paths = [[0, 2], [1, 0]]
    bits = "010"
    if kraft(overfull) <= 1 or prefix_free(overfull):
        raise ValueError("expected excessive Kraft mass")
    if (kraft(words) != 1 or prefix_free(words) or paths[0] == paths[1]
            or any("".join(words[i] for i in path) != bits for path in paths)):
        raise ValueError("expected distinct decodings")
    return {
        "overfull": {"words": overfull, "kraft": _ratio(kraft(overfull))},
        "ambiguous": {"words": words, "kraft": _ratio(kraft(words)),
                      "bits": bits, "decodings": paths},
    }
