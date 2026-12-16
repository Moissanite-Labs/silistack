"""Exact single-query multi-head dot-product attention over a batch of caches.

K and V use token-major order with contiguous [head, channel] vectors. The
physical token index is page * B + offset. Q has one vector per head. Scaled
attention is (Q K^T) V / sqrt(D), with square D for a rational scale.
"""

from fractions import Fraction
from hashlib import sha256, shake_256
from math import isqrt
from operator import mul

BLOCK_SIZES = (4, 8, 16, 32)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(x, lower=0):
    return type(x) is int and x >= lower


def _format(B, bits):
    _require(_integer(B) and B in BLOCK_SIZES, "unsupported block size")
    _require(_integer(bits) and bits in (8, 16), "unsupported element width")


def _vector(values, count, limit):
    _require(type(values) is list and len(values) == count, "wrong tensor shape")
    _require(all(type(x) is int and -limit <= x < limit for x in values),
             "element outside signed integer domain")


def fragmentation(lengths, B, reservation=None):
    """Count logical tail slack separately for each request, even with sharing.

    Each contiguous buffer reserves the specified number of token slots.
    By default, round the longest request up to a whole page.
    """
    _require(_integer(B) and B in BLOCK_SIZES, "unsupported block size")
    _require(type(lengths) in (list, tuple) and lengths
             and all(_integer(length) for length in lengths), "invalid lengths")
    longest = max(lengths)
    if reservation is None:
        reservation = ((longest + B - 1) // B) * B
    _require(_integer(reservation, longest), "insufficient contiguous capacity")
    waste = sum((-length) % B for length in lengths)
    bound = len(lengths) * (B - 1)
    _require(waste <= bound < len(lengths) * B, "tail bound violated")
    return {"waste": waste, "bound": bound, "reservation": reservation,
            "reserved_waste": len(lengths) * reservation - sum(lengths)}


def _slots(table, B, M, length):
    _require(type(table) is list and len(table) == (length + B - 1) // B,
             "wrong page count")
    _require(all(_integer(p) and p < M for p in table), "page outside pool")
    inverse = {page: block for block, page in enumerate(table)}
    _require(len(inverse) == len(table), "intra-request alias")
    # A left inverse on all live slots proves injectivity. Each listed page
    # contributes exactly its used offsets, so the image excludes padding.
    slots = [table[t // B] * B + t % B for t in range(length)]
    for t, addr in enumerate(slots):
        page, offset = divmod(addr, B)
        _require(inverse.get(page, -1) * B + offset == t, "invalid inverse")
    return slots


def _dense(request, H, D):
    """Reference reduction by output channel over contiguous columns."""
    q, k, v = request["q"], request["k"], request["v"]
    width = H * D
    scores = []
    for i in range(0, len(k), D):
        j = i % width
        scores.append(sum(map(mul, q[j:j + D], k[i:i + D])))
    out = [sum(map(mul, scores[j // D::H], v[j::width])) for j in range(width)]
    return scores, out


def _paged(batch, request, slots):
    """Gather one physical row at a time and update the running output."""
    k, v, q = batch["k"], batch["v"], request["q"]
    H, D = batch["H"], batch["D"]
    width = H * D
    scores, out = [], [0] * width
    for t, slot in enumerate(slots):
        src, dst = slot * width, t * width
        # Equality of outputs alone can miss corruptions in a null space.
        _require(k[src:src + width] == request["k"][dst:dst + width]
                 and v[src:src + width] == request["v"][dst:dst + width],
                 "physical KV row differs from the logical cache")
        for h in range(H):
            channels = range(h * D, (h + 1) * D)
            score = sum(q[j] * k[src + j] for j in channels)
            scores.append(score)
            for j in channels:
                out[j] += score * v[src + j]
    return scores, out


def _pair(x):
    return [x.numerator, x.denominator]


def certify(batch, reservation=None):
    """Recompute both layouts. Return a JSON-compatible certificate or raise ValueError."""
    _require(type(batch) is dict and batch.keys() ==
             {"B", "bits", "M", "H", "D", "k", "v", "requests"}, "invalid batch")
    B, bits, M, H, D = (batch[key] for key in ("B", "bits", "M", "H", "D"))
    _format(B, bits)
    _require(all(_integer(x, 1) for x in (M, H, D)), "invalid dimensions")
    scale = isqrt(D)
    _require(scale * scale == D, "rational scaling needs square head dimension")
    width, limit = H * D, 1 << (bits - 1)
    for key in ("k", "v"):
        _vector(batch[key], M * B * width, limit)
    requests = batch["requests"]
    _require(type(requests) is list and requests, "expected a nonempty batch")
    results = []
    for request in requests:
        _require(type(request) is dict and request.keys() ==
                 {"L", "table", "q", "k", "v"}, "invalid request")
        length = request["L"]
        _require(_integer(length), "invalid token count")
        _vector(request["q"], width, limit)
        for key in ("k", "v"):
            _vector(request[key], length * width, limit)
        slots = _slots(request["table"], B, M, length)
        scores, out = _paged(batch, request, slots)
        dense_scores, dense_out = _dense(request, H, D)
        _require(scores == dense_scores, "dot scores disagree")
        scaled = [Fraction(x, scale) for x in out]
        residual = max(abs(y - Fraction(x, scale))
                       for x, y in zip(dense_out, scaled, strict=True))
        _require(residual == 0, "nonzero rational output residual")
        waste = len(request["table"]) * B - length
        _require(0 <= waste < B, "tail slack outside one block")
        results.append({"slots": slots, "scores": scores, "out": out,
                        "scaled": [_pair(x) for x in scaled],
                        "residual": _pair(residual), "waste": waste})
    summary = fragmentation([r["L"] for r in requests], B, reservation)
    _require(summary["waste"] == sum(r["waste"] for r in results),
             "inconsistent fragmentation")
    return {**summary, "requests": results}


def make_batch(seed, B, bits):
    """Deterministically scatter four dense requests, with one shared first page."""
    _format(B, bits)
    _require(_integer(seed), "invalid seed")
    H, D = 2 + seed % 2, (9, 16, 25, 64)[seed % 4]
    width = H * D
    page_size = B * width
    low = -(1 << (bits - 1))
    high = -low - 1
    lengths = (2 * B + 1, B, B - seed % B, 3 * B - 1)
    counts = [(length + B - 1) // B for length in lengths]
    # One shared page and two spare pages. Separate streams keep fixture
    # generation independent of the runtime's random number implementation.
    M = sum(counts) - 1 + 2
    prefix = f"{seed}/{B}/{bits}/".encode("ascii")

    def sample(label, size):
        n = bits // 8
        data = shake_256(prefix + label).digest(n * size)
        return [int.from_bytes(data[i:i + n], "little", signed=True)
                for i in range(0, len(data), n)]

    pages = sorted(range(M), key=lambda p: sha256(prefix + bytes([p])).digest())
    # Always exercise a non-adjacent page transition in the first request.
    if abs(pages[1] - pages[0]) == 1:
        j = next(i for i in range(2, M) if abs(pages[i] - pages[0]) > 1)
        pages[1], pages[j] = pages[j], pages[1]
    available = iter(pages)
    k, v = [low] * (M * page_size), [high] * (M * page_size)
    requests = []
    for r, (length, count) in enumerate(zip(lengths, counts, strict=True)):
        table = [pages[0]] if r == 3 else []
        table.extend(next(available) for _ in range(count - len(table)))
        tag = bytes([r])
        q = sample(b"q" + tag, width)
        keys = sample(b"k" + tag, length * width)
        values = sample(b"v" + tag, length * width)
        # Force the largest positive dot and its negative weighted contribution.
        q[:D] = keys[:D] = values[:D] = [low] * D
        q[D:2 * D] = keys[D:2 * D] = values[D:2 * D] = [high] * D
        if r == 3:
            keys[:page_size] = requests[0]["k"][:page_size]
            values[:page_size] = requests[0]["v"][:page_size]
        for b, page in enumerate(table):
            start = b * page_size
            end = min(start + page_size, length * width)
            dest = page * page_size
            k[dest:dest + end - start] = keys[start:end]
            v[dest:dest + end - start] = values[start:end]
        requests.append({"table": table, "L": length, "q": q, "k": keys, "v": values})
    return {"B": B, "bits": bits, "M": M, "H": H, "D": D,
            "k": k, "v": v, "requests": requests}
