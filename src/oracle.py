"""Independent integer definition of packed, block-scaled latent scores."""

import random
from fractions import Fraction

BLOCK = 64


def _require(condition):
    if not condition:
        raise ValueError("invalid packed score certificate")


def pack(bits, values):
    _require(type(bits) is int and bits in (2, 4, 8))
    radix = 1 << bits
    result = bytearray((bits * len(values) + 7) // 8)
    for j, value in enumerate(values):
        _require(type(value) is int and -radix//2 <= value < radix//2)
        result[j * bits // 8] |= (value % radix) << (j * bits % 8)
    return bytes(result)


def scores(bits, query, cache, scales):
    """Decode a contiguous byte string. Signed scales run in row-major order."""
    _require(type(bits) is int and bits in (2, 4, 8) and type(cache) is bytes)
    _require(type(query) is list and 1 <= len(query) <= 65536)
    _require(all(type(x) is int and -128 <= x < 128 for x in query))
    rank, radix = len(query), 1 << bits
    stride = (rank*bits + 7)//8
    length, extra = divmod(len(cache), stride)
    _require(not extra and 1 <= length <= 1 << 24)
    _require(type(scales) is list and len(scales) == length*((rank+BLOCK-1)//BLOCK))
    _require(all(type(x) is int and -(1 << 31) <= x < 1 << 31 for x in scales))
    # Exhaust each byte by division, low digit first. Sign-extend via a table.
    table = []
    for byte in range(256):
        fields = []
        for _ in range(8 // bits):
            byte, code = divmod(byte, radix)
            fields.append(code if code < radix//2 else code-radix)
        table.append(fields)
    result = []
    factors = iter(scales)
    for i in range(0, len(cache), stride):
        row = [x for byte in cache[i:i+stride] for x in table[byte]]
        _require(not any(row[rank:]))
        total = 0
        for start in range(0, rank, BLOCK):
            stop = min(start + BLOCK, rank)
            total += next(factors) * sum(query[j]*row[j] for j in range(start, stop))
        result.append(total)
    return result


def sample(bits, length, rank):
    """Generate repeatable inputs including both scale endpoints."""
    rng = random.Random((length << 24) + (rank << 4) + bits)
    query = [b - 128 for b in rng.randbytes(rank)]
    stride = (bits*rank+7)//8
    data = bytearray(rng.randbytes(length*stride))
    tail = bits*rank % 8
    if tail:
        for i in range(stride-1, len(data), stride):
            data[i] %= 1 << tail
    count = length * ((rank+BLOCK-1)//BLOCK)
    scales = [rng.getrandbits(32) - (1 << 31) for _ in range(count)]
    scales[:min(count, 3)] = [-(1 << 31), (1 << 31)-1, 0][:count]
    return bits, query, bytes(data), scales


def arguments(x):
    _require(type(x) is dict and set(x) == {"bits", "query", "hex", "scales", "denominator"})
    _require(type(x["hex"]) is str)
    cache = bytes.fromhex(x["hex"])
    _require(x["hex"] == cache.hex())
    return x["bits"], x["query"], cache, x["scales"]


def certify(x):
    dots = scores(*arguments(x))
    d = x["denominator"]
    _require(type(d) is int and d > 0)
    return {"integers": dots, "scaled": [str(Fraction(v, d)) for v in dots]}


def verify(record):
    _require(type(record) is dict and set(record) == {"kind", "name", "inputs", "claims"})
    _require(record["kind"] == "packed" and type(record["name"]) is str and record["name"])
    claims = record["claims"]
    _require(type(claims) is dict and type(claims.get("integers")) is list
             and all(type(v) is int for v in claims["integers"]))
    _require(certify(record["inputs"]) == claims)


def records():
    result = []
    for bits in (2, 4, 8):
        for rank in (17, 65, 129):
            _, q, cache, scales = sample(bits, 4, rank)
            x = {"bits": bits, "query": q, "hex": cache.hex(),
                 "scales": scales, "denominator": 315}
            result.append({"kind": "packed", "name": f"int{bits}-r{rank}",
                           "inputs": x, "claims": certify(x)})
    return result
