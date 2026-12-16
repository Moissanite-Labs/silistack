"""Exact reference for the packed, eight-byte batch certificate."""

import hashlib
import json
import struct
import sys


ROWS = 65_549
COLUMNS = 27
PATH = "certs/batch.json"
FIELDS = (
    "size", "low_bytes", "high_bytes", "byte", "bc", "ab", "cd", "aa", "aaaa", "abab",
    "ranks_0_to_3", "ranks_4_to_5", "paths", "parents", *(f"best_{i}" for i in range(1, 9)),
    "rounded", "rounded_parents", "greedy_cost", "rounded_path_cost", "optimal_count",
)
UNIT = 1 << 23
LIMIT = (1 << 25) - 1
RULES = ((b"b", b"c"), (b"a", b"b"), (b"c", b"d"), (b"a", b"a"),
         (b"aa", b"aa"), (b"ab", b"ab"))
RANKS = {pair: i for i, pair in enumerate(RULES)}
PIECES = tuple(left + right for left, right in RULES)
BYTES = tuple(bytes([i]) for i in range(256))


def examples():
    flat = (UNIT,) * 7
    for raw in (b"abcd", b"ab", b"abc", b"aaa", b"aaaa", b"aaaaaaaa", b"abababab"):
        yield raw, flat
    yield b"ab", (UNIT, UNIT, 2 * UNIT + 1, *flat[3:])
    yield b"", flat
    yield b"\x00\xff\x80\x01\xfe\xff\x00\x7f", (LIMIT,) * 7
    yield b"abcdabcd", (LIMIT, 1, LIMIT, 1, 1, LIMIT, 1)
    yield b"ab", (UNIT + 1, UNIT, 2 * UNIT + 3, *flat[3:])
    yield b"aaaaaaaa", (1, 1, 1, 1, 2, 4, 4)
    yield b"aaaaaaaa", (LIMIT - 1, LIMIT, LIMIT, LIMIT, LIMIT, LIMIT, LIMIT)
    yield b"aabcdaa", (2 * UNIT - 1,) * 7
    yield b"abababc", (UNIT + 1,) * 7
    yield b"aaaaaaab", flat

    for symbol in BYTES:
        yield symbol, flat
    # Every word over a,b,c,d through seven bytes, then all eight-byte a,b words.
    for width, radix in [(n, 4) for n in range(8)] + [(8, 2)]:
        for ordinal in range(radix ** width):
            word = bytes(97 + (ordinal // radix ** k) % radix for k in range(width))
            yield word, flat

    # One independent digest per row. Interleave full-range binary data with
    # dense runs of competing merges, exact ties and costs close to a half-ulp.
    index = 0
    while True:
        block = hashlib.shake_256(index.to_bytes(4, "little")).digest(36)
        word, *draws = struct.unpack("<8s7I", block)
        if index % 4:
            word = bytes(b"aaaabbcd"[x % 8] for x in word)
        if index % 5 == 0:
            word = word[:draws[0] % 9]
        costs = tuple(1 + x % LIMIT for x in draws)
        if index % 7 == 0:
            step = 1 + draws[0] % (LIMIT // 4)
            costs = (step, *(step * len(piece) for piece in PIECES))
        elif index % 7 == 1:
            costs = (UNIT, *(2 * UNIT + (x % 9) - 4 for x in draws[1:]))
        yield word, costs
        index += 1


def rounded(ticks):
    """Nearest binary32 cost in ticks. Scaling by a power of two is exact."""
    shift = ticks.bit_length() - 24
    if shift <= 0:
        return ticks
    upper, remainder = divmod(ticks, 1 << shift)
    half = 1 << (shift - 1)
    if remainder > half or (remainder == half and upper % 2):
        upper += 1
    return upper << shift


def merge(raw):
    parts = [BYTES[x] for x in raw]
    removed = [0] * len(RULES)
    while len(parts) >= 2:
        # Enumerate eligible neighbours afresh after every single contraction.
        options = [(RANKS[pair], i) for i, pair in enumerate(zip(parts, parts[1:]))
                   if pair in RANKS]
        if not options:
            break
        rank, start = min(options)
        boundary = sum(map(len, parts[:start + 1])) - 1
        removed[rank] |= 1 << boundary
        parts[start:start + 2] = [PIECES[rank]]
    return parts, int.from_bytes(removed[:4], "little"), int.from_bytes(removed[4:], "little")


def reconstruct(raw, widths):
    parts = []
    packed = 0
    for end, width in enumerate(widths[1:], 1):
        if width not in (1, 2, 4) or width > end:
            raise ValueError("invalid predecessor")
        packed |= width << (3 * (end - 1))
    end = len(raw)
    while end:
        start = end - widths[end]
        parts.append(raw[start:end])
        end = start
    return parts[::-1], packed


def viterbi(raw, costs):
    best, approx, ways = [0], [0], [1]
    lengths, approx_lengths = [0], [0]
    for end in range(1, len(raw) + 1):
        score = rounded_score = 1 << 32
        count = width_exact = width_rounded = 0
        # Traverse from shortest to longest. Replacing on equality chooses
        # the earliest predecessor, while the count retains all minimisers.
        for width in (1, 2, 4):
            start = end - width
            if start < 0:
                break
            cost = costs.get(raw[start:end])
            if cost is None:
                continue
            candidate = best[start] + cost
            if candidate <= score:
                count = ways[start] + (count if candidate == score else 0)
                score, width_exact = candidate, width
            alternative = rounded(approx[start] + rounded(cost))
            if alternative <= rounded_score:
                rounded_score, width_rounded = alternative, width
        best.append(score)
        approx.append(rounded_score)
        ways.append(count)
        lengths.append(width_exact)
        approx_lengths.append(width_rounded)
    return (reconstruct(raw, lengths), reconstruct(raw, approx_lengths),
            best, approx[-1], ways[-1])


def ends(raw, parts):
    n = len(raw)
    if b"".join(parts) != raw or not len(parts) <= n <= 4 * len(parts):
        raise ValueError("decoding or fertility")
    position = bits = 0
    for part in parts:
        position += len(part)
        bits |= 1 << (position - 1)
    return bits


def row(raw, prices, costs):
    costs.update(zip(PIECES, prices[1:], strict=True))
    greedy, low, high = merge(raw)
    (exact, parents), (binary, binary_parents), best, final, ways = viterbi(raw, costs)
    paid = sum(map(costs.__getitem__, binary))
    if sum(map(costs.__getitem__, exact)) != best[-1] or paid < best[-1]:
        raise ValueError("incorrect path cost")
    masks = (ends(raw, greedy) | ends(raw, exact) << 8 | ends(raw, binary) << 16
             | len(greedy) << 24 | len(exact) << 28)
    return (len(raw), *struct.unpack("<II", raw.ljust(8, b"\0")), *prices,
            low, high, masks, parents, *best[1:], *([0] * (8 - len(raw))),
            final, binary_parents, sum(map(costs.__getitem__, greedy)), paid, ways)


def records():
    source = examples()
    costs = {}
    single = None
    for _ in range(ROWS):
        raw, prices = next(source)
        if single != prices[0]:
            single = prices[0]
            costs = dict.fromkeys(BYTES, single)
        yield row(raw, prices, costs)


def packed_table(path=None):
    size = ROWS * COLUMNS * 4
    if path is None:
        data = bytearray(size)
    else:
        with open(path, "rb") as stream:
            data = stream.read(size + 1)
        if len(data) != size:
            raise ValueError("batch size")
    # Transpose small blocks so the file consists entirely of contiguous columns.
    source = records()
    counts = {"exact_ties": 0, "strict_rounding_losses": 0, "extra_greedy_tokens": 0}
    for start in range(0, ROWS, 256):
        count = min(256, ROWS - start)
        rows = [next(source) for _ in range(count)]
        if len(rows[0]) != COLUMNS or len(FIELDS) != COLUMNS:
            raise ValueError("field count")
        for values in rows:
            optimum = values[13 + values[0]] if values[0] else 0
            counts["strict_rounding_losses"] += values[25] > optimum
            counts["exact_ties"] += values[26] > 1
            counts["extra_greedy_tokens"] += ((values[12] >> 24) & 15) > (values[12] >> 28)
        for column, values in enumerate(zip(*rows, strict=True)):
            chunk = struct.pack(f"<{count}I", *values)
            offset = (column * ROWS + start) * 4
            if path is None:
                data[offset:offset + len(chunk)] = chunk
            elif data[offset:offset + len(chunk)] != chunk:
                raise ValueError(f"column {column} in block starting at row {start}")
    return data, counts


def summary(data, counts):
    columns = []
    for i, name in enumerate(FIELDS):
        block = data[4 * i * ROWS:4 * (i + 1) * ROWS]
        columns.append({"name": name, "sha256": hashlib.sha256(block).hexdigest()})
    samples = [[struct.unpack_from("<I", data, 4 * (j * ROWS + i))[0]
                for j in range(COLUMNS)] for i in range(17)]
    result = {"rows": ROWS, "counts": counts, "columns": columns, "first_rows": samples,
              "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    return (json.dumps(result, indent=2, sort_keys=True) + "\n").encode("ascii")


def main(args):
    if args not in ([], ["--write"]) and not (
            len(args) == 2 and args[0] in ("--check-table", "--emit")):
        sys.exit("usage: batch.py [--write | --emit FILE | --check-table FILE]")
    data, counts = packed_table(args[1] if args[:1] == ["--check-table"] else None)
    report = summary(data, counts)
    if args == ["--write"]:
        with open(PATH, "wb") as stream:
            stream.write(report)
    else:
        with open(PATH, "rb") as stream:
            if stream.read(len(report) + 1) != report:
                raise ValueError("certificate mismatch")
        if args[:1] == ["--emit"]:
            with open(args[1], "wb") as stream:
                stream.write(data)
    print(f"batch {ROWS} rows, {COLUMNS} columns, sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError, KeyError, struct.error) as error:
        sys.exit(f"batch mismatch: {error}")
