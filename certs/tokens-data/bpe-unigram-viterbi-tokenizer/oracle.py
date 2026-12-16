"""Rebuild exact tokenisation witnesses using only the standard library."""

import hashlib
import json
import struct
import sys
from fractions import Fraction


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


RULES = ((b"b", b"c"), (b"a", b"b"), (b"c", b"d"),
         (b"a", b"a"), (b"aa", b"aa"), (b"ab", b"ab"))
RANK = {pair: rank for rank, pair in enumerate(RULES)}
VOCAB = tuple(bytes([i]) for i in range(256)) + tuple(l + r for l, r in RULES)
TOKEN_ID = {token: i for i, token in enumerate(VOCAB)}
UNIT = dict.fromkeys(VOCAB, 1)
EIGHTHS = dict.fromkeys(VOCAB[:256], 81)
EIGHTHS.update(zip(VOCAB[256:], (137, 71, 112, 130, 260, 142)))
TARGET = "certs/proofs.json"
CODEBOOK = "certs/lengths.txt"


def validate_vocabulary():
    require(len(TOKEN_ID) == len(VOCAB), "duplicate token")
    for i in range(256):
        require(VOCAB[i] == bytes([i]), "missing fallback byte")
    for rank, pair in enumerate(RULES):
        require(all(TOKEN_ID[t] < 256 + rank for t in pair), "forward reference")
        require(b"".join(pair) == VOCAB[256 + rank], "merge changes bytes")
    require(EIGHTHS.keys() == UNIT.keys(), "incomplete score table")


def decode(ids):
    ids = tuple(ids)
    require(all(type(i) is int and 0 <= i < len(VOCAB) for i in ids), "bad token ID")
    return b"".join(VOCAB[i] for i in ids)


def greedy(raw):
    """Contract exactly one adjacent pair at a time."""
    tokens = [VOCAB[i] for i in raw]
    trace = []
    while True:
        eligible = [(RANK[p], i) for i, p in enumerate(zip(tokens, tokens[1:])) if p in RANK]
        if not eligible:
            return tokens, trace
        rank, index = min(eligible)
        tokens[index:index + 2] = [tokens[index] + tokens[index + 1]]
        trace.append((rank, index, tuple(tokens)))


def check_trace(raw, tokens, trace):
    """Replay by scanning the rule book first and positions second."""
    current = [bytes([i]) for i in raw]
    for rank, index, state in trace:
        first = next(((r, i) for r, pair in enumerate(RULES)
                      for i in range(len(current) - 1)
                      if (current[i], current[i + 1]) == pair), None)
        require(first == (rank, index), "merge priority")
        require(len(state) == len(current) - 1, "merge length")
        current[index:index + 2] = [VOCAB[256 + rank]]
        require(tuple(current) == state and b"".join(state) == raw, "merge trace")
    require(current == tokens, "final merge state")
    require(all(p not in RANK for p in zip(tokens, tokens[1:])), "premature halt")


def viterbi(raw, costs):
    """Store integer costs, earliest predecessors and all optimal multiplicities."""
    distance, parent, ways = [0], [-1], [1]
    longest = max(map(len, costs))
    for end in range(1, len(raw) + 1):
        edges = []
        for start in range(max(0, end - longest), end):
            token = raw[start:end]
            if token in costs:
                edges.append((distance[start] + costs[token], start))
        require(edges, "unreachable prefix")
        best, previous = min(edges)
        distance.append(best)
        parent.append(previous)
        ways.append(sum(ways[i] for score, i in edges if score == best))
    return distance, parent, ways


def check_tree(raw, costs, tree):
    """Revisit edges in increasing token length and check every prefix."""
    distance, parent, ways = tree
    require((distance[0], parent[0], ways[0]) == (0, -1, 1), "empty prefix")
    lengths = sorted({len(token) for token in costs})
    for end in range(1, len(raw) + 1):
        tight = []
        for width in lengths:
            start = end - width
            if start >= 0 and raw[start:end] in costs:
                candidate = distance[start] + costs[raw[start:end]]
                require(distance[end] <= candidate, "better incoming edge")
                if distance[end] == candidate:
                    tight.append(start)
        require(tight and parent[end] == min(tight), "wrong canonical parent")
        require(ways[end] == sum(ways[i] for i in tight), "wrong optimal count")

    end, reverse = len(raw), []
    while end:
        start = parent[end]
        require(0 <= start < end, "parent cycle")
        reverse.append(raw[start:end])
        end = start
    path = reverse[::-1]
    require(b"".join(path) == raw, "parent reconstruction")
    require(sum(costs[t] for t in path) == distance[-1], "path cost")
    return path


def enumerate_cuts(raw, costs):
    """Bit i marks a cut after byte i+1. The highest differing cut decides a tie."""
    masks = 1 << max(0, len(raw) - 1)
    best, winner, ways, valid = None, 0, 0, 0
    for mask in range(masks):
        bits, end, score = mask, len(raw), 0
        while end:
            start = bits.bit_length()
            piece = raw[start:end]
            if piece not in costs:
                break
            score += costs[piece]
            if start:
                bits ^= 1 << (start - 1)
            end = start
        else:
            valid += 1
            if best is None or score < best:
                best, winner, ways = score, mask, 1
            elif score == best:
                ways += 1
    return masks, valid, best, winner, ways


def compare(raw, costs):
    tree = viterbi(raw, costs)
    path = check_tree(raw, costs, tree)
    counts = enumerate_cuts(raw, costs)
    mask, end = 0, len(raw)
    for token in reversed(path):
        end -= len(token)
        if end:
            mask |= 1 << (end - 1)
    require((tree[0][-1], mask, tree[2][-1]) == counts[2:], "cut enumeration")
    return tree, path, counts


def strings(limit):
    level = [b""]
    for _ in range(limit + 1):
        yield from level
        level = [word + letter for word in level for letter in (b"a", b"b", b"c", b"d")]


def text(tokens):
    return [t.decode("ascii") for t in tokens]


def example(raw, costs=UNIT):
    greedy_path, trace = greedy(raw)
    check_trace(raw, greedy_path, trace)
    (distance, parent, ways), path, counts = compare(raw, costs)
    scale = 1 if costs is UNIT else 8
    return {
        "input": raw.decode("ascii"),
        "merge_steps": [{"rank": r, "index": i, "state": text(state)}
                        for r, i, state in trace],
        "greedy": text(greedy_path),
        "greedy_cost": str(Fraction(sum(costs[t] for t in greedy_path), scale)),
        "ticks_per_unit": scale, "prefix_ticks": distance,
        "parents": parent, "optimal_path_counts": ways,
        "path": text(path), "cost": str(Fraction(distance[-1], scale)),
        "masks": counts[0], "valid_masks": counts[1], "chosen_mask": counts[3],
    }


def exhaustive():
    digest = hashlib.sha256()
    cases = masks = valid = ties = 0
    medium = [b"a" * n for n in range(6, 19)] + [b"aaaabcbcdababcd"]
    for family, profile in ((strings(5), UNIT), (medium, EIGHTHS)):
        for raw in family:
            tokens, trace = greedy(raw)
            check_trace(raw, tokens, trace)
            tree, path, counts = compare(raw, profile)
            record = [raw.hex(), text(tokens), tree, text(path), counts]
            digest.update(json.dumps(record, separators=(",", ":")).encode("ascii") + b"\n")
            cases += 1
            masks += counts[0]
            valid += counts[1]
            ties += counts[4] > 1
    return {"cases": cases, "masks": masks, "valid": valid, "tied": ties,
            "sha256": digest.hexdigest()}


def huffman():
    """One occurrence per token. Break frequency ties by the smallest leaf ID."""
    queue = [(1, (i,)) for i in range(len(VOCAB))]
    lengths = [0] * len(VOCAB)
    work = 0
    while len(queue) > 1:
        queue.sort()
        (a, left), (b, right) = queue[:2]
        leaves = tuple(sorted(left + right))
        for i in leaves:
            lengths[i] += 1
        work += a + b
        queue[:2] = [(a + b, leaves)]
    require(work == sum(lengths), "Huffman path length")
    return lengths


def canonical_codes(lengths):
    codes = [""] * len(lengths)
    value = previous = 0
    for n, i in sorted((n, i) for i, n in enumerate(lengths)):
        value <<= n - previous
        require(n > 0 and value < 1 << n, "code space exhausted")
        codes[i] = format(value, f"0{n}b")
        value += 1
        previous = n
    words = set(codes)
    require(len(words) == len(codes), "duplicate code")
    for word in words:
        require(all(word[:i] not in words for i in range(1, len(word))), "proper prefix")
    kraft = sum(Fraction(1, 1 << len(word)) for word in words)
    require(kraft <= 1, "Kraft bound")
    require(kraft == 1, "incomplete Huffman tree")
    return codes, kraft


def byte_checks(codes):
    inverse = {word: i for i, word in enumerate(codes)}
    longest = max(map(len, VOCAB))
    samples = [bytes([i]) for i in range(256)]
    samples += [b"", bytes(range(256)), bytes(reversed(range(256))),
                b"\x00\xff\xc0\x80\xf5\x00aaaabcdabab", b"aaaa" * 16, b"abab" * 16]
    samples += list(VOCAB[256:])
    ratios = []
    for raw in samples:
        for path in (greedy(raw)[0], check_tree(raw, EIGHTHS, viterbi(raw, EIGHTHS))):
            ids = [TOKEN_ID[t] for t in path]
            require(decode(ids) == raw, "byte round trip")
            recovered, word = [], ""
            for bit in "".join(codes[i] for i in ids):
                word += bit
                if word in inverse:
                    recovered.append(inverse[word])
                    word = ""
            require(not word and recovered == ids, "prefix round trip")
            if raw:
                ratio = Fraction(len(raw), len(ids))
                require(1 <= ratio <= longest, "fertility")
                ratios.append(ratio)
            else:
                require(not ids, "nonempty encoding of empty input")
    require((min(ratios), max(ratios)) == (1, longest), "unattained bound")
    return {"round_trips": 2 * len(samples), "minimum": 1, "maximum": longest}


SCALE = 1 << 23


def binary32(ticks):
    """Round positive costs in [1,4) by integer nearest-even, then check the bits."""
    require(SCALE <= ticks < 4 * SCALE, "outside rounding example")
    spacing = 1 if ticks < 2 * SCALE else 2
    q, r = divmod(ticks, spacing)
    upper = 2 * r > spacing or (2 * r == spacing and q % 2 == 1)
    rounded = (q + int(upper)) * spacing
    # All inputs are dyadic with at most 25 significant bits, exact in binary64.
    packed = struct.pack(">f", Fraction(ticks, SCALE))
    require(Fraction(struct.unpack(">f", packed)[0]) == Fraction(rounded, SCALE),
            "nearest-even disagreement")
    return rounded, packed.hex()


def rounding_example():
    costs = {b"x": SCALE, b"y": SCALE, b"xy": 2 * SCALE + 1}
    rounded = {t: binary32(c)[0] for t, c in costs.items()}
    # The sole non-trivial addition is exact even in binary32.
    split = rounded[b"x"] + rounded[b"y"]
    require(binary32(split)[0] == split == rounded[b"xy"], "missing rounded tie")
    exact_tree, exact, _ = compare(b"xy", costs)
    float_tree, chosen, _ = compare(b"xy", rounded)
    penalty = sum(costs[t] for t in chosen) - exact_tree[0][-1]
    require(exact == [b"x", b"y"] and chosen == [b"xy"] and penalty == 1,
            "rounding obstruction")
    return {"ticks_per_unit": SCALE, "tokens": text(costs),
            "ticks": list(costs.values()), "binary32_hex": [binary32(c)[1] for c in costs.values()],
            "exact": text(exact), "rounded": text(chosen),
            "exact_parents": exact_tree[1], "rounded_parents": float_tree[1],
            "exact_penalty": str(Fraction(penalty, SCALE))}


def certificate():
    validate_vocabulary()
    long = example(b"abcd")
    require(len(long["greedy"]) > len(long["path"]), "missing greedy obstruction")
    short, extended = example(b"ab"), example(b"abc")
    require(short["greedy"] == ["ab"] and extended["greedy"] == ["a", "bc"],
            "missing boundary change")
    tie = example(b"aaa")
    require(tie["optimal_path_counts"][-1] == 2 and tie["path"] == ["a", "aa"], "tie")
    lengths = huffman()
    codes, kraft = canonical_codes(lengths)
    return {
        "vocabulary": {"byte_ids": [0, 255], "first_merge_id": 256,
                       "ranked_pairs": [text(pair) for pair in RULES]},
        "profiles": {"unit_ticks": 1, "eighths_byte_ticks": EIGHTHS[b"a"],
                     "eighths_merge_ticks": [EIGHTHS[t] for t in VOCAB[256:]]},
        "nonoptimal": long, "append": [short, extended], "tie": tie,
        "overlap": example(b"aaaaa"), "double_merge": example(b"abab"),
        "weighted": example(b"aaaabcbcdababcd", EIGHTHS),
        "exhaustive": exhaustive(), "binary32": rounding_example(),
        "huffman": {"lengths": lengths, "kraft": str(kraft)},
        "fallback": byte_checks(codes),
    }


def main(args):
    proof = certificate()
    data = (json.dumps(proof, indent=2, sort_keys=True) + "\n").encode("ascii")
    codebook = ("".join(map(str, proof["huffman"]["lengths"])) + "\n").encode("ascii")
    if args == ["--write"]:
        with open(TARGET, "wb") as output:
            output.write(data)
        with open(CODEBOOK, "wb") as output:
            output.write(codebook)
    else:
        require(not args or (len(args) == 2 and args[0] == "--check"),
                "usage: oracle.py [--write | --check FILE]")
        with open(args[1] if args else TARGET, "rb") as source:
            require(source.read(len(data) + 1) == data, "certificate mismatch")
        if not args:
            with open(CODEBOOK, "rb") as source:
                require(source.read(len(codebook) + 1) == codebook, "codebook mismatch")
    print("oracle OK", hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError) as error:
        sys.exit(f"oracle: {error}")
