"""Ranked binary rewrites. Token IDs 0..255 stand for the bytes themselves."""

from heapq import heappop, heappush
from itertools import product
from random import Random
from types import MappingProxyType


class BPE:
    """A topologically ordered, duplicate-free merge table."""

    def __init__(self, pairs):
        ranks = {}
        for token, pair in enumerate(pairs, 256):
            if type(pair) not in (tuple, list) or len(pair) != 2:
                raise ValueError("expected a binary merge")
            left, right = pair
            if any(type(x) is not int or not 0 <= x < token for x in pair):
                raise ValueError("invalid byte, cycle or forward reference")
            if (left, right) in ranks:
                raise ValueError("duplicate pair")
            ranks[left, right] = token
        self.pairs = tuple(ranks)
        self.ranks = MappingProxyType(ranks)

    def decode(self, ids, *, limit=None):
        """Expand iteratively. Set limit when accepting untrusted token IDs."""
        if limit is not None and (type(limit) is not int or limit < 0):
            raise ValueError("invalid length bound")
        out = bytearray()
        for token in ids:
            if type(token) is not int or not 0 <= token < 256 + len(self.pairs):
                raise ValueError("unknown token")
            stack = [token]
            while stack:
                current = stack.pop()
                if limit is not None and len(out) + len(stack) >= limit:
                    raise ValueError("decoded size exceeds bound")
                if current < 256:
                    out.append(current)
                else:
                    left, right = self.pairs[current - 256]
                    stack.extend((right, left))
        return bytes(out)

    def rewrite(self, ids):
        """Reference reduction on a token stream, with leftmost ties."""
        stream = list(ids)
        if any(type(t) is not int or not 0 <= t < 256 + len(self.pairs) for t in stream):
            raise ValueError("unknown token")
        while True:
            winner = None
            for i in range(len(stream) - 1):
                new = self.ranks.get((stream[i], stream[i + 1]))
                if new is not None and (winner is None or new < winner):
                    winner, position = new, i
            if winner is None:
                return stream
            stream[position:position + 2] = [winner]

    def reference(self, data):
        if type(data) is not bytes:
            raise ValueError("expected bytes")
        return self.rewrite(data)

    def encode(self, data):
        """Greedy linked-list encoder. The original left offset breaks rank ties."""
        if type(data) is not bytes:
            raise ValueError("expected bytes")
        n = len(data)
        tokens = list(data)
        prev = list(range(-1, n - 1))
        following = list(range(1, n + 1))
        heap = []

        def offer(i):
            if i >= 0 and following[i] < n:
                token = self.ranks.get((tokens[i], tokens[following[i]]))
                if token is not None:
                    heappush(heap, (token, i))

        for i in range(n):
            offer(i)
        while heap:
            new, i = heappop(heap)
            j = following[i]
            if j == n or (tokens[i], tokens[j]) != self.pairs[new - 256]:
                continue  # a neighbor has consumed one of these operands
            tokens[i], tokens[j] = new, -1
            following[i] = following[j]
            if following[i] < n:
                prev[following[i]] = i
            offer(prev[i])
            offer(i)
        return [token for token in tokens if token >= 0]

    def certificate(self, data):
        ids = self.encode(data)
        self.verify(data, ids)
        return ids

    def verify(self, data, ids):
        if type(data) is not bytes or type(ids) is not list:
            raise ValueError("expected bytes and a list of token IDs")
        if self.decode(ids, limit=len(data)) != data:
            raise ValueError("lossy token stream")
        if self.reference(data) != ids:
            raise ValueError("noncanonical token stream")

    def healing(self, prompt, suffixes):
        """Compare canonical completions with all or all but one prompt ID fixed."""
        before = self.certificate(prompt)
        if not before:
            raise ValueError("no last token to retract")
        gained = []
        blocked = []
        for suffix in suffixes:
            if type(suffix) is not bytes or not suffix:
                raise ValueError("expected nonempty byte suffix")
            ids = self.certificate(prompt + suffix)
            if ids[:len(before)] != before:
                if ids[:len(before) - 1] == before[:-1]:
                    gained.append([suffix.hex(), ids[len(before) - 1:]])
                else:
                    blocked.append(suffix.hex())
        return {"prompt": prompt.hex(), "ids": before, "gained": gained, "blocked": blocked}


def example():
    """Include overlapping rules, binary data, nested runs and UTF-8 fragments."""
    pairs = [(98, 99), (97, 98), (257, 99), (97, 97), (259, 259),
             (260, 260), (261, 261), (0, 255), (263, 0),
             (0xf0, 0x9f), (0x8c, 0x8d), (265, 266), (0xc3, 0xa9),
             (116, 104), (269, 101), (32, 270), (13, 10), (0, 0), (255, 255)]
    pairs.extend((ord('0') + i, ord('0') + j) for i in range(10) for j in range(10))
    return BPE(pairs)


def samples():
    for length in range(6):
        for word in product(b"abc", repeat=length):
            yield bytes(word)
    yield from (b"\0\xff\0", bytes(range(256)), bytes(reversed(range(256))),
                "café 🌍 — 中文\0".encode(), b"\xff" * 129, b"a" * 1025,
                b"abcab" * 39, b" the the\r\n" * 19, b"0123456789" * 37,
                bytes(257), b"\0\xff\0" * 29)
    rng = Random(1729)
    for length in (7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 255, 513, 4097):
        yield rng.randbytes(length)


def obstructions():
    bpe = example()
    u, v = b"ab", b"c"
    joined = bpe.certificate(u + v)
    split = bpe.certificate(u) + bpe.certificate(v)
    left = bpe.rewrite(bpe.rewrite(b"ab") + [99])
    right = bpe.rewrite([97] + bpe.rewrite(b"bc"))
    if joined == split or left == right or joined != right:
        raise ValueError("boundary obstruction disappeared")
    # The first rule consumes every bc. Neither b nor c is a merged ID.
    if bpe.pairs[:3] != ((98, 99), (97, 98), (257, 99)):
        raise ValueError("missing dominance witness")
    if bpe.decode([258]) != u + v or joined != [97, 256]:
        raise ValueError("incorrect dead token expansion")
    for invalid in ([(256, 97)], [(257, 98), (256, 99)], [(0, 1), (0, 1)]):
        try:
            BPE(invalid)
        except ValueError:
            continue
        raise ValueError("accepted invalid merge graph")
    healing = bpe.healing(b"!a", (bytes([i]) for i in range(256)))
    if healing["gained"] != [["61", [259]], ["62", [257]]] or healing["blocked"]:
        raise ValueError("unexpected healing set")
    return {"u": u.hex(), "v": v.hex(), "joined": joined, "split": split,
            "left": left, "right": right, "dead": 258, "preempted_by": 256,
            "cycle": [[257, 98], [256, 99]], "healing": healing}
