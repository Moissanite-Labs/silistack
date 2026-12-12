"""Integer rANS and a small framed codec with independent digit stacks."""

from bisect import bisect_right
from itertools import accumulate
from struct import pack, unpack_from

L = 1 << 16


class Table:
    def __init__(self, frequencies):
        self.f = tuple(frequencies)
        if not self.f or any(type(f) is not int or f <= 0 for f in self.f):
            raise ValueError("positive integer frequencies required")
        self.c = tuple(accumulate(self.f, initial=0))
        self.total = self.c[-1]
        if self.total & (self.total - 1):
            raise ValueError("total must be a power of two")

    def encode(self, x, s):
        if type(x) is not int or x < 0 or type(s) is not int or not 0 <= s < len(self.f):
            raise ValueError("invalid state or symbol")
        q, u = divmod(x, self.f[s])
        return self.total * q + self.c[s] + u

    def decode(self, x):
        if type(x) is not int or x < 0:
            raise ValueError("invalid state")
        q, r = divmod(x, self.total)
        s = bisect_right(self.c, r) - 1
        return s, self.f[s] * q + r - self.c[s]

    def window(self, bits):
        if self.total > L or type(bits) is not int or bits not in (8, 16):
            raise ValueError("streaming requires M dividing L and byte or word digits")
        scale = L // self.total
        return tuple((scale * f, (scale * f) << bits) for f in self.f)


def compress(table, source, bits=8, lanes=1, trace=None):
    """Optional trace records (reduced state, encoded state) in source order."""
    windows = table.window(bits)
    if type(lanes) is not int or lanes not in (1, 16) or len(source) >= 1 << 32:
        raise ValueError("invalid lane count or block length")
    x, stacks = [L] * lanes, [[] for _ in range(lanes)]
    radix = 1 << bits
    for i in reversed(range(len(source))):
        s, lane = source[i], i % lanes
        if type(s) is not int or not 0 <= s < len(table.f):
            raise ValueError("invalid source symbol")
        lo, stop = windows[s]
        z = x[lane]
        while z >= stop:
            z, digit = divmod(z, radix)
            stacks[lane].append(digit)
        if not lo <= z < stop:
            raise ValueError("reduction outside preimage")
        x[lane] = table.encode(z, s)
        if not L <= x[lane] < radix * L:
            raise ValueError("encoder escaped normalisation window")
        if trace is not None:
            trace[i] = z, x[lane]
    frame = bytearray(pack("<I", len(source)))
    for state, stack in zip(x, stacks):
        frame.extend(pack("<II", state, len(stack)))
    for stack in stacks:
        for digit in reversed(stack):
            frame.extend(digit.to_bytes(bits // 8, "little"))
    return bytes(frame)


def decompress(table, frame, bits=8, lanes=1):
    table.window(bits)
    if type(lanes) is not int or lanes not in (1, 16) or len(frame) < 4 + 8 * lanes:
        raise ValueError("incomplete header or invalid lane count")
    n, = unpack_from("<I", frame)
    width = bits // 8
    x, pos, end = [], [], []
    cursor = 4 + 8 * lanes
    for lane in range(lanes):
        state, digits = unpack_from("<II", frame, 4 + 8 * lane)
        if not L <= state < L << bits:
            raise ValueError("invalid initial state")
        x.append(state)
        pos.append(cursor)
        cursor += digits * width
        end.append(cursor)
    if cursor != len(frame):
        raise ValueError("wrong payload size")
    out = []
    for i in range(n):
        lane = i % lanes
        s, z = table.decode(x[lane])
        while z < L:
            p = pos[lane]
            if p == end[lane]:
                raise ValueError("digit underflow")
            digit = int.from_bytes(frame[p:p+width], "little")
            z = (z << bits) | digit
            pos[lane] += width
        if z >= L << bits:
            raise ValueError("decoder escaped normalisation window")
        out.append(s)
        x[lane] = z
    if pos != end or x != [L] * lanes:
        raise ValueError("unconsumed digits or incorrect terminal state")
    return out
