"""Total byte automata with independently checkable transition and mask proofs.

Token i occupies bit i. An enabled bit means some byte suffix can complete the
prefix. To stop, the current state must itself accept. With all 256 singleton
tokens, every byte suffix can also be supplied as a sequence of tokens.
"""

from collections import deque
from dataclasses import dataclass
from string import ascii_letters


def _tokens(vocab):
    tokens = tuple(vocab)
    if any(type(t) is not bytes or not t for t in tokens):
        raise ValueError("tokens must be nonempty byte strings")
    if len(set(tokens)) != len(tokens):
        raise ValueError("duplicate token")
    return tokens


def _distances(table, finals):
    """Shortest edge counts to acceptance in a byte or token transition graph."""
    incoming = [[] for _ in table]
    for source, row in enumerate(table):
        for target in set(row):
            incoming[target].append(source)
    distance = [-1] * len(table)
    queue = deque(finals)
    for q in queue:
        distance[q] = 0
    while queue:
        target = queue.popleft()
        for source in incoming[target]:
            if distance[source] == -1:
                distance[source] = distance[target] + 1
                queue.append(source)
    return distance


def _mask(row, live):
    """Pack linearly even when the vocabulary spans thousands of words."""
    packed = bytearray((len(row) + 7) // 8)
    for i, q in enumerate(row):
        if live[q]:
            packed[i // 8] |= 1 << (i % 8)
    return int.from_bytes(packed, "little")


@dataclass(frozen=True)
class DFA:
    table: tuple[tuple[int, ...], ...]
    start: int
    finals: frozenset[int]

    def __post_init__(self):
        rows = tuple(tuple(row) for row in self.table)
        final_states = tuple(self.finals)
        for q in (self.start, *final_states):
            if type(q) is not int or not 0 <= q < len(rows):
                raise ValueError("invalid start or accepting state")
        for row in rows:
            if len(row) != 256:
                raise ValueError("each state requires 256 transitions")
            if any(type(q) is not int or not 0 <= q < len(rows) for q in row):
                raise ValueError("invalid transition target")
        object.__setattr__(self, "table", rows)
        object.__setattr__(self, "finals", frozenset(final_states))

    def run(self, q, token):
        """Extend the transition to a byte string, including the empty string."""
        if type(q) is not int or not 0 <= q < len(self.table):
            raise ValueError("invalid initial state")
        if type(token) is not bytes:
            raise ValueError("expected bytes")
        for byte in token:
            q = self.table[q][byte]
        return q

    def accepts(self, data):
        return self.run(self.start, data) in self.finals

    def _lift(self, tokens):
        return [[self.run(q, t) for t in tokens] for q in range(len(self.table))]

    def token_live(self, vocab):
        """Which states can reach acceptance using complete vocabulary tokens?"""
        distance = _distances(self._lift(_tokens(vocab)), self.finals)
        return [d >= 0 for d in distance]

    def certificate(self, vocab):
        """Build the byte-liveness certificate, in vocabulary order."""
        lift = self._lift(_tokens(vocab))
        distance = _distances(self.table, self.finals)
        live = [d >= 0 for d in distance]
        masks = [_mask(row, live) for row in lift]
        return {"distance": distance, "live": live, "lift": lift, "masks": masks}

    def verify(self, vocab, cert):
        """Check the proof locally without calling the producer or running BFS.

        Every finite positive label must descend to zero. A dead state must
        have only dead successors. These conditions rule out fake live cycles
        and concealment of a path to a final state.
        """
        tokens = _tokens(vocab)
        n = len(self.table)
        if type(cert) is not dict or set(cert) != {"distance", "live", "lift", "masks"}:
            raise ValueError("wrong certificate fields")
        if any(type(v) is not list or len(v) != n for v in cert.values()):
            raise ValueError("wrong number of states")
        distance = cert["distance"]
        if any(type(d) is not int or not -1 <= d < n for d in distance):
            raise ValueError("invalid distance")
        for q, edges in enumerate(self.table):
            if q in self.finals:
                expected = 0
            else:
                best = min((distance[r] for r in edges if distance[r] >= 0), default=-1)
                expected = best + 1 if best >= 0 else -1
            if distance[q] != expected or cert["live"][q] is not (expected >= 0):
                raise ValueError(f"incorrect distance or liveness at state {q}")
            row, mask = cert["lift"][q], cert["masks"][q]
            if type(row) is not list or len(row) != len(tokens):
                raise ValueError("wrong number of tokens")
            if type(mask) is not int or mask < 0 or mask.bit_length() > len(tokens):
                raise ValueError("invalid mask or nonzero padding")
            packed = mask.to_bytes((len(tokens) + 7) // 8, "little")
            for i, token in enumerate(tokens):
                end = q
                for byte in token:
                    end = self.table[end][byte]
                if type(row[i]) is not int or row[i] != end:
                    raise ValueError(f"incorrect transition at state {q}, token {i}")
                if ((packed[i // 8] >> (i % 8)) & 1) != (distance[end] >= 0):
                    raise ValueError(f"incorrect mask at state {q}, token {i}")


class TokenTransducer:
    """Read token IDs, emit their bytes, and require a final state at end of input."""

    def __init__(self, machine, vocab, cert):
        self.tokens = _tokens(vocab)
        machine.verify(self.tokens, cert)
        self.start, self.finals = machine.start, machine.finals
        self.masks = tuple(cert["masks"])
        self.lift = tuple(tuple(row) for row in cert["lift"])

    def step(self, state, token):
        if type(state) is not int or not 0 <= state < len(self.lift):
            raise ValueError("invalid state")
        if type(token) is not int or not 0 <= token < len(self.tokens):
            raise ValueError("invalid token ID")
        if not (self.masks[state] >> token) & 1:
            raise ValueError("dead continuation")
        return self.lift[state][token], self.tokens[token]

    def decode(self, ids):
        state, out = self.start, bytearray()
        for token in ids:
            state, data = self.step(state, token)
            out.extend(data)
        if state not in self.finals:
            raise ValueError("incomplete input")
        return bytes(out)


def _total(sink, finals, edges):
    """Route every unspecified byte to a single absorbing state."""
    rows = [[sink] * 256 for _ in range(sink + 1)]
    for source, chars, dest in edges:
        for c in chars:
            if rows[source][c] != sink:
                raise ValueError("overlapping transition classes")
            rows[source][c] = dest
    return DFA(rows, 0, finals)


_DIGITS = b"0123456789"


def _number():
    start, minus, zero, whole, dot, fraction, exp, sign, power, sink = range(10)
    edges = [(start, b"-", minus), (whole, _DIGITS, whole),
             (dot, _DIGITS, fraction), (fraction, _DIGITS, fraction),
             (exp, b"+-", sign), (exp, _DIGITS, power),
             (sign, _DIGITS, power), (power, _DIGITS, power),
             (fraction, b"eE", exp)]
    for q in (start, minus):
        edges.extend([(q, b"0", zero), (q, _DIGITS[1:], whole)])
    for q in (zero, whole):
        edges.extend([(q, b".", dot), (q, b"eE", exp)])
    return _total(sink, {zero, whole, fraction, power}, edges)


def _identifier(depth):
    """One ASCII identifier enclosed in up to depth pairs of parentheses."""
    if depth < 0:
        raise ValueError("negative depth")
    initial = ascii_letters.encode("ascii") + b"_"
    inside = depth + 1
    closing = 2 * inside
    edges = []
    for d in range(depth + 1):
        edges.extend([(d, initial, inside + d),
                      (inside + d, initial + _DIGITS, inside + d)])
        if d:
            edges.extend([(d - 1, b"(", d), (inside + d, b")", closing + d - 1)])
    for d in range(1, depth):
        edges.append((closing + d, b")", closing + d - 1))
    finals = {inside, closing} if depth else {inside}
    return _total(closing + depth, finals, edges)


def _arithmetic():
    """Unsigned decimal integers separated by binary operators, no whitespace."""
    start, zero, whole, sink = range(4)
    return _total(sink, {zero, whole}, [
        (start, b"0", zero), (start, _DIGITS[1:], whole), (whole, _DIGITS, whole),
        (zero, b"+-*", start), (whole, b"+-*", start),
    ])


def grammars():
    return {"json_number": _number(), "bounded_identifier": _identifier(3),
            "arithmetic": _arithmetic()}


def vocabulary():
    return tuple(bytes([i]) for i in range(256)) + (
        b"01", b"12", b"-0", b"1.", b".25", b"1e+", b"1e+-", b"E-0", b"1.2e3",
        b"10+", b"0*", b"2-1", b"0+00", b"(_", b"((x", b"(id)", b"a_9", b"))",
        b"(((x)))", b"((((x))))", b"\x00x", b"\xc3\xa9", b"42\xff",
    )


def obstructions():
    """Prove the failure of partial token checks and restricted suffix alphabets."""
    machine, vocab = _number(), vocabulary()
    cert = machine.certificate(vocab)
    machine.verify(vocab, cert)
    bad = b"1e+-"
    trace = [machine.run(machine.start, bad[:i]) for i in range(len(bad) + 1)]
    if not all(cert["live"][q] for q in trace[:-1]) or cert["live"][trace[-1]]:
        raise ValueError("missing live-prefix obstruction")
    correct = cert["masks"][machine.start]
    index = vocab.index(bad)
    forged = correct | (1 << index)
    counterfeit = dict(cert, masks=[forged, *cert["masks"][1:]])
    try:
        machine.verify(vocab, counterfeit)
    except ValueError:
        pass
    else:
        raise ValueError("counterfeit mask passed verification")

    sparse = (bad[:-1], b".")
    state = trace[-2]
    if (state in machine.finals or not machine.accepts(sparse[0] + b"0")
            or machine.token_live(sparse)[state]):
        raise ValueError("missing restricted-vocabulary obstruction")
    return {"grammar": "json_number", "bad_token": bad.decode("ascii"),
            "token_id": index, "trace": trace, "correct_mask": correct,
            "forged_mask": forged, "restricted_vocab": [t.decode("ascii") for t in sparse],
            "live_prefix": sparse[0].decode("ascii"), "missing_suffix": "0"}
