"""Checked, serial block-pool model. Each token carries one opaque payload byte.

A page records the token chain through its last valid byte. A shorter view
of that chain can share the page, even if its logical end is inside the page.
Only complete pages enter the radix index. Releasing the final reference
retains the page until an explicit eviction, including for partial pages.
"""


class PoolError(ValueError):
    """Invalid state, invalid operation, or insufficient physical space."""


def _require(condition, message):
    if not condition:
        raise PoolError(message)


def _byte(value):
    return type(value) is int and 0 <= value <= 255


def _payload(tokens):
    if type(tokens) is bytes:
        return tokens
    _require(type(tokens) in (list, tuple, bytearray) and all(map(_byte, tokens)),
             "expected byte-valued tokens")
    return bytes(tokens)


class _Node:
    def __init__(self, edge=b"", page=None):
        self.edge = edge
        self.page = page
        self.children = {}


class _Radix:
    """Compressed byte edges with physical page IDs at terminal nodes."""

    def __init__(self):
        self.root = _Node()

    def hits(self, key):
        """Yield all exact matches, including descendants of evicted pages."""
        node, offset = self.root, 0
        while offset < len(key):
            node = node.children.get(key[offset])
            if node is None or not key.startswith(node.edge, offset):
                break
            offset += len(node.edge)
            if node.page is not None:
                yield offset, node.page

    def insert(self, key, page):
        node, offset = self.root, 0
        while offset < len(key):
            first = key[offset]
            child = node.children.get(first)
            if child is None:
                node.children[first] = _Node(key[offset:], page)
                return
            edge = child.edge
            if key.startswith(edge, offset):
                offset += len(edge)
                node = child
                continue
            # Split exactly at the first mismatch or the new key's end.
            cut = 1
            while (cut < len(edge) and offset + cut < len(key)
                   and edge[cut] == key[offset + cut]):
                cut += 1
            branch = _Node(edge[:cut])
            child.edge = edge[cut:]
            node.children[first] = branch
            branch.children[child.edge[0]] = child
            node, offset = branch, offset + cut
        _require(node.page is None, "duplicate cached chain")
        node.page = page

    def remove(self, key, page):
        path = []
        node, offset = self.root, 0
        while offset < len(key):
            parent = node
            node = parent.children.get(key[offset])
            _require(node is not None and key.startswith(node.edge, offset),
                     "missing radix path")
            path.append((parent, node))
            offset += len(node.edge)
        _require(node.page == page, "wrong radix terminal")
        node.page = None
        for parent, child in reversed(path):
            if child.page is not None or len(child.children) > 1:
                break
            if child.children:
                only = next(iter(child.children.values()))
                only.edge = child.edge + only.edge
                parent.children[child.edge[0]] = only
            else:
                del parent.children[child.edge[0]]

    def items(self):
        """Check compression and routing independently of lookup."""
        stack = [(b"", self.root)]
        seen = set()
        while stack:
            prefix, node = stack.pop()
            _require(node not in seen, "cyclic or shared radix node")
            seen.add(node)
            if node is self.root:
                _require(node.edge == b"" and node.page is None, "invalid radix root")
            elif node.page is None:
                _require(len(node.children) >= 2, "uncompressed radix path")
            else:
                _require(type(node.page) is int, "invalid radix terminal")
                yield prefix, node.page
            for first, child in node.children.items():
                _require(_byte(first) and type(child.edge) is bytes
                         and child.edge and child.edge[0] == first, "bad radix edge")
                stack.append((prefix + child.edge, child))

    def clone(self):
        # Iterative even for a long chain of consecutive block boundaries.
        other = _Radix()
        stack = [(self.root, other.root)]
        while stack:
            src, dst = stack.pop()
            for key, child in src.children.items():
                duplicate = _Node(child.edge, child.page)
                dst.children[key] = duplicate
                stack.append((child, duplicate))
        return other


class Pool:
    """An executable state machine with atomic, checked transitions."""

    def __init__(self, M, B):
        _require(type(M) is int and M > 0, "invalid block count")
        _require(type(B) is int and B in (4, 8, 16, 32), "invalid block size")
        self.M, self.B, self.clock = M, B, 0
        self.free, self.used = set(range(M)), set()
        self.tables, self.tokens = {}, {}
        self.pages = [bytearray(B) for _ in range(M)]
        self.chains = [b""] * M
        self.refs, self.last = [0] * M, [0] * M
        self._index = _Radix()

    def read(self, name):
        """Gather visible bytes through the table, excluding all padding."""
        self._existing(name)
        return b"".join(self.pages[p] for p in self.tables[name])[:len(self.tokens[name])]

    def prefix(self, tokens):
        """Return the longest unbroken sequence of cached full pages."""
        pages = []
        for end, page in self._index.hits(_payload(tokens)):
            if end != (len(pages) + 1) * self.B:
                break
            pages.append(page)
        return pages

    def snapshot(self):
        """Detach a JSON-ready certificate of the complete state."""
        return {
            "M": self.M, "B": self.B, "clock": self.clock,
            "free": sorted(self.free), "used": sorted(self.used),
            "pages": [data.hex() for data in self.pages],
            "chains": [chain.hex() for chain in self.chains],
            "tables": {r: pages.copy() for r, pages in self.tables.items()},
            "tokens": {r: tokens.hex() for r, tokens in self.tokens.items()},
            "refs": self.refs.copy(), "last": self.last.copy(),
            "cache": sorted([key.hex(), p] for key, p in self._index.items()),
        }

    def check(self):
        """Recompute multiplicities, ownership and the entire expected index."""
        _require(type(self.clock) is int and self.clock >= 0, "invalid logical clock")
        _require(type(self.free) is set and type(self.used) is set
                 and all(type(p) is int for p in self.free | self.used)
                 and self.free.isdisjoint(self.used)
                 and self.free | self.used == set(range(self.M)), "pool partition")
        _require(all(len(a) == self.M for a in
                     (self.refs, self.last, self.pages, self.chains)), "pool extent")
        _require(len(set(map(id, self.pages))) == self.M, "aliased page buffers")
        expected = {}
        for p in range(self.M):
            data, chain = self.pages[p], self.chains[p]
            _require(type(data) is bytearray and len(data) == self.B, "page width")
            _require(type(chain) is bytes and len(chain) <= self.M * self.B,
                     "invalid page chain")
            _require(type(self.last[p]) is int, "timestamp type")
            if p in self.free:
                _require(not chain and not any(data) and self.last[p] == 0,
                         "dirty free page")
                continue
            _require(chain and 0 < self.last[p] <= self.clock, "unowned used page")
            width = (len(chain) - 1) % self.B + 1
            _require(data[:width] == chain[-width:], "page bytes differ from origin")
            if width == self.B:
                _require(chain not in expected, "duplicate full-page chain")
                expected[chain] = p
        _require(dict(self._index.items()) == expected, "radix index mismatch")

        _require(self.tables.keys() == self.tokens.keys(), "missing request state")
        counts = [0] * self.M
        for name, table in self.tables.items():
            chain = self.tokens[name]
            _require(type(name) is str and name and type(chain) is bytes, "request type")
            _require(type(table) is list and len(table) == self._size(len(chain)),
                     "table extent")
            _require(all(type(p) is int and p in self.used for p in table),
                     "dangling page reference")
            _require(len(set(table)) == len(table), "duplicate page in request")
            for b, p in enumerate(table):
                end = min(len(chain), (b + 1) * self.B)
                _require(len(self.chains[p]) <= (b + 1) * self.B
                         and self.chains[p].startswith(chain[:end]), "wrong page origin")
                counts[p] += 1
            _require(self.read(name) == chain, "logical bytes changed")
        _require(all(type(n) is int for n in self.refs) and counts == self.refs,
                 "reference count mismatch")

    def _clone(self):
        staged = object.__new__(Pool)
        staged.M, staged.B, staged.clock = self.M, self.B, self.clock
        staged.free, staged.used = self.free.copy(), self.used.copy()
        staged.tables = {r: table.copy() for r, table in self.tables.items()}
        staged.tokens, staged.chains = self.tokens.copy(), self.chains.copy()
        staged.pages = [page.copy() for page in self.pages]
        staged.refs, staged.last = self.refs.copy(), self.last.copy()
        staged._index = self._index.clone()
        return staged

    def step(self, operation, *args):
        """Validate, stage one transition, prove its postconditions, then publish."""
        transitions = {
            "ALLOC": (Pool._alloc, 2),
            "SHARE_PREFIX": (Pool._share, 3),
            "FORK_BEAM": (Pool._fork, 2),
            "APPEND_COW": (Pool._append, 2),
            "FREE_SEQ": (Pool._free, 1),
            "EVICT_LRU_ZERO_REF": (Pool._evict, 0),
        }
        _require(type(operation) is str and operation in transitions, "unknown operation")
        apply, arity = transitions[operation]
        _require(len(args) == arity, "wrong argument count")
        self.check()
        staged = self._clone()
        staged.clock += 1
        result = apply(staged, *args)
        staged.check()
        for name, table in self.tables.items():
            if operation in ("FREE_SEQ", "APPEND_COW") and name == args[0]:
                continue
            _require(staged.tables[name] == table and staged.tokens[name] == self.tokens[name]
                     and all(staged.pages[p] == self.pages[p] for p in table),
                     "sibling state changed")
        self.__dict__ = staged.__dict__
        return result

    def _existing(self, name):
        _require(type(name) is str and name in self.tables, "unknown request")

    def _new(self, name):
        _require(type(name) is str and name and name not in self.tables,
                 "invalid or duplicate request")

    def _size(self, length):
        return (length + self.B - 1) // self.B

    def _fresh(self):
        _require(self.free, "no free pages")
        p = min(self.free)
        self.free.remove(p)
        self.used.add(p)
        return p

    def _reference(self, p, change):
        self.refs[p] += change
        self.last[p] = self.clock

    def _alloc(self, name, tokens):
        self._new(name)
        chain = _payload(tokens)
        _require(len(chain) <= self.M * self.B, "request exceeds capacity")
        hits = dict(self._index.hits(chain))
        table = []
        for start in range(0, len(chain), self.B):
            end = start + self.B
            p = hits.get(end)
            if p is None:
                p = self._fresh()
                chunk = chain[start:end]
                self.pages[p][:len(chunk)] = chunk
                self.chains[p] = chain[:end]
                if len(chunk) == self.B:
                    self._index.insert(self.chains[p], p)
            self._reference(p, 1)
            table.append(p)
        self.tokens[name], self.tables[name] = chain, table

    def _share(self, source, dest, length):
        self._existing(source)
        self._new(dest)
        _require(type(length) is int and 0 <= length <= len(self.tokens[source]),
                 "invalid prefix length")
        self.tokens[dest] = self.tokens[source][:length]
        table = self.tables[source][:self._size(length)]
        self.tables[dest] = table
        for p in table:
            self._reference(p, 1)

    def _fork(self, source, dest):
        self._existing(source)
        self._share(source, dest, len(self.tokens[source]))

    def _append(self, name, token):
        self._existing(name)
        _require(_byte(token), "invalid token")
        chain = self.tokens[name] + bytes([token])
        table = self.tables[name]
        offset = (len(chain) - 1) % self.B
        if offset == self.B - 1:
            hit = dict(self._index.hits(chain)).get(len(chain))
            if hit is not None:
                # Completing an already cached chain requires no physical write.
                self._reference(table[-1], -1)
                table[-1] = hit
                self._reference(hit, 1)
                self.tokens[name] = chain
                return
        if offset == 0:
            p = self._fresh()
            table.append(p)
            self._reference(p, 1)
        else:
            p = table[-1]
            # A truncated view of a cached full page cannot edit its key.
            if self.refs[p] > 1 or len(self.chains[p]) % self.B == 0:
                old, p = p, self._fresh()
                self.pages[p][:] = self.pages[old]
                _require(self.pages[p] == self.pages[old], "inexact page copy")
                table[-1] = p
                self._reference(old, -1)
                self._reference(p, 1)
            self.last[p] = self.clock
        self.pages[p][offset] = token
        self.tokens[name] = self.chains[p] = chain
        if offset == self.B - 1:
            self._index.insert(chain, p)

    def _free(self, name):
        self._existing(name)
        for p in self.tables.pop(name):
            self._reference(p, -1)
        del self.tokens[name]

    def _evict(self):
        p = min((p for p in self.used if self.refs[p] == 0),
                key=lambda p: (self.last[p], p), default=None)
        _require(p is not None, "no evictable page")
        chain = self.chains[p]
        if len(chain) % self.B == 0:
            self._index.remove(chain, p)
        self.used.remove(p)
        self.free.add(p)
        self.chains[p], self.last[p] = b"", 0
        self.pages[p][:] = bytes(self.B)
        return p
