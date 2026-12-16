# Certificate arguments and limits

## Addressing and exact reduction

Fix one request with `L` tokens, `B` slots per page and
`n = ceil(L/B)` distinct page IDs in `[0,M)`. Let `U` contain each pair
`(P[b],o)` for which `0 ≤ b < n`, `0 ≤ o < B` and `bB+o < L`.
Euclidean division gives one address in `U` for each token. On `U` the
inverse is `(p,o) ↦ B × index(P,p) + o`. Distinct IDs make the index unique.
Both compositions are identities, including on empty domains. This statement
uses one request at a time. With shared prefixes the union need not be injective.

The dense oracle reduces columns of contiguous values against scores. The
paged oracle gathers one row at a time and accumulates into each output
channel. The row check establishes equality of both operands for each
corresponding product. Equality of integer sums follows term by term.
For square `D`, dividing both outputs by the same positive integer `isqrt(D)`
preserves equality in the rationals. The recorded residual is the maximum
absolute difference of corresponding scaled components.

Each length contributes `B ceil(L/B) − L` unused tail slots. Writing
`L = aB + o` gives zero for `o=0` and `B−o` otherwise. Summing yields the
sharp `R(B−1)` bound. With a contiguous reservation `C` and nonempty sequences,
waste is `RC − sum L`, maximized at `R(C−1)`. If empty requests are allowed
and still reserve space, their worst case is `RC`. Neither metric includes
metadata or cached pages held after the final release.

## State invariants

For a physical page `p` let `N(p)` count all table entries equal to `p`.
Write `F` for free pages and `A` for resident pages. A legal state satisfies
all of the following.

1. `F` and `A` partition `[0,M)`. Each page owns a distinct buffer of `B` bytes.
   Free pages have zero bytes, empty provenance and timestamp zero.
2. Each request has exactly `ceil(L/B)` distinct resident IDs. At logical
   block `b` the page's origin chain agrees with the request through the
   visible end of that block. The resident bytes agree with the matching
   suffix of that origin. Unused bytes are outside the logical view.
3. `refs[p] = N(p)`. Thus a free page has zero references. A zero count
   also occurs for resident pages awaiting reuse or eviction.
4. Every complete resident chain has one exact radix terminal, and every
   terminal names its corresponding page. A key includes all preceding
   tokens. Partial pages have no terminal.

Initially all pages are free and no tables or terminals exist. For the
induction step, a fresh page moves exactly one ID from `F` to `A`. An
eviction performs the reverse move. A table insertion adds one to its
page count, removal subtracts one, and replacement does both. These are
the only changes to ownership and multiplicity.

| Operation | Preservation argument |
|---|---|
| `ALLOC` | A full-chain hit reuses the exact bytes. Every miss uses a fresh page. Distinct block ends have distinct prefix lengths, so even equal block payloads at different positions cannot alias. Insert each complete miss in the index. |
| `SHARE_PREFIX` | Take a bounded initial segment of tokens and its required initial table segment. Add one reference per copied ID. The last view may be shorter than the page's origin. |
| `FORK_BEAM` | Apply the same rule at the full source length. |
| `APPEND_COW` | At a boundary, start a fresh page. When completion matches an indexed chain, redirect to it without a physical write. Otherwise a shared or indexed tail moves to a fresh copy of all `B` bytes before the write. A sole unindexed tail can be written directly. Set the new origin and index a newly completed page. |
| `FREE_SEQ` | Remove the table once. Each removed entry had at least its own reference. Resident pages and terminals stay intact. |
| `EVICT_LRU_ZERO_REF` | Choose the minimum `(last, page)` among residents with `N=0`. Delete its terminal if complete, clear the page and move it to `F`. No live table can name it. |

A copy replaces exactly one reference. Its source count falls by one and
the fresh target count becomes one. The original buffer is unchanged.
An append in place requires exclusive ownership and absence from the index,
so it cannot affect another view or invalidate an indexed key. A canonical
redirect to the current ID has net reference change zero.

A compressed radix edge stores its literal bytes. Lookup consumes the whole
edge before accepting a terminal. Insertion splits at the longest matching
part of the edge and preserves both concatenated keys. Removing a terminal
prunes empty branches and concatenates unary nonterminal edges. These changes
preserve other keys even when an ancestor page is evicted. The state checker
enumerates the tree separately and compares it with complete resident origins.

`Pool.step` checks its input, stages the operation in independent buffers,
checks the resulting state and all unaffected siblings, then publishes it.
Rejections leave the prior state unchanged. The clock ticks once on success.
Reference changes and writes touch the affected pages. A read alone leaves
the clock unchanged. Staging and full scans favor verification over allocator
latency.

## What exploration covers

The reference transition function rebuilds counts from tables and uses a
flat map of origin chains. It predicts all snapshot fields, the victim and
any physical copy. The finite search enumerates allocation lengths 0 through
8, every legal prefix length, forks, single-token appends, releases and
eviction. It attempts resource failures as well as successful calls.

For each checked state the tables determine counts, origins determine
terminals, and a zero timestamp identifies a free page. The search retains
names, full tokens, tables, physical bytes, origins and the relative order
of positive timestamps, including ties. Replacing positive stamps by ranks
preserves every victim comparison. A touch writes a stamp larger than all
old stamps, and equal touches stay tied. Thus taking a step commutes with
this reduction. All remaining fields have finite domains for the stated
instance. Breadth-first traversal stops when no unseen key remains.

The finite result concerns serialized calls on this alphabet. The invariant
argument explains the general rules. The repository contains no mechanized
proof for arbitrary configurations, memory reclamation between threads or
persistence across crashes. The stale-reader example simulates one bad
interleaving with ordinary owned buffers.

## C arithmetic

For signed `w`-bit inputs, `A = 2^(w−1)` bounds every absolute element.
A score has magnitude at most `D A²`. Any partial weighted sum has
magnitude at most `L D A³`. For `L > 0` the kernel checks the latter against
`INT64_MAX` by division before any tensor access. For `L=0` there are no
products and the output is zero.

The SIMD score reduction widens each signed 32-bit product to 64 bits before
adding. In particular, two products of `−32768` by itself would overflow a
signed 32-bit sum. For the value pass, split a large score into a signed low
word and a high coefficient of `2^32`. Compute both word products and combine
them modulo `2^64`. The bound ensures the final bit pattern represents the
exact signed sum. The native dense checker instead multiplies directly in
64 bits. The Python oracle uses unbounded integers.

The API validates dimensions, alignment, representable spans, output
disjointness and table IDs. A pointer cannot convey its allocation length.
Providing live buffers of the declared sizes and preventing concurrent writes
remain caller obligations. The wide path requires AVX2 and AVX-512F. The
scalar fallback needs neither.
