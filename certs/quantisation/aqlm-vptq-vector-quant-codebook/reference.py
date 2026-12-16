"""Independent checks using bit budgets, a single vector book and integer grids."""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import product


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_layouts(storage, crossover):
    # (tables, bits per index, bits per group, table entries in all books)
    layouts = [(1, 16, 16, 65536), (2, 8, 16, 512), (3, 8, 24, 768)]

    def total(n, layout):
        _, _, payload, entries = layout
        return n * payload + entries * 128

    large, split, three = layouts
    extra = total(0, large) - total(0, three)
    saving = three[2] - large[2]
    n, remainder = divmod(extra, saving)
    require(extra > 0 and saving > 0 and not remainder, "missing integral crossover")
    require(total(n, large) == total(n, three)
            and total(n-1, large) > total(n-1, three)
            and total(n+1, large) < total(n+1, three), "wrong storage ordering")
    require(crossover == {"extra_table_bits": extra, "saved_bits_per_group": saving,
                         "equal_at_groups": n, "equal_bpw": str(Q(total(n, large), 8*n))},
            "wrong crossover")
    groups = [4096, n-1, n, n+1, 2*n]
    require(all(total(g, large) - total(g, split) == 8323072 for g in groups),
            "equal index rates must give a constant bit gap")
    expected = []
    for layout in layouts:
        m, b, bits, _ = layout
        expected.append({"books": m, "index_bits": b, "index_bpw": str(Q(bits, 8)),
                         "table_bits": total(0, layout),
                         "total_bpw": [str(Q(total(g, layout), 8*g)) for g in groups]})
    require(storage == {"dimension": 8, "component_bits": 16,
                        "groups": groups, "layouts": expected}, "wrong bit accounting")


def check_single_book(additive, factorisation):
    # Decode a packed 16-bit index as eight 4-level symbols. No additive
    # reconstruction, table setup or table lookup participates in this path.
    activation = [11, -13, 5, 7, 0, -2, 17, -3]
    vectors, outputs = sha256(), sha256()
    distinct = set()
    for code in range(65536):
        row = []
        previous = 0
        for j in range(8):
            symbol = ((code >> (8+j)) & 1) + 2 * ((code >> j) & 1)
            level = (-3, -1, 1, 3)[symbol]
            row.append(3 * level + previous)
            previous = level
        packed = bytes(v % 256 for v in row)
        distinct.add(packed)
        vectors.update(packed)
        direct = sum(a * b for a, b in zip(activation, row, strict=True))
        outputs.update(direct.to_bytes(4, "big", signed=True))
    require(len(distinct) == 65536, "a codeword was lost")
    require(additive == {"dimension": 8, "component_denominator": 16,
                         "groups": len(distinct), "vector_sha256": vectors.hexdigest()},
            "the additive and single books disagree")
    require(factorisation == {
        "activation": [str(Q(v, 13)) for v in activation], "output_denominator": 208,
        "output_sha256": outputs.hexdigest(), "dense_macs": 524288,
        "setup_macs": 4096, "lookup_additions": 131072,
    }, "the lookup results or operation counts disagree")


def check_search(record):
    # All coordinates in quarters. Compare residual selection to every pair.
    x, y = 4, 2
    left = [(3, 2), (0, 0), (-8, -20), (20, 20)]
    right = [(0, 0), (4, 2), (-8, 0), (8, 8)]
    first = sorted(((x-a)**2 + (y-b)**2, i) for i, (a, b) in enumerate(left))
    require(first[0][0] < first[1][0] < first[2][0], "ambiguous beam pruning")
    pairs = sorted(((x-a-c)**2 + (y-b-d)**2, i, j)
                   for i, (a, b) in enumerate(left) for j, (c, d) in enumerate(right))
    require(pairs[0][0] == 0 < pairs[1][0], "no unique exact pair")
    search = []
    for width in (1, 2, 4):
        kept = {i for _, i in first[:width]}
        ranked = [entry for entry in pairs if entry[1] in kept]
        error, i, j = ranked[0]
        require(error < ranked[1][0] and (error > 0) == (width == 1), "wrong greedy gap")
        search.append({"width": width, "pair": [i, j], "error": str(Q(error, 16))})
    books = [[[str(Q(a, 4)), str(Q(b, 4))] for a, b in rows] for rows in (left, right)]
    require(record == {"target": ["1", "1/2"], "books": books, "search": search},
            "incorrect search result")


def check_collapse(record):
    points = list(product(range(-3, 4, 2), repeat=2))
    require(all(sum(axis) == 0 for axis in zip(*points)), "non-zero mean")
    # For any non-zero centre (a, 0), squared distance increases by a(a-2x).
    initial = [[i << 4, 0] for i in range(len(points))]
    require(all(a * (a - 2*x) > 0 for a, _ in initial[1:] for x, _ in points),
            "initial assignments not forced")
    # Active and empty clusters now all have the same mean. The first-index
    # tie rule repeats the original histogram. A book of the points uses all codes.
    sse = sum(x*x + y*y for x, y in points)
    require(len(set(points)) == 1 << 4 and sse == 160, "wrong reference sample")
    step = {"occupancies": [16] + [0]*15, "sse": str(sse), "distinct_after_update": 1}
    require(record == {"initial": initial, "rounds": [step, step],
                       "fixed_point": ["0", "0"], "lost_bits_per_index": 4},
            "incorrect collapse")


def verify(records):
    require(set(records) == {"storage", "crossover", "additive", "factorisation",
                             "greedy", "collapse"}, "incomplete additive suite")
    check_layouts(records["storage"], records["crossover"])
    check_search(records["greedy"])
    check_collapse(records["collapse"])
    check_single_book(records["additive"], records["factorisation"])
