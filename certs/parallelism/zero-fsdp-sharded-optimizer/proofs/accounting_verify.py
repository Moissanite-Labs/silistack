"""Verify the state identities, trace ring links and check minimal allocations."""

from fractions import Fraction as Q
import json
from pathlib import Path
import sys


def require(ok, why):
    if not ok:
        raise ValueError(why)


def keys(obj, *names):
    require(type(obj) is dict and obj.keys() == set(names), "field inventory")


def fraction(value):
    require(type(value) is str, "rational string")
    number = Q(value)
    require(str(number) == value, "non-canonical rational")
    return number


def check_state(proof, laws, limits):
    keys(proof, "layout", "affine_pairs", "probes")
    keys(laws, "stage_factors", "rank_factors")
    layout = proof["layout"]
    keys(layout, "master", "first_moment", "second_moment", "weight", "gradient")
    for name, component in layout.items():
        start = {"weight": 3, "gradient": 2}.get(name, 1)
        require(component == [4 if start == 1 else 2, start], "AdamW layout")

    # Coefficients in descending order after clearing N/P. Equalities here
    # hold as polynomial identities, independently of the numerical probes.
    pairs = proof["affine_pairs"]
    require(pairs == [[16, 0], [4, 12], [2, 14], [0, 16]], "state coefficients")
    require(len(limits) == len(laws["rank_factors"]) == 4 and
            len(laws["stage_factors"]) == 3, "stage count")
    for i, (a, b) in enumerate(pairs):
        require(a + b == 16, "singleton")
        if i:
            c, d = pairs[i - 1]
            k = laws["stage_factors"][i - 1]
            require(c - a == b - d == k > 0, "adjacent stages")
        # (aN+b)(N+1) - (a(N+1)+b)N = b.
        require(laws["rank_factors"][i] == b >= 0, "adjacent ranks")
        limit = limits[i]
        if a == 0:
            keys(limit, "slope")
            require(fraction(limit["slope"]) * b == 16, "linear reduction")
        else:
            keys(limit, "ceiling", "gap_numerator")
            cap, gap = fraction(limit["ceiling"]), fraction(limit["gap_numerator"])
            # cap*(aN+b)-16N is a non-negative constant.
            require(cap * a == 16 and cap * b == gap >= 0, "finite ceiling")
            require((gap > 0) == (i > 0), "strict ceiling")

    inputs = [(1, 1), (1, 2), (101, 7), (10**12, 64), (2**127 - 1, 2**61 - 1)]
    require(len(proof["probes"]) == len(inputs), "state probe count")
    for row, (p, n) in zip(proof["probes"], inputs):
        keys(row, "parameters", "ranks", "bytes", "reductions")
        require((row["parameters"], row["ranks"]) == (p, n), "probe input")
        shard = Q(p, n)
        sizes = [16 * p, 4 * p + 12 * shard, 2 * p + 14 * shard, 16 * shard]
        require(row["bytes"] == list(map(str, sizes)), "state bytes")
        require(row["reductions"] == [str(Q(16 * p, x)) for x in sizes], "reduction")


def check_ring(proof):
    keys(proof, "schedule", "element_factors", "byte_factors", "ratio", "singleton_bytes")
    two = ["gradient_scatter", "updated_weight_gather"]
    require(proof["schedule"] == [["gradient_scatter", "gradient_gather"], two, two,
                                  ["forward_gather", "backward_gather", "gradient_scatter"]],
            "collective schedule")
    legs = proof["element_factors"]
    require(legs == [len(sequence) for sequence in proof["schedule"]], "ring legs")
    # Each leg has N-1 sends of P/N elements. Remove that factor only for N>1.
    require(proof["byte_factors"] == [4, 4, 4, 6], "wire width")
    require(fraction(proof["ratio"]) * legs[0] == legs[3], "traffic ratio")
    require(proof["singleton_bytes"] == [0] * 4, "empty ring")


def trace(rings, size, legs, local):
    """Sum bytes along actual directed links, for all ranks in each group."""
    by_link = [0, 0]
    for ring in rings:
        count = len(ring)
        for i, src in enumerate(ring):
            dest = ring[(i + 1) % count]
            across = src // local != dest // local
            by_link[across] += Q(size, count) * (count - 1) * legs
    return by_link


def mean(totals, n):
    return [str(Q(x, n)) for x in totals]


def check_mesh(rows, placement):
    meshes = [(1, 1), (1, 8), (7, 1), (2, 2), (3, 5), (4, 8), (11, 7)]
    inputs = [(h, s, p) for h, s in meshes for p in (101, h * s * 1024)]
    require(len(rows) == len(inputs), "mesh coverage")
    for row, (h, s, p) in zip(rows, inputs):
        keys(row, "parameters", "hosts", "local_ranks", "flat_no_shard",
             "hierarchical_no_shard", "hybrid", "hybrid_state_bytes")
        require((row["hosts"], row["local_ranks"], row["parameters"]) == (h, s, p),
                "mesh input")
        n = h * s
        q = 2 * p
        flat = trace([range(n)], q, 2, s)
        require(row["flat_no_shard"] == mean(flat, n), "flat ring")
        stripes = [range(i, n, s) for i in range(s)]
        nodes = [range(j, j + s) for j in range(0, n, s)]
        cross = trace(stripes, Q(q, s), 2, s)
        for name, legs in [("hierarchical_no_shard", 2), ("hybrid", 3)]:
            inside = trace(nodes, q, legs, s)
            require(inside[1] == cross[0] == 0, "link locality")
            combined = [inside[0], cross[1]]
            require(row[name] == mean(combined, n), "traffic partition")
            require(sum(combined) - sum(flat) == (legs - 2) * h * q * (s - 1),
                    "excess volume")
        require(fraction(row["hybrid_state_bytes"]) * s == 16 * p, "hybrid state")

    keys(placement, "grouped", "striped")
    for name, order in [("grouped", [0, 1, 2, 3]), ("striped", [0, 2, 1, 3])]:
        require(placement[name] == mean(trace([order], 64, 2, 2), 4), "rank placement")
    require(placement["grouped"] != placement["striped"], "missing placement effect")


def check_allocation(row, tiny=False):
    extra = ["realised_reduction"] if tiny else []
    keys(row, "ranks", "alignment", "lengths", "flat_pad", "separate_pad",
         "max_flat_pad", "max_separate_pad", "blocks_saved", "local_state_bytes",
         "local_extra_bytes", "sent_bytes", *extra)
    n, align, lengths = row["ranks"], row["alignment"], row["lengths"]
    require(min(n, align, *lengths) > 0 and lengths, "allocation domain")
    grain = n * align
    total = sum(lengths)
    pad = row["flat_pad"]
    parts = row["separate_pad"]
    require(len(parts) == len(lengths), "tensor count")
    for size, extra in [(total, pad), *zip(lengths, parts)]:
        blocks, rem = divmod(size + extra, grain)
        require(rem == 0 and (blocks - 1) * grain < size <= blocks * grain,
                "minimal aligned shard")
    require(pad <= row["max_flat_pad"] == grain - 1, "flat waste")
    require(sum(parts) <= row["max_separate_pad"] == len(parts) * (grain - 1),
            "separate waste")
    require(sum(parts) - pad == grain * row["blocks_saved"] and
            0 <= row["blocks_saved"] < len(parts), "packing savings")
    require(n * row["local_state_bytes"] == 16 * (total + pad), "padded state")
    require(fraction(row["local_extra_bytes"]) == row["local_state_bytes"] - Q(16 * total, n),
            "extra state")
    require(n * row["sent_bytes"] == 3 * (n - 1) * 2 * (total + pad), "padded traffic")
    if tiny:
        require((n, align, lengths) == (8, 1, [1]), "tiny input")
        require(fraction(row["realised_reduction"]) == Q(16, row["local_state_bytes"]) == 1,
                "padded counterexample")


def check_padding(rows):
    expected = set()
    for n, a in [(1, 1), (2, 1), (3, 2), (7, 1), (8, 16), (63, 128)]:
        g = a * n
        expected.update([(n, a, (g,)), (n, a, (2**63 - 1, 4097, 1, 768, 3))])
        if g > 1:
            expected.update([(n, a, (1,)), (n, a, (1,) * min(5, g)), (n, a, (g - 1, 1, g + 1))])
    for row in rows:
        check_allocation(row)
        key = (row["ranks"], row["alignment"], tuple(row["lengths"]))
        require(key in expected, "unexpected allocation")
        expected.remove(key)
    require(not expected, "missing allocation")


def unique(items):
    obj = dict(items)
    require(len(obj) == len(items), "duplicate key")
    return obj


def reject_number(_):
    raise ValueError("inexact number")


def integers_and_strings(obj):
    if isinstance(obj, (dict, list)):
        for value in obj.values() if isinstance(obj, dict) else obj:
            integers_and_strings(value)
    else:
        require(type(obj) in (int, str), "certificate scalar type")


def check(path):
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique,
                     parse_float=reject_number, parse_constant=reject_number)
    integers_and_strings(obj)
    keys(obj, "theorems", "counterexamples")
    th, ex = obj["theorems"], obj["counterexamples"]
    keys(th, "state_bytes", "monotone_sharding", "reduction_limits", "ring_volume",
         "traffic_partition", "shard_padding")
    keys(ex, "ring_placement", "padding_erases_saving")
    check_state(th["state_bytes"], th["monotone_sharding"], th["reduction_limits"])
    check_ring(th["ring_volume"])
    check_mesh(th["traffic_partition"], ex["ring_placement"])
    check_padding(th["shard_padding"])
    check_allocation(ex["padding_erases_saving"], tiny=True)


def verify(path):
    try:
        check(path)
    except (IndexError, TypeError, KeyError, ArithmeticError) as error:
        raise ValueError("malformed certificate") from error


if __name__ == "__main__":
    try:
        verify(Path(sys.argv[1]))
    except (ValueError, OSError, IndexError) as error:
        sys.exit(f"rejected: {error}")
    print("accounting: 6 theorems, 2 counterexamples, 14 ring meshes, 27 allocations")
