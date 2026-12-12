"""Construct the per-rank state, traffic and allocation certificates."""

from fractions import Fraction as Q
import json


def state():
    # Component -> [bytes per element, first stage at which it is sharded].
    layout = {"weight": [2, 3], "gradient": [2, 2], "master": [4, 1],
              "first_moment": [4, 1], "second_moment": [4, 1]}
    pairs = []
    for stage in range(4):
        shared = sum(size for size, start in layout.values() if stage >= start)
        pairs.append([16 - shared, shared])
    probes = []
    for p, n in [(1, 1), (1, 2), (101, 7), (10**12, 64), (2**127 - 1, 2**61 - 1)]:
        sizes = [Q(p * (a * n + b), n) for a, b in pairs]
        probes.append({"parameters": p, "ranks": n, "bytes": list(map(str, sizes)),
                       "reductions": [str(Q(16 * p, size)) for size in sizes]})

    # For consecutive stages use (N - 1)/N, for consecutive ranks 1/(N(N+1)).
    laws = {"stage_factors": [left[0] - right[0] for left, right in zip(pairs, pairs[1:])],
            "rank_factors": [b for _, b in pairs]}
    limits = []
    for a, b in pairs:
        if a:
            ceiling = Q(16, a)
            limits.append({"ceiling": str(ceiling), "gap_numerator": str(ceiling * b)})
        else:
            limits.append({"slope": str(Q(16, b))})
    return {"layout": layout, "affine_pairs": pairs, "probes": probes}, laws, limits


def ring():
    schedules = [["gradient_scatter", "gradient_gather"],
                 ["gradient_scatter", "updated_weight_gather"],
                 ["gradient_scatter", "updated_weight_gather"],
                 ["forward_gather", "backward_gather", "gradient_scatter"]]
    legs = list(map(len, schedules))
    return {"schedule": schedules, "element_factors": legs,
            "byte_factors": [2 * k for k in legs], "ratio": str(Q(legs[3], legs[0])),
            "singleton_bytes": [0] * len(legs)}


def split_traffic(p, hosts, local):
    n = hosts * local
    chunk = Q(2 * p, n)
    # Each sender has exactly one outgoing link in the flat ring.
    external = hosts if hosts > 1 else 0
    flat_edge = 2 * (n - 1) * chunk
    flat = [Q(flat_edge * (n - external), n), Q(flat_edge * external, n)]
    intra = Q(2 * p * (local - 1), local)
    inter = 2 * (hosts - 1) * chunk
    return {"parameters": p, "hosts": hosts, "local_ranks": local,
            "flat_no_shard": list(map(str, flat)),
            "hierarchical_no_shard": [str(2 * intra), str(inter)],
            "hybrid": [str(3 * intra), str(inter)],
            "hybrid_state_bytes": str(Q(16 * p, local))}


def traffic():
    meshes = [(1, 1), (1, 8), (7, 1), (2, 2), (3, 5), (4, 8), (11, 7)]
    return [split_traffic(p, h, s) for h, s in meshes for p in (101, 1024 * h * s)]


def allocation(n, align, lengths):
    grain = n * align
    total = sum(lengths)
    flat = (-total) % grain
    separate = [(-length) % grain for length in lengths]
    saving = sum(separate) - flat
    return {"ranks": n, "alignment": align, "lengths": lengths, "flat_pad": flat,
            "separate_pad": separate, "blocks_saved": saving // grain,
            "max_flat_pad": grain - 1, "max_separate_pad": len(lengths) * (grain - 1),
            "local_state_bytes": 16 * ((total + flat) // n),
            "local_extra_bytes": str(Q(16 * flat, n)),
            "sent_bytes": 6 * (n - 1) * ((total + flat) // n)}


def padding():
    cases = []
    for n, align in [(1, 1), (2, 1), (3, 2), (7, 1), (8, 16), (63, 128)]:
        grain = n * align
        cases.append(allocation(n, align, [grain]))
        if grain > 1:
            cases.append(allocation(n, align, [1]))
            cases.append(allocation(n, align, [1] * min(5, grain)))
            cases.append(allocation(n, align, [grain - 1, 1, grain + 1]))
        cases.append(allocation(n, align, [2**63 - 1, 4097, 1, 768, 3]))
    return cases


def main():
    accounting, laws, limits = state()
    # Two hosts with two ranks each. One cycle groups hosts, one alternates.
    grouped = split_traffic(32, 2, 2)
    placement = {"grouped": grouped["flat_no_shard"], "striped": ["0", "96"]}
    tiny = allocation(8, 1, [1])
    tiny["realised_reduction"] = str(Q(16, tiny["local_state_bytes"]))
    proof = {
        "theorems": {"state_bytes": accounting, "monotone_sharding": laws,
                     "reduction_limits": limits, "ring_volume": ring(),
                     "traffic_partition": traffic(), "shard_padding": padding()},
        "counterexamples": {"ring_placement": placement, "padding_erases_saving": tiny}
    }
    print(json.dumps(proof, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
