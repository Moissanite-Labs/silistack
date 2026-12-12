"""Check the shard bijection and derive bytes from the five physical arrays."""

from copy import deepcopy
from fractions import Fraction


# Each entry is (bytes per element, first stage that shards this array).
# Parameter, gradient, master copy, first moment, second moment.
ARRAYS = ((2, 3), (2, 2), (4, 1), (4, 1), (4, 1))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def partition(tensor, n):
    require(set(tensor) == {"size", "width", "pad", "owned"}, "tensor schema")
    size, width, pad, owned = (tensor[key] for key in ("size", "width", "pad", "owned"))
    require(size > 0 and width > 0 and len(owned) == n, "invalid dimensions")
    require(size + pad == n * width and 0 <= pad < n, "padding bound")
    cursor = 0
    for rank, count in enumerate(owned):
        # Live slots must tile [0, size) in rank order. The map from local
        # slots has slope one, so endpoint checks suffice even for huge sizes.
        require(0 <= count <= width, "shard capacity")
        require(cursor == min(rank * width, size), "gap or overlap")
        require(cursor + count == min((rank + 1) * width, size), "shard boundary")
        if count:
            slots = range(count) if size <= 4096 else (0, count - 1)
            for slot in slots:
                require(divmod(cursor + slot, width) == (rank, slot), "inverse owner map")
        cursor += count
    require(cursor == size, "lost parameters")
    return owned


def check(row):
    require(set(row) == {"ranks", "tensors", "parameters", "stages", "transient",
                         "ideal_peak", "allocated_peak"}, "memory schema")
    n, tensors = row["ranks"], row["tensors"]
    require(n >= 1 and tensors, "empty layout")
    counts = [partition(t, n) for t in tensors]
    live = list(map(sum, zip(*counts, strict=True)))
    total = sum(t["size"] for t in tensors)
    require(total == row["parameters"] == sum(live), "global count")
    waste = sum(t["pad"] for t in tensors)
    capacity, remainder = divmod(total + waste, n)
    require(remainder == 0, "unbalanced allocation")

    require(len(row["stages"]) == 4, "missing stage")
    for stage, claim in enumerate(row["stages"]):
        require(set(claim) == {"mean", "global", "live", "allocated"}, "stage schema")
        replicated = sum(b for b, start in ARRAYS if stage < start)
        shared = sum(b for b, start in ARRAYS if stage >= start)
        # Coefficients of n*P and P certify the global identity for all n,P.
        require((replicated, shared) == ((16, 0), (4, 12), (2, 14), (0, 16))[stage],
                "byte polynomial")
        actual = [sum(b * (k if stage >= start else total) for b, start in ARRAYS)
                  for k in live]
        global_bytes = sum(actual)
        require(global_bytes == (n * replicated + shared) * total, "conservation")
        require(claim["live"] == actual and claim["global"] == global_bytes, "live bytes")
        require(claim["mean"] == str(Fraction(global_bytes, n)), "ideal rank bytes")
        require(claim["allocated"] == replicated * total + shared * capacity,
                "padded rank bytes")
        require(n * claim["allocated"] - global_bytes == waste * shared, "waste accounting")

    # Each layer's scratch buffer is released before loading the next.
    high = 0
    for tensor in (*tensors, *reversed(tensors)):
        high = max(high, tensor["size"] * ARRAYS[0][0])
    require(row["transient"] == high, "unsharded layer buffer")
    require(row["ideal_peak"] == str(Fraction(row["stages"][3]["mean"]) + high),
            "ideal peak")
    require(row["allocated_peak"] == row["stages"][3]["allocated"] + high, "padded peak")


def verify(rows):
    seen = set()
    for row in rows:
        check(row)
        key = row["ranks"], tuple(t["size"] for t in row["tensors"])
        require(key not in seen, "duplicate layout")
        seen.add(key)
    ranks = set(range(1, 18)) | {31, 32, 63, 64}
    for n in ranks:
        layouts = {sizes for count, sizes in seen if count == n}
        require(len(layouts) == 5 and (1,) in layouts and (2 * n,) in layouts
                and any(max(sizes) > 2**64 for sizes in layouts), "layout coverage")
    require(len(rows) == 5 * len(ranks), "layout census")

    base = next(r for r in rows if r["ranks"] == 4 and r["parameters"] == 45)
    paths = [("parameters",), ("transient",), ("ideal_peak",), ("allocated_peak",),
             ("tensors", 0, "size"), ("tensors", 1, "width"), ("tensors", 0, "pad"),
             ("tensors", 2, "owned", 0)]
    for stage in range(4):
        paths.extend([("stages", stage, key) for key in ("mean", "global", "allocated")])
        paths.append(("stages", stage, "live", 2))
    for path in paths:
        bad = deepcopy(base)
        obj = bad
        for key in path[:-1]:
            obj = obj[key]
        old = obj[path[-1]]
        obj[path[-1]] = str(Fraction(old) + 1) if isinstance(old, str) else old + 1
        try:
            check(bad)
        except ValueError:
            continue
        raise ValueError(f"accepted memory mutation {path}")
    # Keep the global count intact while moving one slot to an incorrect owner.
    bad = deepcopy(base)
    counts = bad["tensors"][1]["owned"]
    counts[0] -= 1
    counts[-1] += 1
    try:
        check(bad)
    except ValueError as exc:
        require(str(exc) == "shard boundary", "misdiagnosed ownership fault")
    else:
        raise ValueError("accepted ownership shift")
    return len(paths) + 1
