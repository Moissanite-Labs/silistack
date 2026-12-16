"""Capacity, placement, byte cost and progress certificates in discrete pools."""

from fractions import Fraction
from itertools import cycle, product


SIZES = (4, 8, 16, 32)


class Invalid(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def ratio(a, b):
    return str(Fraction(a, b)) if b else None


def capacity(b, m, limit, lengths):
    n = len(lengths)
    padded = sum(((length + b - 1) // b) * b for length in lengths)
    slots = m * b
    reserved = n * limit
    used = sum(lengths)
    pages = slots * n // padded
    fixed = slots // limit
    return dict(block=b, blocks=m, limit=limit, lengths=lengths,
                padded_mean=ratio(padded, n), paged_waste=padded - used,
                contiguous_waste=reserved - used,
                paged_waste_fraction=ratio(padded - used, padded),
                contiguous_waste_fraction=ratio(reserved - used, reserved),
                waste_ratio=ratio(padded - used, reserved - used),
                paged_capacity=pages, contiguous_capacity=fixed,
                multiplier=ratio(pages, fixed))


def costs(length, entry, slot):
    prices = [entry * ((length + b - 1) // b) + Fraction(slot * (b - 1), 2)
              for b in SIZES]
    return dict(length=length, entry_bytes=entry, kv_slot_bytes=slot,
                costs=list(map(str, prices)),
                minimizers=[b for b, price in zip(SIZES, prices) if price == min(prices)])


def datasets():
    batches = []
    for b in (1,) + SIZES:
        for blocks, offset in product((1, 2, 3, 7), range(b)):
            high = b * blocks
            # Distinct lengths can have the same padded working set.
            lengths = [high - offset, high, high - b + 1, high - offset]
            batches.append(capacity(b, 127, 11 * b + 1, lengths))
        batches.append(capacity(b, 64, 8 * b, [1, b + 1, 4 * b, 1]))
        batches.append(capacity(b, 4, b, [b, b, b, b]))
        batches.append(capacity(b, 2, 3 * b, [1]))
        batches.append(capacity(b, 50, 10 * b, [1, b + 1, 2 * b + 1, 3 * b + 1]))
    prices = [costs(length, entry, slot)
              for length, entry, slot in product(
                  (1, 15, 16, 17, 31, 32, 33, 127, 256, 1024, 4097, 16384),
                  (2, 4, 8), (1, 4, 16, 32, 64, 128, 512, 4096))]
    # Each pair gives a number of full prompt blocks and a number of live owners.
    groups = [[[1, n]] * s for n in (1, 2, 4) for s in (2, 3, 5, 8)]
    groups += [[[1, 3], [2, 1]], [[3, 1], [1, 2], [2, 4]], [[5, 2], [1, 2]]]
    traces = [dict(block=b, groups=g, policy=policy)
              for b, g, policy in product(SIZES, groups, ("swap", "recompute"))]
    return {"capacity.jsonl": batches, "byte_cost.jsonl": prices, "preemption.jsonl": traces}


def admitted(slots, spans):
    """Admit a periodic stream in order, stopping at the first refusal."""
    for done, span in enumerate(cycle(spans)):
        if slots < span:
            return done
        slots -= span


def check_capacity(row, engine):
    b, m, limit, lengths = (row[k] for k in ("block", "blocks", "limit", "lengths"))
    require(0 < min(lengths) <= max(lengths) <= limit, "request outside reservation")
    pool = engine.Pool(b, m)
    shadow = {}
    for s, length in enumerate(lengths):
        shadow[s] = [s] * length
        pool.alloc_prompt(s, shadow[s])
        engine.audit(pool, shadow)
    spans = [len(pool.table[s]) * b for s in shadow]
    total = (m - len(pool.free)) * b
    waste = sum((-length) % b for length in lengths)
    n = len(lengths)
    require(sum(spans) == total == sum(lengths) + waste, "slot accounting")
    require(waste == row["paged_waste"] <= n * (b - 1), "fragmentation bound")
    require((waste == n * (b - 1)) == all(length % b == 1 % b for length in lengths),
            "tightness")
    reserved = limit * n
    lost = sum(limit - length for length in lengths)
    require(lost == row["contiguous_waste"], "fixed reservation")
    for field, a, d in (
        ("padded_mean", total, n),
        ("paged_waste_fraction", waste, total),
        ("contiguous_waste_fraction", lost, reserved),
        ("waste_ratio", waste, lost),
    ):
        check_fraction(row[field], a, d)

    # At a partial period the average need not determine exact FIFO capacity.
    require(len(set(spans)) == 1 or (m * b) % total == 0, "unjustified mean")
    pages = admitted(m * b, spans)
    fixed = admitted(m * b, [limit])
    require((pages, fixed) == (row["paged_capacity"], row["contiguous_capacity"]),
            "saturation")
    check_fraction(row["multiplier"], pages, fixed)


def check_fraction(encoded, a, d):
    if d == 0:
        require(encoded is None, "division by zero")
    else:
        require(encoded is not None and Fraction(encoded) * d == a, "fraction residual")


def check_cost(row):
    length, entry, slot = (row[k] for k in ("length", "entry_bytes", "kv_slot_bytes"))
    totals = {}
    previous = None
    for b, price in zip(SIZES, row["costs"], strict=True):
        entries = len(range(0, length, b))
        require(previous is None or entries == (previous + 1) // 2, "metadata step")
        previous = entries
        # Sum the actual padding over one period of uniformly distributed residues.
        padding = [(-r) % b for r in range(b)]
        require(max(padding) == b - 1 and 2 * sum(padding) == b * (b - 1),
                "residue distribution")
        totals[b] = Fraction(sum(entries * entry + slack * slot for slack in padding), b)
        require(Fraction(price) == totals[b], "byte cost")
    winners = [b for b in SIZES if all(totals[b] <= totals[c] for c in SIZES)]
    require(winners == row["minimizers"], "byte minimizers")
    return winners


def expect_oom(engine, pool, shadow, s):
    try:
        pool.append_token(s, -1)
    except engine.OOM:
        engine.audit(pool, shadow)
        return
    raise Invalid("accepted a block request on a full pool")


def placement(engine):
    """Try every free page of every eight-page occupancy mask."""
    class Selectable(engine.Pool):
        target = None

        def choose(self):
            if self.target is None:
                return super().choose()
            require(self.target in self.free, "selected occupied block")
            return self.target

    choices = 0
    m = 8
    for b in SIZES:
        for mask in range(1 << m):
            pool = Selectable(b, m)
            shadow = {}
            for s in range(m):
                if mask & (1 << s):
                    pool.target = s
                    shadow[s] = [s + 1] * b
                    pool.alloc_prompt(s, shadow[s])
                    engine.audit(pool, shadow)
            pool.alloc_prompt(m, [])
            shadow[m] = []
            engine.audit(pool, shadow)
            for s in list(shadow):
                if not pool.free:
                    expect_oom(engine, pool, shadow, s)
                for p in sorted(pool.free):
                    before = pool.table[s].copy()
                    pool.target = p
                    pool.append_token(s, p + 1)
                    shadow[s].append(p + 1)
                    engine.audit(pool, shadow)
                    require(pool.table[s] == before + [p], "placement ignored")
                    choices += 1
                    # Restore the mask and the request's old full block, if any.
                    pool.free_sequence(s)
                    saved = shadow.pop(s)[:-1]
                    engine.audit(pool, shadow)
                    pool.target = s
                    pool.alloc_prompt(s, saved)
                    shadow[s] = saved
                    engine.audit(pool, shadow)
    empty = m * 2 ** (m - 1)
    growing = m * (m - 1) * 2 ** (m - 2)
    require(choices == len(SIZES) * (empty + growing), "incomplete placement grid")
    return choices


def holes(engine):
    b, m = 16, 16
    pool, shadow = engine.Pool(b, m), {}
    for s in range(m):
        shadow[s] = [s + 1] * b
        pool.alloc_prompt(s, shadow[s])
        engine.audit(pool, shadow)
    for s in range(1, m, 2):
        pool.free_sequence(s)
        del shadow[s]
        engine.audit(pool, shadow)
    free = sorted(pool.free)
    require(free == list(range(1, 16, 2)) and len(free) * b == 128, "alternating layout")
    fits = [a for a in range(m - 1) if a in free and a + 1 in free]
    require(not fits, "found adjacent holes")
    shadow[m] = list(range(1, 2 * b + 1))
    pool.alloc_prompt(m, shadow[m])
    engine.audit(pool, shadow)
    for token in range(2 * b + 1, 8 * b + 1):
        pool.append_token(m, token)
        shadow[m].append(token)
        engine.audit(pool, shadow)
    require(sorted(pool.table[m]) == free and not pool.free, "lost a hole")
    expect_oom(engine, pool, shadow, m)
    return len(free)


def run_policy(row, engine, damage=False):
    """Drain a fixed cohort. Each request has exactly one final token left."""
    b, groups, policy = row["block"], row["groups"], row["policy"]
    require(policy in ("swap", "recompute"), "invalid policy")
    m = sum(k for k, _ in groups)
    require(all(0 < k < m and owners > 0 for k, owners in groups), "infeasible request")
    pool, live, origin = engine.Pool(b, m), {}, {}

    def prompt(group):
        start = 1 + group * m * b
        return list(range(start, start + groups[group][0] * b))

    for group, (_, owners) in enumerate(groups):
        root = len(live)
        for s in range(root, root + owners):
            origin[s] = group
            live[s] = prompt(group)
            if s == root:
                pool.alloc_prompt(s, live[s])
            else:
                pool.fork_sequence(root, s)
            engine.audit(pool, live)
    require(not pool.free, "preemption requires saturation")
    for s in live:
        expect_oom(engine, pool, live, s)

    # Park all except the first. Releasing a shared reference may free no page.
    parked = {}
    for s in list(live)[1:]:
        parked[s] = pool.read(s)[:] if policy == "swap" else origin[s]
        pool.free_sequence(s)
        del live[s]
        engine.audit(pool, live)
    require(pool.free, "no room after preemption")
    if damage:
        parked[1][0] += 1
    done = 0
    for s, group in origin.items():
        remaining = len(parked) + len(live)
        if s in parked:
            evicted = parked.pop(s)
            tokens = evicted if policy == "swap" else prompt(evicted)
            require(tokens == prompt(group), "restore corruption")
            pool.alloc_prompt(s, tokens)
            live[s] = prompt(group)
            engine.audit(pool, live)
        token = -(s + 2)
        pool.append_token(s, token)
        live[s].append(token)
        engine.audit(pool, live)
        require(pool.read(s) == prompt(group) + [token], "completion corruption")
        pool.free_sequence(s)
        del live[s]
        engine.audit(pool, live)
        done += 1
        require(len(parked) + len(live) == remaining - 1, "no progress")
    require(done == len(origin) and len(pool.free) == m, "incomplete drain")
    return done


def mutations(data, engine):
    sample = data["capacity.jsonl"][0]
    price = data["byte_cost.jsonl"][0]
    attempts = [
        ("fragmentation bound", lambda: check_capacity(dict(sample, paged_waste=1), engine)),
        ("fraction residual", lambda: check_capacity(dict(sample, multiplier="0"), engine)),
        ("saturation", lambda: check_capacity(dict(sample, paged_capacity=0), engine)),
        ("byte minimizers", lambda: check_cost(dict(price, minimizers=[]))),
        ("byte cost", lambda: check_cost(dict(price, costs=["0"] * 4))),
        ("restore corruption", lambda: run_policy(data["preemption.jsonl"][0], engine, True)),
        ("infeasible request", lambda: run_policy(
            dict(block=4, groups=[[3, 2]], policy="swap"), engine)),
    ]
    for reason, corrupt in attempts:
        try:
            corrupt()
        except Invalid as err:
            require(str(err) == reason, "wrong rejection")
        else:
            raise Invalid(f"undetected mutation {reason}")
    return len(attempts)


def verify(data, engine):
    for row in data["capacity.jsonl"]:
        check_capacity(row, engine)
    # Five blocks admit [1,3,1] despite floor(5/2)=2. Eight admit [4,1]
    # despite floor(8/(5/2))=3. Mean cost alone is insufficient.
    require(admitted(20, [4, 12]) == 3 and admitted(32, [16, 4]) == 2, "FIFO witnesses")
    winners = set()
    for row in data["byte_cost.jsonl"]:
        winners.update(check_cost(row))
    require(winners == set(SIZES), "incomplete optimizer coverage")
    completions = sum(run_policy(row, engine) for row in data["preemption.jsonl"])
    return dict(capacity_cases=len(data["capacity.jsonl"]), byte_cases=len(data["byte_cost.jsonl"]),
                placement_choices=placement(engine), alternating_holes_filled=holes(engine),
                preemption_cohorts=len(data["preemption.jsonl"]), preemption_completions=completions,
                memory_mutations=mutations(data, engine))
