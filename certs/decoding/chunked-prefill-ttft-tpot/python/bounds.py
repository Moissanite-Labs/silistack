"""Check the frontier and the obstructions by direct rational scheduling."""

from collections import defaultdict
from fractions import Fraction as Q
from math import ceil, floor, lcm


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(actual, expected):
    require(type(actual) is type(expected), "incorrect certificate type")
    if type(expected) is list:
        require(len(actual) == len(expected), "wrong table size")
        for x, y in zip(actual, expected):
            same(x, y)
    else:
        require(actual == expected, "incorrect certificate value")


def parameters(row, fields):
    require(type(row) is dict and set(row) == set(fields.split()), "wrong fields")
    p, d, hw = row['p'], row['d'], row['hardware']
    require(type(p) is int and 1 <= p <= 8192 and type(d) is int and d > 0,
            "invalid workload")
    require(type(hw) is list and len(hw) == 4 and
            all(type(x) is int and x > 0 for x in hw), "invalid rates")
    return p, d, *hw


def nondominated(records):
    """At a given gap only TTFT minimizers can survive, including ties."""
    by_gap = defaultdict(list)
    for budget, first, gap in records:
        by_gap[gap].append((budget, first))
    frontier = []
    best_time = None
    for gap in sorted(by_gap):
        time = min(t for _, t in by_gap[gap])
        if best_time is None or time < best_time:
            frontier.extend(b for b, t in by_gap[gap] if t == time)
            best_time = time
    return sorted(frontier)


def verify_frontier(row):
    p, d, f, w, s, mem = parameters(row, """
        p d hardware cap choice hz points frontier speedup overhead idle slo
        stall exclusive_gap chunk_violations blocked_streams max_chunk min_steps
        lower_ttft deadline feasible_budgets
    """)
    hz = lcm(f, mem)
    same(row['hz'], hz)
    same(row['cap'], p+d)
    choice = row['choice']
    require(type(choice) is int and 1 <= choice < p, "invalid candidate")
    ridge = ceil(Q(f*w, mem))
    require(d < ridge <= choice + d and 20 * abs(choice-ridge) <= ridge,
            "candidate outside five percent of ridge")
    require(type(row['points']) is list and len(row['points']) == p, "missing budget")

    # Elapsed and worst times are replayed in a common clock of f*mem ticks/s.
    chosen_steps = []
    for budget in range(1, p+1):
        elapsed = peak = 0
        for prefix in range(0, p, budget):
            step = min(budget, p-prefix)
            cost = max((step + d)*mem, (w + s*prefix)*f)
            elapsed += cost
            peak = max(peak, cost)
            if budget == choice:
                chosen_steps.append(Q(cost, f*mem))
        first = Q(elapsed, f*mem)
        worst = Q(peak, f*mem)
        same(row['points'][budget-1], [budget, int(first*hz), int(worst*hz)])

    frontier = nondominated(row['points'])
    same(row['frontier'], frontier)
    require(choice in frontier, "dominated candidate")
    base = max(Q(p+d, f), Q(w, mem))
    ttft, peak = sum(chosen_steps), max(chosen_steps)
    speedup, overhead = base/peak, (ttft-base)/base
    same(row['speedup'], str(speedup))
    same(row['overhead'], str(overhead))
    require(speedup >= 4 and 0 <= overhead < Q(15, 100), "insufficient tradeoff")
    same(row['idle'], '0')
    require(ttft*f == p + d*len(chosen_steps), "idle compute capacity")

    stall = max(Q(p, f), Q(w, mem))
    gap = stall + max(Q(d, f), Q(w, mem))
    same(row['stall'], str(stall))
    same(row['exclusive_gap'], str(gap))
    same(row['slo'], str(peak))
    require(gap > stall >= Q(p, f) > peak, "no blocking obstruction")
    same(row['blocked_streams'], d)
    same(row['chunk_violations'], d*sum(t > peak for t in chosen_steps))
    require(row['chunk_violations'] == 0, "late decode")
    # A bound on T alone cannot certify the memory path. Check the last prefix.
    last_prefix = (len(chosen_steps)-1)*choice
    require(Q(w + last_prefix*s, mem) <= peak, "memory path exceeds limit")

    # Any partition satisfying this gap bound must pay for d decodes in
    # each of at least steps iterations, even if its chunks have unequal size.
    q = min(row['cap']-d, floor(f*peak)-d)
    require(q >= choice, "token ceiling violated")
    steps = ceil(Q(p, q))
    lower = Q(p + d*steps, f)
    same(row['max_chunk'], q)
    same(row['min_steps'], steps)
    same(row['lower_ttft'], str(lower))
    require(lower == ttft, "capacity bound not attained")
    deadline = Q(p+d*(steps-1), f)
    same(row['deadline'], str(deadline))
    require(base <= deadline < lower, "wrong deadline separation")
    feasible = 0
    for budget, t, g in row['points']:
        prefix = ((p-1)//budget)*budget
        fits = budget <= q and w + prefix*s <= peak*mem
        require(fits == (g <= peak*hz), "inexact SLO criterion")
        if g <= peak*hz:
            require(t >= lower*hz, "capacity conservation failure")
            feasible += t <= deadline*hz
    same(row['feasible_budgets'], feasible)
    require(feasible == 0, "dual SLO feasible")


def verify_thrash(row):
    p, d, f, w, s, mem = parameters(row, """
        p d hardware outputs crossover compute table
    """)
    n = row['outputs']
    require(type(n) is int and n >= p, "not enough decode work")
    compute, weight, decode = Q(p, f), Q(w, mem), Q(d, f)
    require(weight >= decode, "drain must be bandwidth limited")
    first = max(compute+decode, weight)
    finish = first + (n-1)*weight
    total = p + d*n
    threshold = Q(p, 1 + 2*Q(mem, f*s))
    same(row['compute'], str(compute))
    same(row['crossover'], str(threshold))
    table = []
    crossed = 0
    for b in range(1, p+1):
        if p % b:
            continue
        reads = 0
        time = Q(0)
        for prefix in range(0, p, b):
            reads += prefix
            time += max(Q(d+b, f), Q(w + s*prefix, mem))
        reread = Q(s*reads, mem)
        steps = p // b
        require(2*reads == p*(steps-1), "wrong KV count")
        end = time + (n-steps)*weight
        rate = total / end
        require((reread > compute) == (b < threshold), "wrong crossover")
        require(time >= steps*weight + reread, "memory lower bound")
        if b < threshold:
            require(time > first and end > finish and rate < total/finish,
                    "missing thrashing obstruction")
            crossed += 1
        table.append([b, reads, str(reread), str(time), str(end), str(rate)])
    require(crossed > 0, "no budget below threshold")
    same(row['table'], table)


def cross_check(accounts, traces, frontiers):
    """Connect static bounds to finite, full-KV schedules and test exclusions."""
    witnesses = [r for r in accounts if (r['p'], r['d'], r['b']) == (32, 2, 16)]
    require(len(witnesses) == 1, "missing or duplicate memory witness")
    witness = witnesses[0]
    same(witness['at_ridge'], [1, 1])
    same(witness['compute_limited'], [1, 0])
    limit = Q(18, 7)
    rate = witness['hardware'][0]
    require(witness['b'] == floor(rate*limit)-witness['d'] and
            Q(witness['times'][0]) <= limit < Q(witness['times'][1]),
            "missing counterexample to compute-only test")
    for case in frontiers:
        p, d, b = case['p'], case['d'], case['choice']
        group = [t for t in traces if t['arrivals'] == [['0', p, 1]]]
        require(len(group) == 4, "missing comparison schedule")
        schedules = {(r['policy'], r['budget']): r for r in group}
        require(schedules.keys() == {('chunk', b), ('chunk', p), ('prefill', p+d),
                                     ('decode', p+d)}, "wrong comparison policies")
        for r in group:
            same(r['active'], group[0]['active'])
            same(r['cap'], case['cap'])
            same(r['hardware'], case['hardware'])
            same(r['slo'], case['slo'])
            same(len(r['active']), d)
            require(all(n >= case['min_steps'] for _, n in r['active']),
                    "stream terminates before prefill")
        chosen = schedules['chunk', b]
        big = schedules['chunk', p]
        exclusive = schedules['prefill', p+d]
        drain = schedules['decode', p+d]
        same(chosen['ttft'], [case['lower_ttft']])
        same(chosen['worst'], case['slo'])
        same(chosen['violations'], 0)
        same(exclusive['ttft'], [case['stall']])
        same(Q(big['worst'])/Q(chosen['worst']), Q(case['speedup']))
        same(Q(chosen['ttft'][0])/Q(big['ttft'][0])-1, Q(case['overhead']))
        for blocked in (big, exclusive):
            same(blocked['violations'], d)
            require(all(Q(gaps[0]) > Q(case['slo']) for gaps in blocked['itl'][:d]),
                    "unblocked stream")
        # Deferring prefill until every decoder finishes evades the premise.
        same(drain['violations'], 0)
        f, w, s, mem = case['hardware']
        n = case['min_steps']
        require(all(count == n for _, count in chosen['active']), "wrong tail length")
        initial = sum(kv for kv, _ in chosen['active'])
        first_decode = Q(w + s*initial, mem)
        require(first_decode >= Q(d, f), "expected bandwidth-limited decode")
        stall = Q(case['stall'])
        same(exclusive['worst'], str(stall + first_decode))
        decode_time = n*first_decode + Q(n*(n-1)*d*s, 2*mem)
        same(drain['ttft'], [str(stall + decode_time)])
        same(drain['worst'], str(first_decode + Q((n-1)*d*s, mem)))
        require(Q(drain['ttft'][0]) > Q(chosen['ttft'][0]), "no cost of deferral")
