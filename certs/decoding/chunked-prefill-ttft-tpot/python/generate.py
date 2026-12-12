"""Deterministic certificate producer. Requires only the standard library."""

import hashlib
import json
import struct
import sys
from fractions import Fraction as Q
from math import ceil, lcm
from pathlib import Path


def closed(p, b, d, a, w, k):
    """Return prefix traffic, elapsed ticks and the longest step in O(1)."""
    m = (p - 1) // b
    last = p - m * b
    full = (b + d) * a
    # Among the first m chunks, exactly h reach the compute ceiling.
    h = min(m, max(0, 1 + (full - w) // (b * k)))
    series = (m - h) * (m + h - 1) // 2
    tail = max((last + d) * a, w + m * b * k)
    elapsed = h * full + (m - h) * w + series * b * k + tail
    return b * m * (m + 1) // 2, elapsed, max(full, tail)


def ticks(hardware):
    f, w, s, mem = hardware
    hz = lcm(f, mem)
    return hz, hz // f, w * (hz // mem), s * (hz // mem)


def accounts():
    machines = [[1024, 256000, 1, 1048576], [7, 31, 5, 43], [5, 17, 2, 11]]
    for p in (1, 2, 7, 32, 61, 256, 511):
        for b in sorted({1, p, max(1, p // 2), min(p, 7), min(p, 31), min(p, 252)}):
            for hardware, d, bw in zip(machines, (4, 2, 9), (Q(2), Q(31, 20), Q(1, 4))):
                f, w, s, mem = hardware
                count = ceil(Q(p, b))
                sizes = [b] * (count - 1) + [p - (count - 1) * b]
                prefixes = list(range(0, p, b))
                kv = b * (count - 1) * count // 2
                pairs = (p**2 - (count - 1) * b**2 - sizes[-1]**2) // 2
                ridge = ceil(Q(f * w, mem))
                hz, a, weight, per_kv = ticks(hardware)
                flops = int(w / bw)
                work = [(n + d) * a for n in sizes]
                transfer = [weight + i * per_kv for i in prefixes]
                yield dict(p=p, b=b, d=d, cap=b+d, bw=str(bw), hardware=hardware,
                           sizes=sizes, prefixes=prefixes, linear=p, kv=kv, pairs=pairs,
                           flops_per_token=flops, prompt_flops=p*flops,
                           joint_flops=(p+d*count)*flops, weight_read=w*count,
                           weight_saved=count*w, i_dec=str(d/bw),
                           i_piggy=[str((n+d)/bw) for n in sizes], ridge=ridge,
                           at_ridge=[int(n+d >= ridge) for n in sizes],
                           times=[str(Q(max(x, y), hz)) for x, y in zip(work, transfer)],
                           compute_limited=[int(x >= y) for x, y in zip(work, transfer)])


def trace(policy, budget, cap, hardware, active, arrivals, slo):
    """Build a schedule using integer ticks and a queue of remaining prompts."""
    f, w, s, mem = hardware
    hz = lcm(f, mem, *(Q(x[0]).denominator for x in arrivals))
    waiting = [(int(Q(t)*hz), i, length, out)
               for i, (t, length, out) in enumerate(arrivals, len(active))]
    # Each live stream stores current KV length, steps left and last emission.
    live = {i: (kv, out, 0) for i, (kv, out) in enumerate(active)}
    now = prefix = 0
    events, ttft = [], []
    gaps = [[] for _ in range(len(active) + len(arrivals))]
    while live or waiting:
        if not live:
            now = max(now, waiting[0][0])
        admit = waiting and now >= waiting[0][0] and (policy != 'decode' or not live)
        served = [] if admit and policy == 'prefill' else sorted(live)
        prompt, n, reads = -1, 0, sum(live[i][0] for i in served)
        if admit:
            arrival, prompt, length, out = waiting[0]
            n = min(length - prefix, budget, cap - len(served))
            reads += prefix
        tokens = len(served) + n
        end = now + max(tokens * (hz // f), (w + s * reads) * (hz // mem))
        events.append([str(Q(now, hz)), str(Q(end, hz)), served, prompt, n, tokens, reads])
        for i in served:
            kv, steps, last = live.pop(i)
            gaps[i].append(Q(end - last, hz))
            if steps > 1:
                live[i] = (kv + 1, steps - 1, end)
        if admit:
            prefix += n
            if prefix == length:
                waiting.pop(0)
                prefix = 0
                ttft.append(str(Q(end - arrival, hz)))
                if out > 1:
                    live[prompt] = (length + 1, out - 1, end)
        now = end
    flat = [t for stream in gaps for t in stream]
    return dict(policy=policy, budget=budget, cap=cap, hardware=hardware, active=active,
                arrivals=arrivals, slo=str(slo), events=events, ttft=ttft,
                itl=[list(map(str, stream)) for stream in gaps], worst=str(max(flat)),
                violations=sum(t > slo for t in flat))


def traces():
    # Include simultaneous arrivals, idle intervals, partial batches, changing
    # decoder populations, an exact boundary arrival and a memory bottleneck.
    cases = [
        (17, [7, 9, 2, 41], [[2, 5], [11, 9]],
         [['0', 17, 3], ['0', 13, 2], ['2/9', 1, 1], ['35', 8, 3]], Q(2)),
        (9, [4, 1, 1, 8192], [[1, 6], [17, 4], [2, 1]],
         [['3/4', 9, 4], ['1', 9, 3], ['5/2', 6, 2]], Q(3, 2)),
        (31, [13, 67, 11, 53], [[27, 8]],
         [['1/5', 19, 3], ['2/3', 31, 2], ['17/2', 5, 4]], Q(9)),
        (8, [5, 2, 1, 31], [[4, 1]],
         [['7', 8, 2], ['10', 3, 1]], Q(1)),
    ]
    for cap, hw, active, arrivals, slo in cases:
        for policy in ('prefill', 'decode'):
            yield trace(policy, cap, cap, hw, active, arrivals, slo)
        for b in (1, 3, cap // 2, cap):
            yield trace('chunk', b, cap, hw, active, arrivals, slo)
    # At the ridge, all streams have enough remaining outputs to span prefill.
    for count in (5, 9, 17):
        p = 252 * count
        live = [[i + 1, count] for i in range(4)]
        for policy, budget in (('prefill', p+4), ('decode', p+4),
                               ('chunk', p), ('chunk', 252)):
            yield trace(policy, budget, p+4, [1024, 256000, 1, 1048576],
                        live, [['0', p, 1]], Q(1, 4))
    yield trace('chunk', 6, 6, [7, 20, 1, 43], [[3, 5]],
                [['0', 31, 4], ['1/2', 17, 7]], Q(1))


def frontier():
    """Sweep every budget, taking a running minimum in TTFT order."""
    for n in (5, 9, 17):
        p, d, choice = n * 252, 4, 252
        hw = [1024, 256000, 1, 1048576]
        hz, a, w, k = ticks(hw)
        points = [[b, *closed(p, b, d, a, w, k)[1:]] for b in range(1, p + 1)]
        best, labels = None, []
        for b, first, gap in sorted(points, key=lambda r: r[1:]):
            if best is None or gap < best[1]:
                best = (first, gap)
            if (first, gap) == best:
                labels.append(b)
        _, fast, worst = points[choice - 1]
        _, base, large = points[-1]
        # A tight service limit fixes the largest possible useful prompt step.
        limit = Q(worst, hz)
        bound = Q(p + n*d, hw[0])
        deadline = bound - Q(d, hw[0])
        yield dict(p=p, d=d, hardware=hw, cap=p+d, choice=choice,
                   hz=hz, points=points, frontier=sorted(labels),
                   speedup=str(Q(large, worst)), overhead=str(Q(fast-base, base)),
                   idle=str(Q(fast, hz)-bound), slo=str(limit),
                   stall=str(Q(p, hw[0])), exclusive_gap=str(Q(p*a+w, hz)),
                   chunk_violations=0, blocked_streams=d, max_chunk=choice,
                   min_steps=n, lower_ttft=str(bound), deadline=str(deadline),
                   feasible_budgets=sum(x <= deadline*hz and y <= worst for _, x, y in points))


def thrash():
    """For each divisor, also drain the same finite amount of decode work."""
    for p, hw in [(1024, [1024, 8192, 256, 1048576]),
                  (720, [360, 3600, 36, 108000]),
                  (36, [4, 16, 1, 16])]:
        f, weights, s, mem = hw
        hz, a, w, k = ticks(hw)
        d, output = 4, p
        crossover = Q(p*f*s, f*s+2*mem)
        table = []
        for b in range(1, p+1):
            if p % b:
                continue
            c = p // b
            kv, ttft, _ = closed(p, b, d, a, w, k)
            finish = ttft + (output-c)*max(d*a, w)
            table.append([b, kv, str(Q(kv*k, hz)), str(Q(ttft, hz)),
                          str(Q(finish, hz)), str(Q((p+d*output)*hz, finish))])
        yield dict(p=p, hardware=hw, d=d, outputs=output, crossover=str(crossover),
                   compute=str(Q(p, f)), table=table)


def drift():
    def binary32(x):
        return struct.unpack('>f', struct.pack('>f', x))[0]

    def bits(x):
        return int.from_bytes(struct.pack('>f', x), 'big')

    for n, f, deadline in ((10, 20, Q(1)), (100, 200, 1-Q(1, 2**24)),
                           (1000, 2000, 1-Q(1, 2**24))):
        hw = [f, 1, 1, 2**24]
        dt = Q(2, f)
        elapsed = 0.0
        step = binary32(float(dt))
        for _ in range(n):
            elapsed = binary32(elapsed + step)
        yield dict(n=n, hardware=hw, step=str(dt), deadline=str(deadline),
                   exact=str(n*dt), step_bits=bits(step), final_bits=bits(elapsed),
                   rounded=str(Q(elapsed)), exact_ok=int(n*dt <= deadline),
                   float_ok=int(elapsed <= deadline))


def native():
    # Tick costs (compute per token, weights, cached token), including the
    # extremes of the native parser's domain and sums exceeding signed 32-bit range.
    for p in (1, 2, 5, 8, 17, 29, 64, 127, 256):
        for d, a, w, k in ((1, 10, 1, 1), (4, 32, 128, 1),
                           (8, 7, 41, 9), (128, 65536, 65536, 65536)):
            mid = max(1, p // 4)
            _, target, limit = closed(p, mid, d, a, w, k)
            cases = [(target, limit), (target-1, limit), (target, limit-1),
                     (0, 0), (2**40, 2**40)]
            for deadline, slo in cases:
                group = []
                for b in range(1, p + 1):
                    kv, first, gap = closed(p, b, d, a, w, k)
                    x, y = int(first <= deadline), int(gap <= slo)
                    group.append([p, d, a, w, k, deadline, slo, b,
                                  p, kv, first, gap, x, y, x*y])
                impossible = int(not any(row[-1] for row in group))
                for row in group:
                    yield row + [impossible]


def write(root):
    (root / 'data').mkdir(parents=True, exist_ok=True)
    sums = []
    for name, produce in [('account', accounts), ('drift', drift), ('frontier', frontier),
                          ('native', native), ('thrash', thrash), ('trace', traces)]:
        relative = f'data/{name}.jsonl'
        path = root / relative
        with path.open('wb') as out:
            for record in produce():
                out.write((json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n').encode())
        sums.append(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + relative + '\n')
    (root / 'SHA256SUMS').write_bytes(''.join(sums).encode())


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('usage: generate.py OUTPUT_DIRECTORY')
    write(Path(sys.argv[1]))
