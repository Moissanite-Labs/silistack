"""Exact work lower bounds and uniform-cost upper bounds."""
from fractions import Fraction as Q

from certificates import inspect, require, split_excess
from schedules import schedule


def bottleneck(name, p, m, v, rank, alpha, whole):
    """Clear denominators before constructing the heterogeneous DAG."""
    den, extra = alpha.denominator, alpha.numerator
    base = (den, den, den)
    slow = (den + extra,) * 3 if whole else (den + extra, den, den)
    args = name, p, m, v, base
    heavy = rank, slow
    events = schedule(*args, heavy=heavy)
    result = inspect(*args, events, heavy=heavy)
    work = result["busy"]
    require(work[rank] == m * v * sum(slow) == max(work), "bottleneck work")
    require([x for r, x in enumerate(work) if r != rank] == [m * v * sum(base)] * (p - 1),
            "other ranks")
    require(m % p == 0, "uniform comparison requires complete groups")
    # The same local instruction streams run no earlier if every rank slows.
    extra_ticks = (split_excess(p, m, name, slow) if name.startswith("ZB-")
                   else (p - 1) * sum(slow))
    span = result["makespan"]
    require(max(work) <= span <= max(work) + extra_ticks, "throughput sandwich")
    limit = Q(sum(base), sum(slow))
    expected = 1 / (1 + alpha) if whole else 3 / (3 + alpha)
    require(limit == expected, "asymptotic throughput")
    return {"scheme": name, "p": p, "m": m, "v": v, "rank": rank,
            "alpha": str(alpha), "slow": "FBW" if whole else "F",
            "forward_rate_ratio": str(Q(base[0], slow[0])),
            "throughput_ratio": str(limit), "work_ticks": work,
            "span_ticks": span, "upper_ticks": max(work) + extra_ticks,
            "ticks_per_unit": den * v}
