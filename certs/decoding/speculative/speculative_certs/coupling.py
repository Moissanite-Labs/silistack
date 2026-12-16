"""Exact maximal couplings and sequential residual verification on finite alphabets."""

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

Distribution = tuple[Fraction, ...]
Weights = Iterable[int | Fraction]
_ZERO = Fraction(0)
_ONE = Fraction(1)


def distribution(values: Weights) -> Distribution:
    """Materialize an exact probability vector. Never round or silently rescale."""
    result = []
    for value in values:
        if type(value) not in (int, Fraction):
            raise TypeError("probabilities must be int or Fraction")
        if value < 0:
            raise ValueError("negative probability")
        result.append(Fraction(value))
    if sum(result, _ZERO) != 1:
        raise ValueError("distribution must sum to one")
    return tuple(result)


def _pairs(p: Distribution, q: Distribution):
    if len(p) != len(q):
        raise ValueError("alphabet sizes differ")
    return zip(p, q, strict=True)


def _tv(p: Distribution, q: Distribution) -> Fraction:
    return sum((abs(a - b) for a, b in _pairs(p, q)), _ZERO) / 2


def tv(p: Weights, q: Weights) -> Fraction:
    """Total variation between probability distributions on a common alphabet."""
    return _tv(distribution(p), distribution(q))


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ArithmeticError(message)


@dataclass(frozen=True, slots=True)
class Coupling:
    """A linear-space certificate. Rows of the joint law index target tokens."""

    p: Distribution
    q: Distribution
    acceptance: Distribution
    accepted: Distribution
    alpha: Fraction
    rejection: Fraction
    residual: Distribution | None
    fallback: Distribution
    output: Distribution
    dual_p: Distribution
    dual_q: Distribution

    def joint(self, i: int, j: int) -> Fraction:
        """Return P(output=i, draft=j) without constructing a dense matrix."""
        if not (0 <= i < len(self.p) and 0 <= j < len(self.q)):
            raise IndexError("token outside the alphabet")
        value = self.accepted[i] if i == j else _ZERO
        if self.residual is not None:
            value += (self.q[j] - self.accepted[j]) * self.residual[i]
        return value

    @property
    def dual_value(self) -> Fraction:
        """Objective of the transport dual maximizing diagonal mass."""
        return sum((a * u + b * v for a, b, u, v in
                    zip(self.p, self.q, self.dual_p, self.dual_q, strict=True)), _ZERO)


def couple(p: Weights, q: Weights) -> Coupling:
    """Certify the rejection sampler and its maximum possible agreement.

    A proposal outside the support of q is unreachable. Its conditional
    acceptance value is set to zero. A certain acceptance has no residual law.
    """
    p, q = distribution(p), distribution(q)
    acceptance = tuple(min(_ONE, a / b) if b else _ZERO for a, b in _pairs(p, q))
    accepted = tuple(b * rate for b, rate in _pairs(q, acceptance))
    alpha = sum(accepted, _ZERO)
    rejection = _ONE - alpha
    raw = tuple(max(_ZERO, a - b) for a, b in _pairs(p, q))
    mass = sum(raw, _ZERO)
    _require(mass == rejection == _tv(p, q), "residual mass or overlap mismatch")
    residual = tuple(r / mass for r in raw) if mass else None
    fallback = tuple(rejection * r for r in residual) if residual else (_ZERO,) * len(p)
    output = tuple(a + r for a, r in _pairs(accepted, fallback))

    # Nonnegative row and column prices covering every diagonal reward.
    u = tuple(Fraction(int(a <= b)) for a, b in _pairs(p, q))
    v = tuple(Fraction(int(a > b)) for a, b in _pairs(p, q))
    result = Coupling(p, q, acceptance, accepted, alpha, rejection, residual,
                      fallback, output, u, v)
    _require(all(x >= 0 and y >= 0 and x + y >= 1 for x, y in _pairs(u, v)),
             "infeasible transport dual")
    _require(result.dual_value == alpha, "nonzero duality gap")
    _require(all(m == min(a, b) == result.joint(i, i)
                 for i, (a, b, m) in enumerate(zip(p, q, accepted, strict=True))),
             "incorrect diagonal mass")
    _require(output == p and _tv(output, p) == 0, "output law differs from target")
    return result


@dataclass(frozen=True, slots=True)
class MultiDraft:
    """All token masses are unconditional except the final residual law."""

    by_draft: tuple[Distribution, ...]
    accepted: Distribution
    alpha: Fraction
    rejection: Fraction
    residual: Distribution | None
    fallback: Distribution
    output: Distribution


def multi_draft(p: Weights, drafts: Iterable[Weights]) -> MultiDraft:
    """Try proposals in order. Each law is conditional on reaching its turn.

    Independent parallel drafts meet this condition. For correlated draws,
    unconditional proposal marginals alone generally give the wrong laws.
    """
    p = distribution(p)
    current = p
    reach = _ONE
    zeros = (_ZERO,) * len(p)
    accepted = zeros
    branches = []
    for proposal in drafts:
        q = distribution(proposal)
        if len(q) != len(p):
            raise ValueError("alphabet sizes differ")
        if current is None:
            branches.append(zeros)
            continue
        step = couple(current, q)
        branch = tuple(reach * a for a in step.accepted)
        branches.append(branch)
        accepted = tuple(a + b for a, b in _pairs(accepted, branch))
        reach *= step.rejection
        current = step.residual
        remaining = tuple(reach * a for a in current) if current else zeros
        _require(tuple(a + b for a, b in _pairs(accepted, remaining)) == p,
                 "sequential residual invariant failed")
    fallback = tuple(reach * a for a in current) if current else zeros
    output = tuple(a + b for a, b in _pairs(accepted, fallback))
    alpha = sum(accepted, _ZERO)
    _require(output == p and alpha + reach == 1, "multi-draft law differs from target")
    return MultiDraft(tuple(branches), accepted, alpha, reach, current, fallback, output)


def _strings(vector: Distribution) -> list[str]:
    return [str(x) for x in vector]


def _example() -> Coupling:
    return couple((Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)),
                  (Fraction(1, 4), Fraction(3, 4), 0))


def bug_examples() -> dict:
    """Measure three precisely specified failure modes using rational arithmetic."""
    c = _example()
    wrong_base = tuple(a + c.rejection * b for a, b in _pairs(c.accepted, c.p))

    # An unnormalized CDF leaves a hole. Give the failure event its own token,
    # then separately measure the policy that maps the hole to the final token.
    truncated = tuple(a + c.rejection * max(_ZERO, p - q)
                      for a, p, q in zip(c.accepted, c.p, c.q, strict=True))
    hole = _ONE - sum(truncated, _ZERO)
    last = truncated[:-1] + (truncated[-1] + hole,)

    # All inputs are exactly representable in binary16. Isolate a denominator
    # flush and a reject-on-zero guard. Proposal and residual stay exact.
    f = couple((Fraction(x, 32768) for x in (9, 23, 32736)),
               (Fraction(x, 32768) for x in (1, 15, 32752)))
    normal_min = Fraction(1, 2**14)
    accepted, errors = [], []
    for i, (p, q) in enumerate(_pairs(f.p, f.q)):
        denom = q if q >= normal_min else _ZERO
        try:
            rate = min(_ONE, p / denom)
        except ZeroDivisionError:
            errors.append(i)
            rate = _ZERO
        accepted.append(q * rate)
    reject = _ONE - sum(accepted, _ZERO)
    if f.residual is None:
        raise ArithmeticError("missing residual in underflow example")
    flushed = tuple(a + reject * r for a, r in _pairs(tuple(accepted), f.residual))

    # Even with gradual underflow, below the midpoint to the smallest
    # subnormal a positive denominator rounds to zero. Isolate that one
    # denominator, holding proposal weights and every other operation exact.
    tiny = Fraction(1, 2**26)
    g = couple((Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)),
               (tiny, Fraction(1, 8), Fraction(7, 8) - tiny))
    if g.residual is None or not 0 < g.q[0] < Fraction(1, 2**25):
        raise ArithmeticError("invalid rounding example")
    lost = g.accepted[0]
    rounded = tuple((a if i else _ZERO) + (g.rejection + lost) * r
                    for i, (a, r) in enumerate(_pairs(g.accepted, g.residual)))
    tv_rounded = tv(rounded, g.p)
    _require(tv_rounded == lost * (1 - g.residual[0]) > 0, "rounding bias mismatch")

    tv_base = tv(wrong_base, c.p)
    tv_hole = tv(truncated + (hole,), c.p + (_ZERO,))
    tv_last = tv(last, c.p)
    tv_flush = tv(flushed, f.p)
    _require(tv_base > 0 and tv_hole == hole > 0 and tv_last > 0,
             "fallback counterexample lost its bias")
    _require(errors == [0] and f.q[0] < normal_min < f.p[0] and tv_flush > 0,
             "underflow counterexample failed")
    return {
        "target_fallback": {"output": _strings(wrong_base), "tv": str(tv_base)},
        "unnormalized": {
            "subprobability": _strings(truncated), "missing": str(hole),
            "tv_with_failure": str(tv_hole), "tv_if_clamped_to_last": str(tv_last),
        },
        "binary16_round_to_zero_reject": {
            "p": _strings(g.p), "q": _strings(g.q), "output": _strings(rounded),
            "tv": str(tv_rounded),
        },
        "binary16_flush_reject": {
            "p": _strings(f.p), "q": _strings(f.q), "division_by_zero": errors,
            "output": _strings(flushed), "tv": str(tv_flush),
        },
    }


def certificate() -> dict:
    """Return a compact, deterministic record of the worked examples."""
    c = _example()
    drafts = (c.q, (Fraction(1, 5), Fraction(1, 5), Fraction(3, 5)),
              (Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)))
    m = multi_draft(c.p, drafts)
    return {
        "single": {
            "p": _strings(c.p), "q": _strings(c.q),
            "alpha": str(c.alpha), "tv_pq": str(tv(c.p, c.q)),
            "residual": _strings(c.residual) if c.residual else None,
            "output": _strings(c.output), "tv": str(tv(c.output, c.p)),
            "joint": [[str(c.joint(i, j)) for j in range(len(c.q))]
                      for i in range(len(c.p))],
            "dual_p": _strings(c.dual_p), "dual_q": _strings(c.dual_q),
            "upper_bound": str(c.dual_value),
        },
        "bugs": bug_examples(),
        "multi": {
            "drafts": [_strings(q) for q in drafts],
            "by_draft": [_strings(b) for b in m.by_draft],
            "branch_masses": [str(sum(b, _ZERO)) for b in m.by_draft],
            "alpha": str(m.alpha), "rejection": str(m.rejection),
            "output": _strings(m.output), "tv": str(tv(m.output, c.p)),
        },
    }
