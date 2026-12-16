"""Exact token-weighted NLL and perplexity aggregation preventing unweighted example mixing."""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

from .errors import NllAggregationError


@dataclasses.dataclass(frozen=True)
class NllAggregateResult:
    """Immutable report distinguishing exact token-weighted NLL from per-example mean."""

    token_weighted_nll: float
    perplexity: float
    total_nll_sum: float
    total_tokens: int
    example_count: int
    unweighted_example_mean_nll: float
    aggregation_skew_nats: float


class TokenWeightedNllAccumulator:
    """Neumaier-compensated token-weighted NLL accumulator with anti-mixing verification."""

    def __init__(self) -> None:
        self._sum = 0.0
        self._comp = 0.0
        self._total_tokens = 0
        self._per_example_means: list[float] = []

    def _neumaier_add(self, value: float) -> None:
        t = self._sum + value
        if abs(self._sum) >= abs(value):
            self._comp += (self._sum - t) + value
        else:
            self._comp += (value - t) + self._sum
        self._sum = t

    def add_sequence(self, token_nlls: Sequence[float], mask: Sequence[int | float] | None = None) -> tuple[float, int]:
        """Accumulate per-token NLL values for one sequence using optional active-token mask."""
        if mask is not None and len(mask) != len(token_nlls):
            raise NllAggregationError(
                "MASK_LENGTH_MISMATCH",
                f"token_nlls length ({len(token_nlls)}) != mask length ({len(mask)})",
            )
        seq_sum = 0.0
        seq_comp = 0.0
        seq_tokens = 0
        for idx, raw_val in enumerate(token_nlls):
            if isinstance(raw_val, bool):
                raise NllAggregationError("BOOL_NLL", f"Boolean value at token_nlls[{idx}]")
            val = float(raw_val)
            if not math.isfinite(val) or val < 0.0:
                raise NllAggregationError("INVALID_NLL", f"Invalid NLL at index {idx}: {val!r}")
            active = True
            if mask is not None:
                mval = mask[idx]
                if isinstance(mval, bool):
                    active = mval
                else:
                    mf = float(mval)
                    if not math.isfinite(mf) or mf not in (0.0, 1.0):
                        raise NllAggregationError("INVALID_MASK", f"Mask at [{idx}] must be 0 or 1, got {mf!r}")
                    active = mf == 1.0
            if active:
                t = seq_sum + val
                if abs(seq_sum) >= abs(val):
                    seq_comp += (seq_sum - t) + val
                else:
                    seq_comp += (val - t) + seq_sum
                seq_sum = t
                seq_tokens += 1
        if seq_tokens == 0:
            raise NllAggregationError("EMPTY_ACTIVE_TOKENS", "Sequence has zero active tokens")
        total_seq = seq_sum + seq_comp
        self._neumaier_add(total_seq)
        self._total_tokens += seq_tokens
        ex_mean = total_seq / float(seq_tokens)
        self._per_example_means.append(ex_mean)
        return ex_mean, seq_tokens

    def add_weighted_summary(self, nll_sum: float, token_count: int) -> None:
        """Accumulate a pre-summed chunk (sum_nll, active_tokens) preserving exact token weighting."""
        if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count <= 0:
            raise NllAggregationError("INVALID_TOKEN_COUNT", f"token_count must be positive int, got {token_count!r}")
        if isinstance(nll_sum, bool):
            raise NllAggregationError("BOOL_NLL", "Boolean nll_sum forbidden")
        s = float(nll_sum)
        if not math.isfinite(s) or s < 0.0:
            raise NllAggregationError("INVALID_NLL", f"Invalid nll_sum: {s!r}")
        self._neumaier_add(s)
        self._total_tokens += int(token_count)
        self._per_example_means.append(s / float(token_count))

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    @property
    def example_count(self) -> int:
        return len(self._per_example_means)

    def finalize(self) -> NllAggregateResult:
        """Return exact token-weighted NLL, perplexity, and unweighted skew diagnostic."""
        if self._total_tokens <= 0 or not self._per_example_means:
            raise NllAggregationError("ZERO_TOKENS", "Cannot finalize NLL accumulator with zero tokens")
        total_sum = self._sum + self._comp
        weighted_nll = total_sum / float(self._total_tokens)
        ppl = math.exp(min(weighted_nll, 709.0))
        ex_mean = sum(self._per_example_means) / float(len(self._per_example_means))
        return NllAggregateResult(
            token_weighted_nll=weighted_nll,
            perplexity=ppl,
            total_nll_sum=total_sum,
            total_tokens=self._total_tokens,
            example_count=len(self._per_example_means),
            unweighted_example_mean_nll=ex_mean,
            aggregation_skew_nats=abs(weighted_nll - ex_mean),
        )

    def verify_no_mixing(self, reported_nll: float, *, tol: float = 1e-9) -> NllAggregateResult:
        """Fail closed if a reported NLL differs from exact token-weighted NLL."""
        res = self.finalize()
        rep = float(reported_nll)
        if not math.isfinite(rep):
            raise NllAggregationError("INVALID_REPORTED_NLL", f"Non-finite reported NLL: {reported_nll!r}")
        if abs(rep - res.token_weighted_nll) > float(tol):
            raise NllAggregationError(
                "NLL_AGGREGATION_MIXING",
                f"Reported NLL {rep:.9f} != exact token-weighted NLL {res.token_weighted_nll:.9f} "
                f"(unweighted per-example mean={res.unweighted_example_mean_nll:.9f}, "
                f"skew={res.aggregation_skew_nats:.9f})",
            )
        return res


def aggregate_token_nll(
    sequences_nlls: Sequence[Sequence[float]],
    masks: Sequence[Sequence[int | float]] | None = None,
) -> NllAggregateResult:
    """Compute exact token-weighted NLL and perplexity across variable-length sequences."""
    if not sequences_nlls:
        raise NllAggregationError("EMPTY_DATASET", "sequences_nlls must be non-empty")
    if masks is not None and len(masks) != len(sequences_nlls):
        raise NllAggregationError("BATCH_COUNT_MISMATCH", "masks length != sequences_nlls length")
    acc = TokenWeightedNllAccumulator()
    for idx, seq in enumerate(sequences_nlls):
        m = masks[idx] if masks is not None else None
        acc.add_sequence(seq, mask=m)
    return acc.finalize()


def verify_token_weighted_vs_example_mean(
    per_example_means: Sequence[float],
    per_example_token_counts: Sequence[int],
    reported_nll: float,
    *,
    tol: float = 1e-9,
) -> NllAggregateResult:
    """Verify a reported NLL against exact token-weighted aggregation from per-example summaries."""
    if not per_example_means or len(per_example_means) != len(per_example_token_counts):
        raise NllAggregationError("SUMMARY_SHAPE_MISMATCH", "Mismatched or empty per-example summaries")
    acc = TokenWeightedNllAccumulator()
    for mean_val, tok_cnt in zip(per_example_means, per_example_token_counts):
        if isinstance(mean_val, bool):
            raise NllAggregationError("BOOL_NLL", "Boolean mean_val forbidden")
        mf = float(mean_val)
        if not math.isfinite(mf) or mf < 0.0:
            raise NllAggregationError("INVALID_NLL", f"Invalid example mean NLL: {mf!r}")
        if isinstance(tok_cnt, bool) or not isinstance(tok_cnt, int) or tok_cnt <= 0:
            raise NllAggregationError("INVALID_TOKEN_COUNT", f"Invalid token count: {tok_cnt!r}")
        acc.add_weighted_summary(mf * float(tok_cnt), tok_cnt)
    return acc.verify_no_mixing(reported_nll, tol=tol)


def compute_cross_entropy_from_logits(
    logits_seq: Sequence[Sequence[float]],
    targets: Sequence[int],
    mask: Sequence[int | float] | None = None,
    *,
    softcap: float | None = None,
) -> NllAggregateResult:
    """Pure-Python numerically stable cross-entropy with optional logit softcapping (e.g. 30.0)."""
    if len(logits_seq) != len(targets) or not targets:
        raise NllAggregationError("LOGITS_SHAPE_MISMATCH", "logits_seq and targets must be non-empty and equal length")
    if softcap is not None and (not math.isfinite(softcap) or softcap <= 0.0):
        raise NllAggregationError("INVALID_SOFTCAP", f"softcap must be positive finite, got {softcap!r}")
    token_nlls: list[float] = []
    for pos, (row, tgt_raw) in enumerate(zip(logits_seq, targets)):
        if not row:
            raise NllAggregationError("EMPTY_VOCAB_ROW", f"Empty logit row at position {pos}")
        if isinstance(tgt_raw, bool) or not isinstance(tgt_raw, int):
            raise NllAggregationError("INVALID_TARGET", f"Target at {pos} must be int")
        tgt = int(tgt_raw)
        if tgt < 0 or tgt >= len(row):
            raise NllAggregationError("TARGET_OOB", f"Target {tgt} out of [0, {len(row)}) at position {pos}")
        vals = [float(v) for v in row]
        if any(not math.isfinite(v) for v in vals):
            raise NllAggregationError("NONFINITE_LOGIT", f"Non-finite logit at position {pos}")
        if softcap is not None:
            sc = float(softcap)
            vals = [sc * math.tanh(v / sc) for v in vals]
        m = max(vals)
        lse = m + math.log(sum(math.exp(v - m) for v in vals))
        token_nlls.append(max(0.0, lse - vals[tgt]))
    return aggregate_token_nll([token_nlls], masks=[mask] if mask is not None else None)
