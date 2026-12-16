"""Fail-closed typed exceptions for silitok (all inherit ValueError)."""

from __future__ import annotations


class SilitokError(ValueError):
    """Base fail-closed error for all silitok contract violations."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"[{self.code}] {self.message}")


class TokenizerContractError(SilitokError):
    """Raised when BOS/EOS/PAD or vocabulary bounds fail contract enforcement."""


class ChatTemplateParityError(SilitokError):
    """Raised when special tokens or chat templates diverge across artifacts."""


class NllAggregationError(SilitokError):
    """Raised when NLL aggregation mixes per-example vs token-weighted means."""


class PleContractError(SilitokError):
    """Raised on invalid 262K CPU-PLE geometry, DMA hazard, or OOB token lookup."""


class StrictJsonError(SilitokError):
    """Raised on malformed, symlinked, CRLF, duplicate-key, or non-finite JSON."""
