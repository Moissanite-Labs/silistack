"""Fail-closed error hierarchy for SiliStack."""

from __future__ import annotations


class SiliStackError(ValueError):
    """Base fail-closed error carrying a machine-readable error code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class ManifestValidationError(SiliStackError):
    """Raised when `stack_manifest.json` fails schema, SHA, URL, or privacy checks."""


class DagCycleError(ManifestValidationError):
    """Raised when repository dependency edges form a cycle or reference unknown nodes."""


def require_ok(
    condition: bool,
    code: str,
    message: str,
    *,
    exc_type: type[SiliStackError] = SiliStackError,
) -> None:
    """Fail-closed invariant assertion helper (zero bare `assert` statements)."""
    if not condition:
        raise exc_type(code, message)
