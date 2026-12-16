"""Fail-closed error hierarchy for SiliStack."""

from __future__ import annotations


class SiliStackError(ValueError):
    """Base fail-closed error carrying a machine-readable error code."""

    exit_code: int = 2

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


class ManifestValidationError(SiliStackError):
    """Raised when `stack_manifest.json` fails schema, SHA, URL, or privacy checks."""

    exit_code = 2


class DagCycleError(ManifestValidationError):
    """Raised when repository dependency edges form a cycle or reference unknown nodes."""

    exit_code = 2


class SmokeContractError(SiliStackError):
    """Raised when checkout SHA, clean-tree, symlink, or DAG isolation contracts fail (exit 1)."""

    exit_code = 1


class SmokeRuntimeError(SiliStackError):
    """Raised when git clone, shallow fetch, or subprocess execution fails (exit 2)."""

    exit_code = 2


class HfBundleAuditError(SiliStackError):
    """Raised when the Hugging Face Flagships manifest mapping is incomplete or inconsistent (exit 1).

    ``verify_hf_flagships`` reads manifest fields only (collection presence, item
    coverage, pinned revisions, wire extensions, and visibility); it makes no
    Hugging Face request.
    """

    exit_code = 1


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
