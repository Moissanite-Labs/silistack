"""Strict no-symlink regular-file I/O and strict JSON validation helpers."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any

from .errors import StrictJsonError


def read_regular_bytes_nofollow(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> bytes:
    """Read a regular file without following symlinks and fail closed on size/type violations."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        raise StrictJsonError("FILE_MISSING", f"{path.name}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise StrictJsonError("SYMLINK_FORBIDDEN", f"Symlink forbidden: {path.name}")
    if not stat.S_ISREG(st.st_mode):
        raise StrictJsonError("NON_REGULAR_FILE", f"Not a regular file: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise StrictJsonError("NON_REGULAR_FD", f"Non-regular file descriptor: {path.name}")
        if fst.st_size > max_bytes:
            raise StrictJsonError("FILE_TOO_LARGE", f"{path.name} exceeds {max_bytes} bytes")
        raw = os.read(fd, max_bytes + 1)
    finally:
        os.close(fd)
    if len(raw) > max_bytes:
        raise StrictJsonError("FILE_TOO_LARGE", f"{path.name} exceeded read cap")
    return raw


def read_strict_utf8_lf(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> str:
    """Read UTF-8 text rejecting BOM and CRLF line endings."""
    raw = read_regular_bytes_nofollow(path, max_bytes=max_bytes)
    if raw.startswith(b"\xef\xbb\xbf"):
        raise StrictJsonError("BOM_FORBIDDEN", f"{path.name}: UTF-8 BOM forbidden")
    if b"\r" in raw:
        raise StrictJsonError("CRLF_FORBIDDEN", f"{path.name}: CRLF line ending forbidden")
    try:
        return raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise StrictJsonError("INVALID_UTF8", f"{path.name}: {exc}") from exc


def parse_strict_json_bytes(raw: bytes, *, label: str = "json") -> dict[str, Any]:
    """Parse strict JSON object rejecting BOM, CRLF, duplicate keys, and NaN/Infinity."""
    if not raw.strip():
        raise StrictJsonError("EMPTY_JSON", f"{label}: empty JSON")
    if raw.startswith(b"\xef\xbb\xbf"):
        raise StrictJsonError("BOM_FORBIDDEN", f"{label}: UTF-8 BOM forbidden")
    if b"\r" in raw:
        raise StrictJsonError("CRLF_FORBIDDEN", f"{label}: CRLF forbidden")
    try:
        text = raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise StrictJsonError("INVALID_UTF8", f"{label}: {exc}") from exc

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise StrictJsonError("JSON_DUP_KEY", f"{label}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    def _reject_const(tok: str) -> Any:
        raise StrictJsonError("JSON_NONFINITE", f"{label}: non-finite constant {tok!r}")

    try:
        obj = json.loads(text, object_pairs_hook=_no_dups, parse_constant=_reject_const)
    except StrictJsonError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJsonError("JSON_SYNTAX", f"{label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise StrictJsonError("JSON_ROOT_NOT_OBJECT", f"{label}: expected JSON object")
    return obj


def read_strict_json(path: Path, *, max_bytes: int = 64 * 1024 * 1024) -> dict[str, Any]:
    """Read and strictly validate a JSON file without following symlinks."""
    raw = read_regular_bytes_nofollow(path, max_bytes=max_bytes)
    return parse_strict_json_bytes(raw, label=path.name)


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return lowercase hexadecimal SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file_nofollow(path: Path) -> str:
    """Compute SHA-256 of a regular file without following symlinks."""
    return sha256_bytes(read_regular_bytes_nofollow(path))
