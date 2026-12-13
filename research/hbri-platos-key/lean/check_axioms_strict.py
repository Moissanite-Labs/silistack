#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed theorem coverage, zero-axiom, and fresh kernel replay verifier.

Verifies the standalone Lean 4.36.0 HBRI intertwiner formalization package:
  1. Static hygiene and purity checks on package metadata and stripped Lean
     sources (zero CRLF, zero symlinks, zero external Lake packages, zero
     imports in HBRIIntertwiner.lean, zero forbidden axiom/tactic/escape tokens,
     positive literal denominators in all `frac` calls).
  2. Exact 1-to-1 theorem coverage and ordering equality between every
     `theorem` declaration in `HBRIIntertwiner.lean` and every `#print axioms`
     query in `VerifyAxioms.lean` (with no non-query statements permitted in
     `VerifyAxioms.lean`).
  3. Isolated clean `lake build` inside a temporary directory (leaving the
     source directory untouched with zero `.lake/` or ELF artifacts), requiring
     exit code 0 and zero compiler warnings.
  4. Uncached `lake env lean VerifyAxioms.lean` execution requiring exit code 0,
     empty stderr, exact line count N, and literal equality of every output line
     with `'<QualifiedTheorem>' does not depend on any axioms` (rejecting
     `propext`, `Quot.sound`, `Classical.choice`, `Lean.ofReduceBool`, and all
     custom axioms).
  5. Live independent kernel replay via `lake env leanchecker --fresh` on both
     `HBRIIntertwiner` and `VerifyAxioms`, requiring exit code 0 on each module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any


EXPECTED_TOOLCHAIN = "leanprover/lean4:v4.36.0"

PACKAGE_FILES = (
    "lean-toolchain",
    "lakefile.toml",
    "lake-manifest.json",
    "HBRIIntertwiner.lean",
    "VerifyAxioms.lean",
)

FORBIDDEN_HBRI_WORDS = (
    "import",
    "axiom",
    "sorry",
    "admit",
    "opaque",
    "unsafe",
    "partial",
    "noncomputable",
    "extern",
    "implemented_by",
    "csimp",
    "native_decide",
    "bv_decide",
    "decide",
    "omega",
    "simp",
    "grind",
    "Float",
    "lemma",
    "example",
    "run_cmd",
    "run_meta",
    "initialize",
    "builtin_initialize",
    "skipKernelTC",
    "byAsSorry",
    "proofAsSorry",
    "terminalTacticsAsSorry",
)

_FORBIDDEN_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9_'.])(?:" + "|".join(re.escape(w) for w in FORBIDDEN_HBRI_WORDS) + r")(?![A-Za-z0-9_'])"
)

_DECL_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_'.])(namespace|section|end|theorem)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)

_BARE_SECTION_OR_END_RE = re.compile(
    r"(?m)^[ \t]*(section|end)[ \t]*$"
)

_PRINT_AXIOMS_LINE_RE = re.compile(
    r"\A#print[ \t]+axioms[ \t]+([A-Za-z_][A-Za-z0-9_'.]*)\Z"
)

_FRAC_DEN_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_'.])frac\s+(?:\([^)\n]*\)|[^\s()\n]+)\s+([0-9]+)(?![A-Za-z0-9_'])"
)


def _fail(msg: str) -> None:
    sys.stderr.write(f"CHECK_AXIOMS_STRICT_FAIL: {msg}\n")
    raise SystemExit(1)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_strict_json(raw_text: str, label: str) -> Any:
    def _reject_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, val in pairs:
            if key in out:
                _fail(f"{label}: duplicate JSON key {key!r}")
            out[key] = val
        return out

    def _reject_const(token: str) -> Any:
        _fail(f"{label}: forbidden JSON constant {token!r}")

    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_reject_dup_pairs,
            parse_constant=_reject_const,
        )
    except json.JSONDecodeError as exc:
        _fail(f"{label}: invalid JSON ({exc})")


def strip_lean_comments_and_strings(source: str, label: str) -> str:
    """Replace Lean line comments, nested block comments, and string literals with spaces."""
    out: list[str] = []
    idx = 0
    length = len(source)
    block_depth = 0

    while idx < length:
        ch = source[idx]
        nxt = source[idx + 1] if idx + 1 < length else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                idx += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                idx += 2
            elif ch == "\n":
                out.append("\n")
                idx += 1
            else:
                out.append(" ")
                idx += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            idx += 2
            continue

        if ch == "-" and nxt == "-":
            while idx < length and source[idx] != "\n":
                out.append(" ")
                idx += 1
            continue

        if ch == '"':
            out.append(" ")
            idx += 1
            closed = False
            while idx < length:
                c_str = source[idx]
                if c_str == "\\":
                    if idx + 1 >= length:
                        _fail(f"{label}: trailing backslash in string literal")
                    out.append("  ")
                    idx += 2
                elif c_str == '"':
                    out.append(" ")
                    idx += 1
                    closed = True
                    break
                elif c_str == "\n":
                    out.append("\n")
                    idx += 1
                else:
                    out.append(" ")
                    idx += 1
            if not closed:
                _fail(f"{label}: unclosed string literal")
            continue

        out.append(ch)
        idx += 1

    if block_depth != 0:
        _fail(f"{label}: unclosed block comment (remaining depth {block_depth})")

    return "".join(out)


def extract_hbri_theorems(stripped_hbri: str) -> tuple[list[str], dict[str, int]]:
    """Verify purity of stripped HBRIIntertwiner.lean and return ordered qualified theorems."""
    bad_word = _FORBIDDEN_WORD_RE.search(stripped_hbri)
    if bad_word is not None:
        line_no = stripped_hbri.count("\n", 0, bad_word.start()) + 1
        _fail(
            f"HBRIIntertwiner.lean:{line_no}: forbidden token {bad_word.group(0)!r} in stripped source"
        )

    bare_sec = _BARE_SECTION_OR_END_RE.search(stripped_hbri)
    if bare_sec is not None:
        line_no = stripped_hbri.count("\n", 0, bare_sec.start()) + 1
        _fail(f"HBRIIntertwiner.lean:{line_no}: bare {bare_sec.group(1)!r} is not permitted")

    for m_frac in _FRAC_DEN_LITERAL_RE.finditer(stripped_hbri):
        den_val = int(m_frac.group(1))
        if den_val < 1:
            line_no = stripped_hbri.count("\n", 0, m_frac.start()) + 1
            _fail(f"HBRIIntertwiner.lean:{line_no}: non-positive frac denominator literal {den_val}")

    ns_stack: list[str] = []
    theorems: list[str] = []
    seen: set[str] = set()
    ns_counts: dict[str, int] = {}

    for m_decl in _DECL_TOKEN_RE.finditer(stripped_hbri):
        kw = m_decl.group(1)
        ident = m_decl.group(2)
        line_no = stripped_hbri.count("\n", 0, m_decl.start()) + 1
        if kw == "section":
            _fail(f"HBRIIntertwiner.lean:{line_no}: section {ident!r} is not permitted")
        elif kw == "namespace":
            for part in ident.split("."):
                ns_stack.append(part)
        elif kw == "end":
            parts = ident.split(".")
            if len(ns_stack) < len(parts) or ns_stack[-len(parts) :] != parts:
                _fail(
                    f"HBRIIntertwiner.lean:{line_no}: mismatched 'end {ident}' for stack {ns_stack!r}"
                )
            del ns_stack[-len(parts) :]
        elif kw == "theorem":
            qual = ".".join(ns_stack + [ident]) if ns_stack else ident
            if qual in seen:
                _fail(f"HBRIIntertwiner.lean:{line_no}: duplicate theorem {qual!r}")
            seen.add(qual)
            theorems.append(qual)
            ns_key = ".".join(ns_stack) if ns_stack else "<root>"
            ns_counts[ns_key] = ns_counts.get(ns_key, 0) + 1

    if ns_stack:
        _fail(f"HBRIIntertwiner.lean: unclosed namespace stack at EOF: {ns_stack!r}")
    if not theorems:
        _fail("HBRIIntertwiner.lean: zero theorems extracted")

    return theorems, ns_counts


def extract_verify_axioms_queries(stripped_verify: str) -> list[str]:
    """Parse VerifyAxioms.lean strictly, permitting only `import HBRIIntertwiner` and `#print axioms`."""
    nonempty_lines: list[tuple[int, str]] = []
    for idx, raw_line in enumerate(stripped_verify.splitlines(), start=1):
        clean_line = raw_line.strip()
        if clean_line:
            nonempty_lines.append((idx, clean_line))

    if not nonempty_lines:
        _fail("VerifyAxioms.lean: file has no active statements")

    first_line_no, first_line = nonempty_lines[0]
    if first_line != "import HBRIIntertwiner":
        _fail(
            f"VerifyAxioms.lean:{first_line_no}: expected 'import HBRIIntertwiner', got {first_line!r}"
        )

    queries: list[str] = []
    seen: set[str] = set()
    for line_no, stmt in nonempty_lines[1:]:
        m_print = _PRINT_AXIOMS_LINE_RE.match(stmt)
        if m_print is None:
            _fail(
                f"VerifyAxioms.lean:{line_no}: forbidden or malformed statement {stmt!r}"
            )
        qual = m_print.group(1)
        if qual in seen:
            _fail(f"VerifyAxioms.lean:{line_no}: duplicate #print axioms query for {qual!r}")
        seen.add(qual)
        queries.append(qual)

    if not queries:
        _fail("VerifyAxioms.lean: zero #print axioms queries found")

    return queries


def verify_package(pkg_dir: Path) -> dict[str, Any]:
    if not pkg_dir.exists() or not pkg_dir.is_dir() or pkg_dir.is_symlink():
        _fail(f"invalid package directory: {pkg_dir.name!r}")

    source_hashes: dict[str, str] = {}
    raw_texts: dict[str, str] = {}
    for fname in PACKAGE_FILES:
        fpath = pkg_dir / fname
        if fpath.is_symlink() or not fpath.is_file():
            _fail(f"missing or symlinked package file: {fname}")
        raw_bytes = fpath.read_bytes()
        if b"\r" in raw_bytes:
            _fail(f"{fname}: CRLF/CR byte detected")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            _fail(f"{fname}: invalid UTF-8 ({exc})")
        source_hashes[fname] = _sha256_bytes(raw_bytes)
        raw_texts[fname] = text

    toolchain = raw_texts["lean-toolchain"].strip()
    if toolchain != EXPECTED_TOOLCHAIN:
        _fail(f"lean-toolchain mismatch: expected {EXPECTED_TOOLCHAIN!r}, got {toolchain!r}")

    manifest_obj = _load_strict_json(raw_texts["lake-manifest.json"], "lake-manifest.json")
    if not isinstance(manifest_obj, dict) or manifest_obj.get("packages") != []:
        _fail("lake-manifest.json must declare strictly empty 'packages': []")

    stripped_hbri = strip_lean_comments_and_strings(
        raw_texts["HBRIIntertwiner.lean"], "HBRIIntertwiner.lean"
    )
    stripped_verify = strip_lean_comments_and_strings(
        raw_texts["VerifyAxioms.lean"], "VerifyAxioms.lean"
    )

    hbri_theorems, ns_counts = extract_hbri_theorems(stripped_hbri)
    verify_queries = extract_verify_axioms_queries(stripped_verify)

    hbri_set = set(hbri_theorems)
    verify_set = set(verify_queries)
    if hbri_set != verify_set:
        missing = sorted(hbri_set - verify_set)
        extra = sorted(verify_set - hbri_set)
        _fail(
            f"theorem set mismatch between HBRIIntertwiner.lean and VerifyAxioms.lean: "
            f"missing_in_verify={missing[:10]}, extra_in_verify={extra[:10]}"
        )

    if hbri_theorems != verify_queries:
        for idx, (lhs, rhs) in enumerate(zip(hbri_theorems, verify_queries)):
            if lhs != rhs:
                _fail(
                    f"theorem ordering mismatch at index {idx}: "
                    f"HBRIIntertwiner has {lhs!r}, VerifyAxioms has {rhs!r}"
                )
        _fail("theorem list length mismatch between HBRIIntertwiner.lean and VerifyAxioms.lean")

    with tempfile.TemporaryDirectory(prefix="hbri_lean4_strict_") as tmp_str:
        tmp_dir = Path(tmp_str)
        for fname in PACKAGE_FILES:
            shutil.copy2(pkg_dir / fname, tmp_dir / fname)

        build_proc = subprocess.run(
            ["lake", "build"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if build_proc.returncode != 0:
            _fail(
                f"lake build failed (rc={build_proc.returncode}): "
                f"stdout={build_proc.stdout!r} stderr={build_proc.stderr!r}"
            )
        if build_proc.stderr.strip():
            _fail(f"lake build emitted stderr output: {build_proc.stderr!r}")
        lower_build_out = build_proc.stdout.lower()
        if "warning:" in lower_build_out or "error:" in lower_build_out:
            _fail(f"lake build emitted compiler warning/error text: {build_proc.stdout!r}")

        hbri_olean = tmp_dir / ".lake" / "build" / "lib" / "lean" / "HBRIIntertwiner.olean"
        verify_olean = tmp_dir / ".lake" / "build" / "lib" / "lean" / "VerifyAxioms.olean"
        if not hbri_olean.is_file() or not verify_olean.is_file():
            _fail("expected .olean artifacts missing after lake build")

        olean_hashes = {
            "HBRIIntertwiner.olean": _sha256_bytes(hbri_olean.read_bytes()),
            "VerifyAxioms.olean": _sha256_bytes(verify_olean.read_bytes()),
        }

        verify_proc = subprocess.run(
            ["lake", "env", "lean", "VerifyAxioms.lean"],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if verify_proc.returncode != 0:
            _fail(
                f"lake env lean VerifyAxioms.lean failed (rc={verify_proc.returncode}): "
                f"stdout={verify_proc.stdout!r} stderr={verify_proc.stderr!r}"
            )
        if verify_proc.stderr.strip():
            _fail(f"VerifyAxioms.lean emitted stderr: {verify_proc.stderr!r}")

        out_lines = verify_proc.stdout.splitlines()
        if len(out_lines) != len(hbri_theorems):
            _fail(
                f"VerifyAxioms.lean output line count {len(out_lines)} != "
                f"expected theorem count {len(hbri_theorems)}"
            )

        for idx, thm in enumerate(hbri_theorems):
            expected_line = f"'{thm}' does not depend on any axioms"
            actual_line = out_lines[idx]
            if actual_line != expected_line:
                _fail(
                    f"axiom check failed at index {idx} ({thm}): "
                    f"expected {expected_line!r}, got {actual_line!r}"
                )

        checker_procs: dict[str, subprocess.Popen[str]] = {}
        for mod_name in ("HBRIIntertwiner", "VerifyAxioms"):
            checker_procs[mod_name] = subprocess.Popen(
                ["lake", "env", "leanchecker", "--fresh", mod_name],
                cwd=tmp_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

        leanchecker_status: dict[str, str] = {}
        for mod_name in ("HBRIIntertwiner", "VerifyAxioms"):
            c_out, c_err = checker_procs[mod_name].communicate()
            rc = checker_procs[mod_name].returncode
            if rc != 0:
                _fail(
                    f"leanchecker --fresh {mod_name} failed (rc={rc}): "
                    f"stdout={c_out!r} stderr={c_err!r}"
                )
            combined = f"{c_out}\n{c_err}".lower()
            if "error" in combined or "failed" in combined:
                _fail(
                    f"leanchecker --fresh {mod_name} reported error text: "
                    f"stdout={c_out!r} stderr={c_err!r}"
                )
            leanchecker_status[mod_name] = "PASS"

    return {
        "forbidden_axiom_count": 0,
        "lake_build_rc": 0,
        "lake_manifest_external_packages": 0,
        "lean_toolchain": toolchain,
        "leanchecker_fresh": leanchecker_status,
        "namespace_theorem_counts": ns_counts,
        "olean_sha256": olean_hashes,
        "one_to_one_verify_axioms_match": True,
        "source_sha256": source_hashes,
        "status": "PASS",
        "theorem_count": len(hbri_theorems),
        "zero_axiom_verified_count": len(hbri_theorems),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed theorem coverage, zero-axiom, and leanchecker --fresh verifier."
    )
    parser.add_argument(
        "package_dir",
        nargs="?",
        default=None,
        help="Optional path to the Lean 4 package directory (defaults to script parent).",
    )
    args = parser.parse_args(argv)
    pkg_dir = (
        Path(args.package_dir).resolve()
        if args.package_dir is not None
        else Path(__file__).resolve().parent
    )
    report = verify_package(pkg_dir)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
