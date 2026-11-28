"""Deterministic host & manifest doctor for SiliStack."""

from __future__ import annotations

from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from silistack.errors import ManifestValidationError
from silistack.manifest import (
    canonical_manifest_sha256,
    load_manifest,
    resolve_model_closure,
    topological_sort_repos,
)

DOCTOR_SCHEMA = "silistack.doctor.v1"


def _git_head_sha(repo_dir: Path) -> str | None:
    if not (repo_dir / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=5.0,
        check=False,
    )
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def run_doctor(
    *,
    manifest_path: Path | None = None,
    workspace_root: Path | None = None,
    probe_tools: Sequence[str] = ("python3", "git", "gh"),
) -> dict[str, Any]:
    """Validate stack manifest DAG, toolchain readiness, and optional local workspace checkouts."""
    py_ver = sys.version_info
    python_ok = (py_ver.major, py_ver.minor) >= (3, 11)
    tools = {name: (shutil.which(name) is not None) for name in probe_tools}

    doc = load_manifest(manifest_path)
    ordered = topological_sort_repos(doc)
    model_closures = {
        mid: [r["id"] for r in resolve_model_closure(doc, mid)]
        for mid in sorted(doc["models"].keys())
    }

    workspace_repos: list[dict[str, Any]] | None = None
    if workspace_root is not None:
        if not workspace_root.is_dir():
            raise ManifestValidationError("ERR_WORKSPACE_MISSING", f"Workspace directory missing: {workspace_root}")
        workspace_repos = []
        for repo in ordered:
            rdir = workspace_root / repo["id"]
            present = rdir.is_dir()
            head_sha = _git_head_sha(rdir) if present else None
            workspace_repos.append(
                {
                    "id": repo["id"],
                    "present": present,
                    "pinned_commit_sha": repo["pinned_commit_sha"],
                    "head_matches_pin": (head_sha == repo["pinned_commit_sha"]) if head_sha is not None else None,
                }
            )

    cuda_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    return {
        "schema": DOCTOR_SCHEMA,
        "status": "PASS" if python_ok else "FAIL",
        "python_version": f"{py_ver.major}.{py_ver.minor}.{py_ver.micro}",
        "python_ge_311": python_ok,
        "platform": sys.platform,
        "cpu_isolated_env": (cuda_vis == ""),
        "tools_available": tools,
        "manifest_schema": doc["schema"],
        "manifest_sha256": canonical_manifest_sha256(doc),
        "dag_acyclic": True,
        "repository_count": len(ordered),
        "topological_order": [r["id"] for r in ordered],
        "models_supported": sorted(doc["models"].keys()),
        "model_closures": model_closures,
        "workspace_checkouts": workspace_repos,
    }
