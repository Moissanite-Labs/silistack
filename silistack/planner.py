"""Reproducible DAG planner & non-destructive clone-plan generator for SiliStack."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import re
from typing import Any

from silistack.errors import ManifestValidationError, require_ok
from silistack.manifest import resolve_model_closure, topological_sort_repos

PLAN_SCHEMA = "silistack.plan.v1"
CLONE_PLAN_SCHEMA = "silistack.clone_plan.v1"
_UNSAFE_DIR_RE = re.compile(r"[\x00-\x1f\r\n$`\"'\\;|&<>]")


def build_model_plan(doc: Mapping[str, Any], model_id: str) -> dict[str, Any]:
    """Build deterministic DAG execution plan for a flagship model."""
    closure = resolve_model_closure(doc, model_id)
    spec = doc["models"][model_id]
    steps = [
        {
            "step": idx + 1,
            "layer": repo["layer"],
            "layer_index": repo["layer_index"],
            "repo_id": repo["id"],
            "url": repo["url"],
            "pinned_commit_sha": repo["pinned_commit_sha"],
            "license": repo["license"],
            "depends_on": list(repo["depends_on"]),
            "role": repo["role"],
        }
        for idx, repo in enumerate(closure)
    ]
    plan = {
        "schema": PLAN_SCHEMA,
        "model": model_id,
        "display_name": spec["display_name"],
        "architecture_family": spec["architecture_family"],
        "upstream_base_model": spec["upstream_base_model"],
        "runtime_repo": spec["runtime_repo"],
        "huggingface_repo": spec["huggingface_repo"],
        "huggingface_collection": spec["huggingface_collection"],
        "dag_repo_order": [r["id"] for r in closure],
        "steps": steps,
        "layer_stages": list(spec["layer_stages"]),
        "verification_contracts": list(spec.get("verification_contracts", [])),
    }
    canon = json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    plan["plan_sha256"] = hashlib.sha256(canon).hexdigest()
    return plan


def render_plan_text(plan: Mapping[str, Any]) -> str:
    """Format a model plan as concise terminal text."""
    lines = [
        f"SiliStack Model Plan: {plan['display_name']} ({plan['model']})",
        f"  Upstream:   {plan['upstream_base_model']}",
        f"  Runtime:    {plan['runtime_repo']}",
        f"  HF Target:  {plan['huggingface_repo']}",
        f"  Collection: {plan['huggingface_collection']}",
        "  Topological Repo Closure:",
    ]
    for st in plan["steps"]:
        deps = ", ".join(st["depends_on"]) if st["depends_on"] else "root"
        lines.append(
            f"    {st['step']:2d}. [L{st['layer']}] {st['repo_id']} @ {st['pinned_commit_sha'][:12]} "
            f"({st['license']}, deps: {deps})"
        )
    lines.append("  Pipeline Stages:")
    for idx, stage in enumerate(plan["layer_stages"], start=1):
        lines.append(f"    {idx}. {stage['stage']} ({stage['repo']}): {stage['command']}")
    lines.append(f"  Plan SHA-256: {plan['plan_sha256']}")
    return "\n".join(lines) + "\n"


def _validate_target_dir(target_dir: str) -> str:
    cleaned = str(target_dir).strip()
    require_ok(bool(cleaned), "ERR_INVALID_TARGET_DIR", "target_dir must be non-empty", exc_type=ManifestValidationError)
    require_ok(not _UNSAFE_DIR_RE.search(cleaned), "ERR_UNSAFE_TARGET_DIR", "target_dir contains disallowed characters", exc_type=ManifestValidationError)
    parts = [p for p in cleaned.replace("\\", "/").split("/") if p]
    require_ok(".." not in parts, "ERR_PATH_TRAVERSAL", "target_dir must not contain '..'", exc_type=ManifestValidationError)
    return cleaned


def build_clone_plan(
    doc: Mapping[str, Any],
    *,
    model_id: str | None = None,
    target_dir: str = "./silistack-workspace",
    depth: int | None = None,
) -> dict[str, Any]:
    """Generate deterministic non-destructive git clone & pinned checkout plan."""
    clean_dir = _validate_target_dir(target_dir)
    if depth is not None:
        require_ok(type(depth) is int and depth >= 1, "ERR_INVALID_DEPTH", "depth must be positive int", exc_type=ManifestValidationError)
    repos = resolve_model_closure(doc, model_id) if model_id is not None else topological_sort_repos(doc)

    commands: list[dict[str, Any]] = []
    for repo in repos:
        dest = f"{clean_dir.rstrip('/')}/{repo['id']}"
        clone_argv = ["git", "clone", f"{repo['url']}.git", dest]
        if depth is not None:
            clone_argv = ["git", "clone", "--depth", str(depth), f"{repo['url']}.git", dest]
        checkout_argv = ["git", "-C", dest, "checkout", "--detach", repo["pinned_commit_sha"]]
        commands.append(
            {
                "repo_id": repo["id"],
                "layer": repo["layer"],
                "url": repo["url"],
                "pinned_commit_sha": repo["pinned_commit_sha"],
                "dest": dest,
                "clone_cmd": " ".join(clone_argv),
                "checkout_cmd": " ".join(checkout_argv),
            }
        )

    payload = {
        "schema": CLONE_PLAN_SCHEMA,
        "scope": model_id if model_id is not None else "all",
        "target_dir": clean_dir,
        "repository_count": len(commands),
        "repositories": commands,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    payload["plan_sha256"] = hashlib.sha256(canon).hexdigest()
    return payload


def render_clone_script(clone_plan: Mapping[str, Any]) -> str:
    """Render a safe bash script reproducing the pinned DAG checkout."""
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'mkdir -p -- "{clone_plan["target_dir"]}"',
    ]
    for item in clone_plan["repositories"]:
        lines.append(f'if [ ! -d "{item["dest"]}/.git" ]; then {item["clone_cmd"]}; fi')
        lines.append(item["checkout_cmd"])
    return "\n".join(lines) + "\n"
