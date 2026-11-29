"""Reproducible CPU-only CLI for SiliStack (`doctor`, `plan`, `clone-plan`, `smoke`, `selftest`)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from silistack import __version__
from silistack.doctor import run_doctor
from silistack.errors import DagCycleError, SiliStackError, SmokeContractError
from silistack.manifest import load_manifest, topological_sort_repos
from silistack.planner import (
    build_clone_plan,
    build_model_plan,
    render_clone_script,
    render_plan_text,
)
from silistack.smoke import run_smoke, validate_repo_url

SELFTEST_SCHEMA = "silistack.selftest.v1"


def run_selftest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Run deterministic pure-CPU selftest of manifest DAG, 4 model plans, offline smoke, and negative controls."""
    doc = load_manifest(manifest_path)
    doc_rep = run_doctor(manifest_path=manifest_path)
    if doc_rep["status"] != "PASS":
        raise SiliStackError("ERR_DOCTOR_FAIL", "SiliStack doctor did not pass")

    model_hashes: dict[str, str] = {}
    for model_id in ("siliqwen", "siligemma", "silqing", "holosphere"):
        plan = build_model_plan(doc, model_id)
        model_hashes[model_id] = plan["plan_sha256"]

    clone_all = build_clone_plan(doc)
    smoke_off = run_smoke(manifest_path=manifest_path, mode="offline")

    # Negative controls: cycle detection, dangling edge, unknown model, disallowed URL
    neg_codes: list[str] = []
    cyc_doc = {
        "repositories": [
            {"id": "a", "layer_index": 1, "depends_on": ["b"]},
            {"id": "b", "layer_index": 2, "depends_on": ["a"]},
        ]
    }
    try:
        topological_sort_repos(cyc_doc)
        raise SiliStackError("ERR_SELFTEST", "Cycle should have failed")
    except DagCycleError as exc:
        neg_codes.append(exc.code)

    dangling_doc = {"repositories": [{"id": "a", "layer_index": 1, "depends_on": ["missing"]}]}
    try:
        topological_sort_repos(dangling_doc)
        raise SiliStackError("ERR_SELFTEST", "Dangling dependency should have failed")
    except DagCycleError as exc:
        neg_codes.append(exc.code)

    try:
        build_model_plan(doc, "nonexistent_model")
        raise SiliStackError("ERR_SELFTEST", "Unknown model should have failed")
    except SiliStackError as exc:
        neg_codes.append(exc.code)

    try:
        validate_repo_url("https://example.invalid/untrusted/repo", is_private=False)
        raise SiliStackError("ERR_SELFTEST", "Disallowed URL should have failed")
    except SmokeContractError as exc:
        neg_codes.append(exc.code)

    out: dict[str, Any] = {
        "schema": SELFTEST_SCHEMA,
        "version": __version__,
        "status": "PASS",
        "cpu_only": True,
        "pytorch_required": False,
        "manifest_sha256": doc_rep["manifest_sha256"],
        "repository_count": doc_rep["repository_count"],
        "model_plan_sha256": model_hashes,
        "clone_all_sha256": clone_all["plan_sha256"],
        "smoke_offline_receipt_sha256": smoke_off["smoke_receipt_sha256"],
        "negative_controls": neg_codes,
    }
    canon = json.dumps(out, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    out["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return out


class _CliParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # type: ignore[override]
        raise SiliStackError("ERR_INVALID_CLI", message)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _CliParser(
        prog="silistack",
        description="Moissanite Labs end-to-end LLM stack DAG doctor, model planner, clone planner, and smoke runner.",
    )
    parser.add_argument("--version", action="version", version=f"silistack {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Verify stack manifest DAG, toolchain readiness, and workspace pins.")
    p_doc.add_argument("--manifest", type=Path, default=None, help="Override stack_manifest.json path.")
    p_doc.add_argument("--workspace", type=Path, default=None, help="Optional workspace dir containing sibling repos.")
    p_doc.add_argument("--json", action="store_true", help="Emit canonical JSON output.")

    p_plan = sub.add_parser("plan", help="Emit reproducible DAG execution plan for a flagship model.")
    p_plan.add_argument(
        "--model",
        required=True,
        help="Target flagship model (siliqwen, siligemma, silqing, holosphere).",
    )
    p_plan.add_argument("--manifest", type=Path, default=None, help="Override stack_manifest.json path.")
    p_plan.add_argument("--json", action="store_true", help="Emit canonical JSON output.")

    p_clone = sub.add_parser("clone-plan", help="Emit pinned git clone & checkout plan across stack DAG.")
    p_clone.add_argument(
        "--model",
        default=None,
        help="Optional flagship model filter (default: all stack repos).",
    )
    p_clone.add_argument("--target-dir", default="./silistack-workspace", help="Destination workspace directory.")
    p_clone.add_argument("--depth", type=int, default=None, help="Optional git clone --depth.")
    p_clone.add_argument("--shell", action="store_true", help="Render executable bash script instead of JSON.")
    p_clone.add_argument("--manifest", type=Path, default=None, help="Override stack_manifest.json path.")
    p_clone.add_argument("--json", action="store_true", help="Emit canonical JSON output.")

    p_smoke = sub.add_parser(
        "smoke",
        help="Run hardened cross-repo DAG, codec-boundary, and pinned-SHA smoke verification.",
    )
    mode_group = p_smoke.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="Run strictly offline contract & optional local workspace verification (default; 0 network calls).",
    )
    mode_group.add_argument(
        "--online",
        action="store_true",
        help="Run pinned shallow git fetch (--depth 1 <pinned_sha>) and isolated -I -B probes.",
    )
    p_smoke.add_argument(
        "--model",
        default=None,
        help="Optional flagship model filter (siliqwen, siligemma, silqing, holosphere).",
    )
    p_smoke.add_argument("--workspace", type=Path, default=None, help="Optional local workspace directory.")
    p_smoke.add_argument("--manifest", type=Path, default=None, help="Override stack_manifest.json path.")
    p_smoke.add_argument("--fetch-timeout", type=float, default=60.0, help="Per-repo git fetch timeout in seconds.")
    p_smoke.add_argument("--check-timeout", type=float, default=30.0, help="Per-layer isolation check timeout in seconds.")
    p_smoke.add_argument("--json", action="store_true", help="Emit canonical JSON output.")

    p_st = sub.add_parser("selftest", help="Run pure-CPU deterministic selftest across manifest, planner, and smoke.")
    p_st.add_argument("--manifest", type=Path, default=None, help="Override stack_manifest.json path.")
    p_st.add_argument("--json", action="store_true", help="Emit canonical JSON output.")

    args: Any = None
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "doctor":
            rep = run_doctor(manifest_path=args.manifest, workspace_root=args.workspace)
            if args.json:
                sys.stdout.write(json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
            else:
                sys.stdout.write(
                    f"silistack doctor {rep['status']}: repos={rep['repository_count']} "
                    f"models={','.join(rep['models_supported'])} "
                    f"manifest_sha256={rep['manifest_sha256'][:16]}\n"
                )
            return 0 if rep["status"] == "PASS" else 2

        if args.command == "plan":
            doc = load_manifest(args.manifest)
            plan = build_model_plan(doc, args.model)
            if args.json:
                sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
            else:
                sys.stdout.write(render_plan_text(plan))
            return 0

        if args.command == "clone-plan":
            doc = load_manifest(args.manifest)
            cplan = build_clone_plan(doc, model_id=args.model, target_dir=args.target_dir, depth=args.depth)
            if args.shell and not args.json:
                sys.stdout.write(render_clone_script(cplan))
            else:
                sys.stdout.write(json.dumps(cplan, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
            return 0

        if args.command == "smoke":
            mode = "online" if args.online else "offline"
            rep = run_smoke(
                manifest_path=args.manifest,
                mode=mode,
                model_id=args.model,
                workspace_root=args.workspace,
                fetch_timeout_s=args.fetch_timeout,
                probe_timeout_s=args.check_timeout,
            )
            if args.json:
                sys.stdout.write(json.dumps(rep, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
            else:
                sys.stdout.write(
                    f"silistack smoke ({rep['mode']}) {rep['status']}: "
                    f"repos={rep['repository_count']} "
                    f"codecs={len(rep['codec_boundary_checks'])} "
                    f"flagships={len(rep['hf_flagship_checks'])} "
                    f"smoke_receipt_sha256={rep['smoke_receipt_sha256'][:16]}\n"
                )
            return 0

        if args.command == "selftest":
            st = run_selftest(args.manifest)
            if args.json:
                sys.stdout.write(json.dumps(st, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
            else:
                sys.stdout.write(
                    f"silistack {st['version']} selftest PASS "
                    f"(repos={st['repository_count']}, sha256={st['receipt_sha256'][:16]})\n"
                )
            return 0
        return 2
    except SiliStackError as exc:
        code = int(getattr(exc, "exit_code", 2))
        if getattr(args, "json", False):
            sys.stdout.write(
                json.dumps({"status": "FAIL", "error": exc.code, "message": exc.message}, sort_keys=True) + "\n"
            )
        else:
            sys.stderr.write(f"ERROR[{exc.code}]: {exc.message}\n")
        return code


if __name__ == "__main__":
    raise SystemExit(main())
