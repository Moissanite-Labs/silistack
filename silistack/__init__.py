"""SiliStack: End-to-end architecture manifest, DAG planner, and hardened smoke CLI."""

from __future__ import annotations

from silistack.doctor import run_doctor
from silistack.errors import (
    DagCycleError,
    HfBundleAuditError,
    ManifestValidationError,
    SiliStackError,
    SmokeContractError,
    SmokeRuntimeError,
    require_ok,
)
from silistack.manifest import (
    MANIFEST_SCHEMA,
    canonical_manifest_sha256,
    default_manifest_path,
    load_json_strict,
    load_manifest,
    resolve_model_closure,
    topological_sort_repos,
    validate_manifest,
)
from silistack.planner import (
    build_clone_plan,
    build_model_plan,
    render_clone_script,
    render_plan_text,
)
from silistack.smoke import (
    SMOKE_SCHEMA,
    build_ancestor_pythonpath,
    compute_ancestor_closure,
    compute_smoke_receipt_sha256,
    fetch_pinned_repo,
    run_allowed_subprocess,
    run_isolated_layer_probe,
    run_smoke,
    validate_repo_url,
    verify_checkout_contract,
    verify_codec_boundaries,
    verify_hf_flagships,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MANIFEST_SCHEMA",
    "SMOKE_SCHEMA",
    "DagCycleError",
    "HfBundleAuditError",
    "ManifestValidationError",
    "SiliStackError",
    "SmokeContractError",
    "SmokeRuntimeError",
    "build_ancestor_pythonpath",
    "build_clone_plan",
    "build_model_plan",
    "canonical_manifest_sha256",
    "compute_ancestor_closure",
    "compute_smoke_receipt_sha256",
    "default_manifest_path",
    "fetch_pinned_repo",
    "load_json_strict",
    "load_manifest",
    "render_clone_script",
    "render_plan_text",
    "require_ok",
    "resolve_model_closure",
    "run_allowed_subprocess",
    "run_doctor",
    "run_isolated_layer_probe",
    "run_smoke",
    "topological_sort_repos",
    "validate_manifest",
    "validate_repo_url",
    "verify_checkout_contract",
    "verify_codec_boundaries",
    "verify_hf_flagships",
]
