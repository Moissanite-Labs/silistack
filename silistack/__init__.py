"""SiliStack: End-to-end architecture manifest, DAG planner, and reproducible CLI."""

from __future__ import annotations

from silistack.doctor import run_doctor
from silistack.errors import (
    DagCycleError,
    ManifestValidationError,
    SiliStackError,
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

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "MANIFEST_SCHEMA",
    "DagCycleError",
    "ManifestValidationError",
    "SiliStackError",
    "build_clone_plan",
    "build_model_plan",
    "canonical_manifest_sha256",
    "default_manifest_path",
    "load_json_strict",
    "load_manifest",
    "render_clone_script",
    "render_plan_text",
    "require_ok",
    "resolve_model_closure",
    "run_doctor",
    "topological_sort_repos",
    "validate_manifest",
]
