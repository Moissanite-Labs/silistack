"""Strict manifest loader, schema validator, and topological DAG solver for SiliStack."""

from __future__ import annotations

from collections.abc import Mapping
import errno as _errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from typing import Any

from silistack.errors import DagCycleError, ManifestValidationError, require_ok

MANIFEST_SCHEMA = "silistack.manifest.v1"
MAX_MANIFEST_BYTES = 2 * 1024 * 1024
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def default_manifest_path() -> Path:
    """Resolve `stack_manifest.json` from `SILISTACK_MANIFEST` or repository root."""
    override = os.environ.get("SILISTACK_MANIFEST", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent / "stack_manifest.json"


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ManifestValidationError("ERR_DUPLICATE_JSON_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_constant(val: str) -> Any:
    raise ManifestValidationError("ERR_NON_FINITE_JSON", f"Non-finite JSON constant refused: {val!r}")


def _open_parent_dir_nofollow(parent: Path) -> int:
    parts = parent.parts
    require_ok(bool(parts), "ERR_INVALID_PATH", "Empty manifest parent path", exc_type=ManifestValidationError)
    for comp in parts:
        require_ok(
            comp != "..",
            "ERR_PATH_TRAVERSAL",
            f"Path traversal refused: {parent}",
            exc_type=ManifestValidationError,
        )
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    anchor = os.sep if parent.is_absolute() else "."
    start_idx = 1 if parent.is_absolute() else 0
    open_fds: list[int] = []
    try:
        cur_fd = os.open(anchor, flags)
        open_fds.append(cur_fd)
        for comp in parts[start_idx:]:
            if comp in ("", "."):
                continue
            next_fd = os.open(comp, flags, dir_fd=cur_fd)
            open_fds.append(next_fd)
            os.close(cur_fd)
            open_fds.pop(0)
            cur_fd = next_fd
        return cur_fd
    except FileNotFoundError:
        for fd in open_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        raise ManifestValidationError("ERR_MANIFEST_DIR_MISSING", f"Directory missing: {parent}") from None
    except OSError as exc:
        for fd in open_fds:
            try:
                os.close(fd)
            except OSError:
                pass
        if exc.errno == _errno.ELOOP:
            raise ManifestValidationError("ERR_SYMLINK_REFUSED", f"Symlink directory refused: {parent}") from None
        raise ManifestValidationError("ERR_MANIFEST_IO", f"Cannot open directory: {parent}") from None


def read_regular_text_nofollow(path: Path, *, max_bytes: int = MAX_MANIFEST_BYTES) -> str:
    """Read UTF-8 text from a regular non-symlink file with strict LF-only and BOM checks."""
    parts = path.parts
    require_ok(bool(parts), "ERR_INVALID_PATH", "Empty manifest path", exc_type=ManifestValidationError)
    leaf = parts[-1]
    require_ok(leaf not in ("", ".", ".."), "ERR_INVALID_PATH", f"Invalid leaf: {path}", exc_type=ManifestValidationError)

    parent_fd = _open_parent_dir_nofollow(path.parent)
    leaf_fd = -1
    try:
        try:
            leaf_fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
        except FileNotFoundError:
            raise ManifestValidationError("ERR_MANIFEST_NOT_FOUND", f"Manifest not found: {path}") from None
        except OSError as exc:
            if exc.errno == _errno.ELOOP:
                raise ManifestValidationError("ERR_SYMLINK_REFUSED", f"Symlink manifest refused: {path}") from None
            raise ManifestValidationError("ERR_MANIFEST_IO", f"Cannot open manifest: {path}") from None
        st = os.fstat(leaf_fd)
        require_ok(
            stat.S_ISREG(st.st_mode),
            "ERR_NOT_REGULAR_FILE",
            f"Manifest must be a regular file: {path}",
            exc_type=ManifestValidationError,
        )
        chunks: list[bytes] = []
        total = 0
        while True:
            blk = os.read(leaf_fd, 65536)
            if not blk:
                break
            total += len(blk)
            require_ok(
                total <= max_bytes,
                "ERR_MANIFEST_TOO_LARGE",
                f"Manifest exceeds {max_bytes} bytes: {path}",
                exc_type=ManifestValidationError,
            )
            chunks.append(blk)
        raw = b"".join(chunks)
        require_ok(not raw.startswith(b"\xef\xbb\xbf"), "ERR_UTF8_BOM", "UTF-8 BOM refused", exc_type=ManifestValidationError)
        require_ok(b"\r" not in raw, "ERR_CRLF", "CRLF line endings refused", exc_type=ManifestValidationError)
        return raw.decode("utf-8", errors="strict")
    finally:
        if leaf_fd >= 0:
            try:
                os.close(leaf_fd)
            except OSError:
                pass
        try:
            os.close(parent_fd)
        except OSError:
            pass


def load_json_strict(path: Path) -> dict[str, Any]:
    """Load and strictly parse a JSON object (no symlinks, BOM, CRLF, duplicate keys, or NaN)."""
    text = read_regular_text_nofollow(path)
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_nonfinite_constant,
        )
    except ManifestValidationError:
        raise
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ManifestValidationError("ERR_JSON_PARSE", f"Invalid JSON in {path}: {exc}") from exc
    require_ok(isinstance(parsed, dict), "ERR_MANIFEST_ROOT", "Manifest root must be a JSON object", exc_type=ManifestValidationError)
    return parsed


def canonical_manifest_sha256(doc: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a manifest object."""
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def topological_sort_repos(doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return repositories in deterministic topological DAG order; fail closed on cycles."""
    repos = doc.get("repositories")
    require_ok(isinstance(repos, list) and len(repos) > 0, "ERR_REPOS_EMPTY", "Manifest repositories must be non-empty list", exc_type=ManifestValidationError)

    by_id: dict[str, dict[str, Any]] = {}
    for entry in repos:
        require_ok(isinstance(entry, dict), "ERR_REPO_ENTRY", "Repository entry must be object", exc_type=ManifestValidationError)
        rid = entry.get("id")
        require_ok(isinstance(rid, str) and bool(_SAFE_ID_RE.match(rid)), "ERR_REPO_ID", f"Invalid repo id: {rid!r}", exc_type=ManifestValidationError)
        require_ok(rid not in by_id, "ERR_DUPLICATE_REPO", f"Duplicate repo id: {rid!r}", exc_type=ManifestValidationError)
        by_id[rid] = entry

    indeg: dict[str, int] = {rid: 0 for rid in by_id}
    dependents: dict[str, list[str]] = {rid: [] for rid in by_id}

    for rid, entry in by_id.items():
        deps = entry.get("depends_on")
        require_ok(isinstance(deps, list), "ERR_DEPENDS_ON", f"{rid}: depends_on must be list", exc_type=ManifestValidationError)
        seen_dep: set[str] = set()
        for dep in deps:
            require_ok(isinstance(dep, str), "ERR_DEPENDS_ON", f"{rid}: dependency id must be string", exc_type=ManifestValidationError)
            if dep == rid:
                raise DagCycleError("ERR_DAG_SELF_LOOP", f"Repository {rid!r} depends on itself")
            if dep not in by_id:
                raise DagCycleError("ERR_DAG_UNKNOWN_DEP", f"Repository {rid!r} depends on unknown repository {dep!r}")
            require_ok(dep not in seen_dep, "ERR_DUPLICATE_DEP", f"{rid}: duplicate dependency {dep!r}", exc_type=ManifestValidationError)
            seen_dep.add(dep)
            indeg[rid] += 1
            dependents[dep].append(rid)

    ready = sorted(
        [rid for rid, deg in indeg.items() if deg == 0],
        key=lambda x: (int(by_id[x]["layer_index"]), x),
    )
    ordered: list[dict[str, Any]] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(by_id[cur])
        for nxt in dependents[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=lambda x: (int(by_id[x]["layer_index"]), x))

    if len(ordered) != len(by_id):
        stuck = sorted(rid for rid, deg in indeg.items() if deg > 0)
        raise DagCycleError("ERR_DAG_CYCLE", f"Dependency cycle detected involving repositories: {stuck}")
    return ordered


def validate_manifest(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Validate full `stack_manifest.json` invariants and return canonicalized copy."""
    require_ok(isinstance(doc, Mapping), "ERR_MANIFEST_TYPE", "Manifest must be mapping", exc_type=ManifestValidationError)
    require_ok(doc.get("schema") == MANIFEST_SCHEMA, "ERR_MANIFEST_SCHEMA", f"Expected schema {MANIFEST_SCHEMA!r}", exc_type=ManifestValidationError)
    require_ok(doc.get("organization") == "Moissanite-Labs", "ERR_ORG", "Organization must be Moissanite-Labs", exc_type=ManifestValidationError)

    hf_cols = doc.get("huggingface_collections")
    require_ok(isinstance(hf_cols, Mapping) and "siliquant_flagships" in hf_cols, "ERR_HF_COLLECTION", "Missing siliquant_flagships collection", exc_type=ManifestValidationError)

    repos = doc.get("repositories")
    require_ok(isinstance(repos, list) and len(repos) > 0, "ERR_REPOS_EMPTY", "Missing repositories", exc_type=ManifestValidationError)
    repo_ids: set[str] = set()
    for r in repos:
        require_ok(isinstance(r, Mapping), "ERR_REPO_ENTRY", "Repo entry must be mapping", exc_type=ManifestValidationError)
        rid = r.get("id")
        require_ok(isinstance(rid, str) and bool(_SAFE_ID_RE.match(rid)), "ERR_REPO_ID", f"Bad repo id {rid!r}", exc_type=ManifestValidationError)
        repo_ids.add(rid)
        require_ok(type(r.get("layer_index")) is int and 1 <= r["layer_index"] <= 8, "ERR_LAYER_INDEX", f"{rid}: invalid layer_index", exc_type=ManifestValidationError)
        require_ok(isinstance(r.get("layer"), str) and bool(r["layer"].strip()), "ERR_LAYER_LABEL", f"{rid}: missing layer label", exc_type=ManifestValidationError)
        url = r.get("url")
        require_ok(isinstance(url, str) and url.startswith("https://github.com/Moissanite-Labs/"), "ERR_REPO_URL", f"{rid}: invalid GitHub URL {url!r}", exc_type=ManifestValidationError)
        require_ok(r.get("is_private") is False, "ERR_PRIVATE_REPO_FORBIDDEN", f"{rid}: private repository forbidden in public manifest", exc_type=ManifestValidationError)
        sha = r.get("pinned_commit_sha")
        require_ok(isinstance(sha, str) and bool(_HEX40_RE.match(sha)), "ERR_PINNED_SHA", f"{rid}: invalid 40-hex commit SHA {sha!r}", exc_type=ManifestValidationError)
        require_ok(isinstance(r.get("default_branch"), str) and r["default_branch"] in ("main", "master"), "ERR_BRANCH", f"{rid}: invalid default_branch", exc_type=ManifestValidationError)
        require_ok(isinstance(r.get("license"), str) and bool(r["license"].strip()), "ERR_LICENSE", f"{rid}: missing license", exc_type=ManifestValidationError)
        require_ok(isinstance(r.get("role"), str) and bool(r["role"].strip()), "ERR_ROLE", f"{rid}: missing role", exc_type=ManifestValidationError)

    _ = topological_sort_repos(doc)

    models = doc.get("models")
    require_ok(isinstance(models, Mapping), "ERR_MODELS", "Manifest models must be mapping", exc_type=ManifestValidationError)
    for req_model in ("siliqwen", "siligemma", "silqing", "holosphere"):
        require_ok(req_model in models, "ERR_MISSING_MODEL", f"Missing required flagship model {req_model!r}", exc_type=ManifestValidationError)

    for mid, spec in models.items():
        require_ok(isinstance(spec, Mapping), "ERR_MODEL_SPEC", f"Model {mid!r} spec must be mapping", exc_type=ManifestValidationError)
        runtime_repo = spec.get("runtime_repo")
        require_ok(runtime_repo in repo_ids, "ERR_MODEL_RUNTIME", f"Model {mid!r} references unknown runtime_repo {runtime_repo!r}", exc_type=ManifestValidationError)
        hf_repo = spec.get("huggingface_repo")
        require_ok(isinstance(hf_repo, str) and hf_repo.startswith("https://huggingface.co/"), "ERR_MODEL_HF", f"Model {mid!r} invalid huggingface_repo", exc_type=ManifestValidationError)
        stages = spec.get("layer_stages")
        require_ok(isinstance(stages, list) and len(stages) > 0, "ERR_MODEL_STAGES", f"Model {mid!r} must have non-empty layer_stages", exc_type=ManifestValidationError)

    return dict(doc)


def load_manifest(path: Path | None = None) -> dict[str, Any]:
    """Load and validate `stack_manifest.json` fail-closed."""
    target = default_manifest_path() if path is None else path
    doc = load_json_strict(target)
    return validate_manifest(doc)


def resolve_model_closure(doc: Mapping[str, Any], model_id: str) -> list[dict[str, Any]]:
    """Compute exact topological dependency closure of repositories for `model_id`."""
    models = doc.get("models", {})
    require_ok(model_id in models, "ERR_UNKNOWN_MODEL", f"Unknown model target {model_id!r}; expected one of {sorted(models.keys())}", exc_type=ManifestValidationError)
    spec = models[model_id]
    ordered = topological_sort_repos(doc)
    by_id = {r["id"]: r for r in ordered}

    needed: set[str] = set()
    stack = [spec["runtime_repo"]]
    for extra in spec.get("companion_repos", []):
        stack.append(extra)
    while stack:
        cur = stack.pop()
        if cur in needed:
            continue
        require_ok(cur in by_id, "ERR_MODEL_DEP", f"Model {model_id!r} references unknown repo {cur!r}", exc_type=ManifestValidationError)
        needed.add(cur)
        for dep in by_id[cur]["depends_on"]:
            stack.append(dep)

    return [r for r in ordered if r["id"] in needed]
