"""Hardened cross-repo smoke runner for SiliStack.

Implements pinned shallow fetch (`git init` -> `remote add` -> `git fetch --depth 1`
-> `checkout --detach FETCH_HEAD` -> `rev-parse HEAD` check), ancestor-only `-I -B`
`PYTHONPATH` DAG-edge isolation, deterministic `smoke_receipt_sha256` (excluding
volatile paths/timings/diagnostics), `shell=False` subprocess and URL allowlists,
codec boundary contract assertions, Hugging Face flagship consistency checks, and
explicit `--offline` / `--online` execution modes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

from silistack.errors import (
    HfBundleAuditError,
    ManifestValidationError,
    SmokeContractError,
    SmokeRuntimeError,
    require_ok,
)
from silistack.manifest import (
    canonical_manifest_sha256,
    load_manifest,
    resolve_model_closure,
    topological_sort_repos,
)

SMOKE_SCHEMA = "silistack.smoke.v1"
ALLOWED_GITHUB_PREFIX = "https://github.com/Moissanite-Labs/"
ALLOWED_HF_PREFIX = "https://huggingface.co/ahrazzle/"
ALLOWED_CODEC_EXTENSIONS = frozenset({".slqw", ".slgb", ".slqi", ".slhs"})

_GITHUB_REPO_URL_RE = re.compile(r"^https://github\.com/Moissanite-Labs/[A-Za-z0-9._-]+$")
_HF_REPO_URL_RE = re.compile(r"^https://huggingface\.co/ahrazzle/[A-Za-z0-9._-]+$")
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_RATIONAL_RE = re.compile(r"^-?[0-9]{1,24}(?:/[1-9][0-9]{0,23})?$")

# Exact rational covering-radius brackets (zero floating-point approximation).
# Packing half-angle 18 deg has cos^2(18 deg) = (2 + phi) / 4 > 9045/10000;
# exact V120 covering angle (~22.2388 deg) has cos^2 in (8567/10000, 8568/10000).
# Exact V720 covering angle (~13.8923 deg) has cos^2 in (9423/10000, 9424/10000),
# strictly below the unsound 13.6 deg bound cos^2(13.6 deg) > 9447/10000.
_PACK_18_COS2_LOWER_Q = Fraction(9045, 10000)
_V120_COV_COS2_LO_Q = Fraction(8567, 10000)
_V120_COV_COS2_HI_Q = Fraction(8568, 10000)
_V720_COV_COS2_LO_Q = Fraction(9423, 10000)
_V720_COV_COS2_HI_Q = Fraction(9424, 10000)
_MC_136_COS2_LOWER_Q = Fraction(9447, 10000)

_ISOLATED_LAYER_PROBE_CODE = """\
import ast
import json
import os
from pathlib import Path
import runpy
import sys

def _fail(code, msg):
    sys.stdout.write(json.dumps({"probe_status": "FAIL", "error": code, "message": msg}, sort_keys=True) + "\\n")
    raise SystemExit(1)

if sys.flags.isolated != 1 or sys.flags.dont_write_bytecode != 1:
    _fail("ERR_SMOKE_NOT_ISOLATED", "Probe must execute under python3 -I -B")

repo_id = sys.argv[1]
repo_dir = Path(sys.argv[2])
allowed_paths = json.loads(sys.argv[3])
forbidden_paths = set(json.loads(sys.argv[4]))

env_pypath = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
for p in env_pypath:
    if p in forbidden_paths:
        _fail("ERR_SMOKE_FORBIDDEN_ENV_PYTHONPATH", f"Forbidden sibling on PYTHONPATH: {p}")

for p in list(sys.path):
    if p in forbidden_paths:
        _fail("ERR_SMOKE_FORBIDDEN_SYSPATH", f"Forbidden sibling on sys.path: {p}")

for p in reversed(allowed_paths):
    if p not in sys.path:
        sys.path.insert(0, p)

if not repo_dir.is_dir() or repo_dir.is_symlink():
    _fail("ERR_SMOKE_REPO_DIR", f"Repository checkout invalid: {repo_dir}")

probe_file = repo_dir / ".silistack_smoke_probe.py"
if probe_file.exists():
    if probe_file.is_symlink() or not probe_file.is_file():
        _fail("ERR_SMOKE_PROBE_SYMLINK", "Custom smoke probe must be regular non-symlink file")
    try:
        runpy.run_path(str(probe_file), run_name="__silistack_smoke__")
    except SystemExit as exc:
        if exc.code not in (0, None):
            _fail("ERR_SMOKE_DAG_ISOLATION", f"Layer probe exited non-zero: {exc.code}")
    except BaseException as exc:
        _fail("ERR_SMOKE_DAG_ISOLATION", f"{type(exc).__name__}: {exc}")
    sys.stdout.write(
        json.dumps(
            {
                "probe_status": "PASS",
                "repo_id": repo_id,
                "isolated": True,
                "dont_write_bytecode": True,
                "probe_kind": "custom_probe",
                "allowed_path_count": len(allowed_paths),
            },
            sort_keys=True,
        )
        + "\\n"
    )
    raise SystemExit(0)

pkg_name = repo_id.replace("-", "_")
candidates = [
    repo_dir / pkg_name / "__init__.py",
    repo_dir / "src" / pkg_name / "__init__.py",
    repo_dir / f"verify_{pkg_name}.py",
]
checked_files = 0
for cand in candidates:
    if cand.exists():
        if cand.is_symlink() or not cand.is_file():
            _fail("ERR_SMOKE_SYMLINK", f"Symlink file forbidden: {cand.name}")
        raw = cand.read_bytes()
        try:
            ast.parse(raw.decode("utf-8"), filename=cand.name)
        except (UnicodeDecodeError, SyntaxError) as exc:
            _fail("ERR_SMOKE_SYNTAX", f"AST parse failed for {cand.name}: {exc}")
        checked_files += 1

sys.stdout.write(
    json.dumps(
        {
            "probe_status": "PASS",
            "repo_id": repo_id,
            "isolated": True,
            "dont_write_bytecode": True,
            "probe_kind": "structural_ast",
            "allowed_path_count": len(allowed_paths),
            "ast_files_checked": checked_files,
        },
        sort_keys=True,
    )
    + "\\n"
)
"""


def _parse_exact_fraction(value: Any, label: str) -> Fraction:
    require_ok(
        isinstance(value, str) and bool(_RATIONAL_RE.match(value)),
        "ERR_CODEC_RATIONAL_FORMAT",
        f"{label}: expected exact rational string 'num/den', got {value!r}",
        exc_type=SmokeContractError,
    )
    return Fraction(value)


def validate_repo_url(url: Any, *, is_private: Any = False) -> str:
    """Validate that a manifest repository URL is public and matches the Moissanite-Labs allowlist."""
    require_ok(
        is_private is False,
        "ERR_SMOKE_PRIVATE_REPO",
        "Private repository forbidden in public smoke runner",
        exc_type=SmokeContractError,
    )
    require_ok(
        isinstance(url, str)
        and url.startswith(ALLOWED_GITHUB_PREFIX)
        and ".." not in url
        and bool(_GITHUB_REPO_URL_RE.match(url)),
        "ERR_SMOKE_URL_NOT_ALLOWED",
        f"Repository URL outside Moissanite-Labs allowlist: {url!r}",
        exc_type=SmokeContractError,
    )
    return url


def run_allowed_subprocess(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Run an allowlisted executable with `shell=False`, explicit timeout, and `stdin=DEVNULL`."""
    require_ok(
        isinstance(argv, (list, tuple)) and len(argv) > 0,
        "ERR_SMOKE_EMPTY_ARGV",
        "Subprocess argv must be a non-empty sequence",
        exc_type=SmokeContractError,
    )
    cleaned: list[str] = []
    for item in argv:
        require_ok(
            isinstance(item, str) and bool(item) and "\x00" not in item,
            "ERR_SMOKE_BAD_ARGV",
            "Subprocess argv items must be non-empty NUL-free strings",
            exc_type=SmokeContractError,
        )
        cleaned.append(item)

    exe = cleaned[0]
    allowed_exes = {"git", sys.executable}
    require_ok(
        exe in allowed_exes,
        "ERR_SMOKE_EXEC_NOT_ALLOWED",
        f"Executable not in smoke allowlist: {exe!r}",
        exc_type=SmokeContractError,
    )
    require_ok(
        isinstance(timeout_s, (int, float)) and not isinstance(timeout_s, bool) and timeout_s > 0,
        "ERR_SMOKE_TIMEOUT_CONFIG",
        f"Timeout must be positive, got {timeout_s!r}",
        exc_type=SmokeContractError,
    )

    try:
        return subprocess.run(
            cleaned,
            cwd=str(cwd) if cwd is not None else None,
            env=dict(env) if env is not None else None,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SmokeRuntimeError(
            "ERR_SMOKE_SUBPROCESS_TIMEOUT",
            f"Subprocess timed out after {timeout_s}s: {cleaned[0]}",
        ) from exc
    except OSError as exc:
        raise SmokeRuntimeError(
            "ERR_SMOKE_SUBPROCESS_OS",
            f"Subprocess execution failed for {cleaned[0]}: {exc}",
        ) from exc


def compute_ancestor_closure(doc: Mapping[str, Any]) -> dict[str, list[str]]:
    """Compute strict topological ancestor lists (excluding self) for every repo in manifest."""
    ordered = topological_sort_repos(doc)
    pos = {r["id"]: idx for idx, r in enumerate(ordered)}
    direct_deps = {r["id"]: list(r["depends_on"]) for r in ordered}

    closure: dict[str, list[str]] = {}
    for repo in ordered:
        rid = repo["id"]
        visited: set[str] = set()
        stack = list(direct_deps[rid])
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in direct_deps[cur]:
                stack.append(nxt)
        closure[rid] = sorted(visited, key=lambda x: (pos[x], x))
    return closure


def _assert_no_symlinks_under(root: Path, *, skip_git: bool = True) -> None:
    require_ok(
        not root.is_symlink(),
        "ERR_SMOKE_SYMLINK",
        f"Symlink directory forbidden: {root.name}",
        exc_type=SmokeContractError,
    )
    for cur_root, dirnames, filenames in os.walk(root, followlinks=False):
        cur_path = Path(cur_root)
        if skip_git and ".git" in dirnames:
            dirnames.remove(".git")
        for dname in dirnames:
            dpath = cur_path / dname
            require_ok(
                not dpath.is_symlink(),
                "ERR_SMOKE_SYMLINK",
                f"Symlink directory forbidden inside checkout: {dname}",
                exc_type=SmokeContractError,
            )
        for fname in filenames:
            fpath = cur_path / fname
            require_ok(
                not fpath.is_symlink(),
                "ERR_SMOKE_SYMLINK",
                f"Symlink file forbidden inside checkout: {fname}",
                exc_type=SmokeContractError,
            )


def _scrubbed_git_env(home_dir: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home_dir),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "LC_ALL": "C",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def verify_checkout_contract(
    repo_dir: Path,
    pinned_sha: str,
    *,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Verify detached checkout matches `pinned_sha`, working tree is clean, and no symlinks exist."""
    require_ok(
        isinstance(pinned_sha, str) and bool(_HEX40_RE.match(pinned_sha)),
        "ERR_SMOKE_INVALID_SHA",
        f"Expected 40-hex commit SHA, got {pinned_sha!r}",
        exc_type=SmokeContractError,
    )
    require_ok(
        repo_dir.exists() and repo_dir.is_dir() and not repo_dir.is_symlink(),
        "ERR_SMOKE_CHECKOUT_MISSING",
        f"Checkout directory missing or invalid: {repo_dir.name}",
        exc_type=SmokeContractError,
    )
    require_ok(
        (repo_dir / ".git").exists() and not (repo_dir / ".git").is_symlink(),
        "ERR_SMOKE_NOT_GIT_REPO",
        f"Checkout is not a git repository: {repo_dir.name}",
        exc_type=SmokeContractError,
    )

    git_env = _scrubbed_git_env(repo_dir.parent)
    rev_proc = run_allowed_subprocess(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        env=git_env,
        timeout_s=timeout_s,
    )
    if rev_proc.returncode != 0:
        raise SmokeRuntimeError(
            "ERR_SMOKE_GIT_REV_PARSE",
            f"git rev-parse HEAD failed for {repo_dir.name}",
        )
    actual_sha = rev_proc.stdout.strip()
    require_ok(
        actual_sha == pinned_sha,
        "ERR_SMOKE_SHA_MISMATCH",
        f"{repo_dir.name}: HEAD {actual_sha!r} != pinned {pinned_sha!r}",
        exc_type=SmokeContractError,
    )

    status_proc = run_allowed_subprocess(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        env=git_env,
        timeout_s=timeout_s,
    )
    if status_proc.returncode != 0:
        raise SmokeRuntimeError(
            "ERR_SMOKE_GIT_STATUS",
            f"git status --porcelain failed for {repo_dir.name}",
        )
    require_ok(
        status_proc.stdout.strip() == "",
        "ERR_SMOKE_DIRTY_TREE",
        f"{repo_dir.name}: working tree is not clean",
        exc_type=SmokeContractError,
    )

    _assert_no_symlinks_under(repo_dir, skip_git=True)
    return {
        "head_sha": actual_sha,
        "sha_verified": True,
        "clean_tree": True,
        "symlinks_clean": True,
    }


def _resolve_remote_target(
    repo_url: str,
    *,
    is_private: bool,
    allowed_local_root: Path | None,
) -> str:
    if allowed_local_root is not None:
        root_real = allowed_local_root.resolve()
        candidate = Path(repo_url)
        if candidate.exists() and not candidate.is_symlink():
            cand_real = candidate.resolve()
            try:
                cand_real.relative_to(root_real)
            except ValueError as exc:
                raise SmokeContractError(
                    "ERR_SMOKE_URL_NOT_ALLOWED",
                    f"Local fixture remote outside allowed root: {repo_url!r}",
                ) from exc
            return str(cand_real)
    validated = validate_repo_url(repo_url, is_private=is_private)
    return f"{validated}.git"


def fetch_pinned_repo(
    repo_url: str,
    pinned_sha: str,
    dest_dir: Path,
    *,
    is_private: bool = False,
    timeout_s: float = 60.0,
    allowed_local_root: Path | None = None,
) -> dict[str, Any]:
    """Fetch exact `pinned_sha` via shallow `git init` + `git fetch --depth 1` + `rev-parse`."""
    require_ok(
        isinstance(pinned_sha, str) and bool(_HEX40_RE.match(pinned_sha)),
        "ERR_SMOKE_INVALID_SHA",
        f"Expected 40-hex pinned SHA, got {pinned_sha!r}",
        exc_type=SmokeContractError,
    )
    remote_target = _resolve_remote_target(
        repo_url,
        is_private=is_private,
        allowed_local_root=allowed_local_root,
    )
    require_ok(
        not dest_dir.is_symlink(),
        "ERR_SMOKE_SYMLINK",
        f"Destination path must not be a symlink: {dest_dir.name}",
        exc_type=SmokeContractError,
    )
    if dest_dir.exists():
        require_ok(
            dest_dir.is_dir() and not any(dest_dir.iterdir()),
            "ERR_SMOKE_DEST_NONEMPTY",
            f"Fetch destination already exists and is non-empty: {dest_dir.name}",
            exc_type=SmokeContractError,
        )
    else:
        dest_dir.mkdir(parents=True, exist_ok=False)

    git_env = _scrubbed_git_env(dest_dir.parent)
    steps: list[tuple[str, list[str]]] = [
        ("ERR_SMOKE_GIT_INIT", ["git", "init", "-q", str(dest_dir)]),
        ("ERR_SMOKE_GIT_REMOTE", ["git", "-C", str(dest_dir), "remote", "add", "origin", remote_target]),
        ("ERR_SMOKE_GIT_FETCH", ["git", "-C", str(dest_dir), "fetch", "--depth", "1", "-q", "origin", pinned_sha]),
        ("ERR_SMOKE_GIT_CHECKOUT", ["git", "-C", str(dest_dir), "checkout", "--detach", "-q", "FETCH_HEAD"]),
    ]
    for err_code, cmd in steps:
        proc = run_allowed_subprocess(cmd, env=git_env, timeout_s=timeout_s)
        if proc.returncode != 0:
            raise SmokeRuntimeError(
                err_code,
                f"{' '.join(cmd[:4])} failed for {dest_dir.name} (rc={proc.returncode})",
            )

    return verify_checkout_contract(dest_dir, pinned_sha, timeout_s=min(timeout_s, 15.0))


def build_ancestor_pythonpath(
    repo_id: str,
    ancestors: Sequence[str],
    workspace_root: Path,
) -> list[str]:
    """Construct strictly ancestor-only import paths (`ancestors + self`) with zero ambient leakage."""
    require_ok(
        workspace_root.is_dir() and not workspace_root.is_symlink(),
        "ERR_SMOKE_WORKSPACE_INVALID",
        "Workspace root must be an existing non-symlink directory",
        exc_type=SmokeContractError,
    )
    paths: list[str] = []
    seen: set[str] = set()
    for node_id in [*ancestors, repo_id]:
        node_dir = workspace_root / node_id
        require_ok(
            node_dir.is_dir() and not node_dir.is_symlink(),
            "ERR_SMOKE_ANCESTOR_MISSING",
            f"Required DAG checkout missing or symlinked: {node_id}",
            exc_type=SmokeContractError,
        )
        resolved = str(node_dir.resolve())
        if resolved not in seen:
            paths.append(resolved)
            seen.add(resolved)
        src_dir = node_dir / "src"
        if src_dir.exists():
            require_ok(
                src_dir.is_dir() and not src_dir.is_symlink(),
                "ERR_SMOKE_SYMLINK",
                f"Symlinked src directory forbidden: {node_id}/src",
                exc_type=SmokeContractError,
            )
            src_resolved = str(src_dir.resolve())
            if src_resolved not in seen:
                paths.append(src_resolved)
                seen.add(src_resolved)
    return paths


def run_isolated_layer_probe(
    repo: Mapping[str, Any],
    ancestors: Sequence[str],
    workspace_root: Path,
    all_repo_ids: Sequence[str],
    *,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Run an isolated `[sys.executable, '-I', '-B', ...]` probe with ancestor-only PYTHONPATH."""
    repo_id = str(repo["id"])
    repo_dir = workspace_root / repo_id
    allowed_paths = build_ancestor_pythonpath(repo_id, ancestors, workspace_root)
    allowed_set = set(allowed_paths)

    forbidden_paths: list[str] = []
    for sib_id in all_repo_ids:
        if sib_id == repo_id or sib_id in ancestors:
            continue
        sib_dir = workspace_root / sib_id
        if sib_dir.exists() and not sib_dir.is_symlink():
            sib_res = str(sib_dir.resolve())
            if sib_res not in allowed_set:
                forbidden_paths.append(sib_res)
            sib_src = sib_dir / "src"
            if sib_src.exists() and not sib_src.is_symlink():
                sib_src_res = str(sib_src.resolve())
                if sib_src_res not in allowed_set:
                    forbidden_paths.append(sib_src_res)

    probe_env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LC_ALL": "C",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONPATH": os.pathsep.join(allowed_paths),
    }

    proc = run_allowed_subprocess(
        [
            sys.executable,
            "-I",
            "-B",
            "-c",
            _ISOLATED_LAYER_PROBE_CODE,
            repo_id,
            str(repo_dir.resolve()),
            json.dumps(allowed_paths, ensure_ascii=True),
            json.dumps(sorted(forbidden_paths), ensure_ascii=True),
        ],
        cwd=repo_dir,
        env=probe_env,
        timeout_s=timeout_s,
    )

    parsed: dict[str, Any] | None = None
    out_text = proc.stdout.strip()
    if out_text:
        try:
            cand = json.loads(out_text.splitlines()[-1])
            if isinstance(cand, dict):
                parsed = cand
        except json.JSONDecodeError:
            parsed = None

    if proc.returncode != 0:
        err_code = str(parsed.get("error", "ERR_SMOKE_DAG_ISOLATION")) if parsed else "ERR_SMOKE_DAG_ISOLATION"
        err_msg = str(parsed.get("message", f"Layer probe failed for {repo_id}")) if parsed else f"Layer probe failed for {repo_id}"
        raise SmokeContractError(err_code, err_msg)

    require_ok(
        parsed is not None and parsed.get("probe_status") == "PASS" and parsed.get("isolated") is True,
        "ERR_SMOKE_PROBE_OUTPUT",
        f"Invalid isolated probe output for {repo_id}",
        exc_type=SmokeContractError,
    )
    return {
        "probe_status": "PASS",
        "probe_kind": str(parsed.get("probe_kind", "structural_ast")),
        "isolated_python_flags": ["-I", "-B"],
        "ancestor_count": len(ancestors),
    }


def verify_codec_boundaries(
    doc: Mapping[str, Any],
    *,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    """Enforce wire-format codec DAG reachability and exact integer/rational boundary contracts."""
    contracts = doc.get("codec_contracts")
    require_ok(
        isinstance(contracts, list) and len(contracts) > 0,
        "ERR_CODEC_CONTRACTS_MISSING",
        "Manifest must declare non-empty codec_contracts list",
        exc_type=SmokeContractError,
    )

    ancestors_by_repo = compute_ancestor_closure(doc)
    repos_by_id = {r["id"]: r for r in doc["repositories"]}
    models = doc["models"]

    selected: list[Mapping[str, Any]] = []
    seen_ids: set[str] = set()
    for item in contracts:
        require_ok(
            isinstance(item, Mapping),
            "ERR_CODEC_CONTRACT_ENTRY",
            "Codec contract entry must be an object",
            exc_type=SmokeContractError,
        )
        cid = item.get("id")
        require_ok(
            isinstance(cid, str) and bool(cid.strip()) and cid not in seen_ids,
            "ERR_CODEC_CONTRACT_ID",
            f"Duplicate or invalid codec contract id: {cid!r}",
            exc_type=SmokeContractError,
        )
        seen_ids.add(cid)
        mkey = item.get("model_key")
        if model_id is None or mkey == model_id:
            selected.append(item)

    require_ok(
        len(selected) > 0,
        "ERR_CODEC_MODEL_UNCOVERED",
        f"No codec boundary contract found for model filter {model_id!r}",
        exc_type=SmokeContractError,
    )

    verified: list[dict[str, Any]] = []
    for item in sorted(selected, key=lambda x: str(x["id"])):
        cid = str(item["id"])
        mkey = item.get("model_key")
        ext = item.get("extension")
        producer = item.get("producer_repo")
        kernels = item.get("kernel_repos")
        runtime = item.get("runtime_repo")
        artifact = item.get("flagship_artifact")
        invariants = item.get("boundary_invariants")

        require_ok(
            isinstance(mkey, str) and mkey in models,
            "ERR_CODEC_MODEL_UNKNOWN",
            f"{cid}: unknown model_key {mkey!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            isinstance(ext, str) and ext in ALLOWED_CODEC_EXTENSIONS,
            "ERR_CODEC_EXTENSION",
            f"{cid}: disallowed wire extension {ext!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            isinstance(artifact, str) and artifact.endswith(ext) and "/" not in artifact and ".." not in artifact,
            "ERR_CODEC_ARTIFACT",
            f"{cid}: flagship_artifact {artifact!r} must match extension {ext!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            isinstance(producer, str) and producer in repos_by_id,
            "ERR_CODEC_PRODUCER",
            f"{cid}: unknown producer_repo {producer!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            isinstance(kernels, list) and len(kernels) > 0 and all(isinstance(k, str) and k in repos_by_id for k in kernels),
            "ERR_CODEC_KERNELS",
            f"{cid}: invalid kernel_repos {kernels!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            isinstance(runtime, str) and runtime in repos_by_id,
            "ERR_CODEC_RUNTIME",
            f"{cid}: unknown runtime_repo {runtime!r}",
            exc_type=SmokeContractError,
        )
        require_ok(
            models[mkey]["runtime_repo"] == runtime,
            "ERR_CODEC_RUNTIME_MISMATCH",
            f"{cid}: runtime_repo {runtime!r} != model runtime_repo {models[mkey]['runtime_repo']!r}",
            exc_type=SmokeContractError,
        )
        if "wire_extension" in models[mkey]:
            require_ok(
                models[mkey]["wire_extension"] == ext,
                "ERR_CODEC_MODEL_EXT_MISMATCH",
                f"{cid}: model wire_extension {models[mkey]['wire_extension']!r} != {ext!r}",
                exc_type=SmokeContractError,
            )

        runtime_ancestors = set(ancestors_by_repo[runtime])
        require_ok(
            producer in runtime_ancestors,
            "ERR_CODEC_DAG_BOUNDARY",
            f"{cid}: producer_repo {producer!r} is not a topological ancestor of {runtime!r}",
            exc_type=SmokeContractError,
        )
        for krepo in kernels:
            require_ok(
                krepo in runtime_ancestors,
                "ERR_CODEC_DAG_BOUNDARY",
                f"{cid}: kernel_repo {krepo!r} is not a topological ancestor of {runtime!r}",
                exc_type=SmokeContractError,
            )

        require_ok(
            isinstance(invariants, Mapping),
            "ERR_CODEC_INVARIANTS",
            f"{cid}: boundary_invariants must be an object",
            exc_type=SmokeContractError,
        )

        checks_passed: list[str] = ["dag_reachability", "artifact_extension"]
        if ext == ".slqw":
            pkt_bytes = invariants.get("kv_packet_bytes")
            pkt_words = invariants.get("v720_packet_words")
            word_bits = invariants.get("v720_word_bits")
            idx_bits = invariants.get("v720_index_bits")
            rad_bits = invariants.get("v720_radius_bits")
            v720_size = invariants.get("v720_codebook_size")
            lut_regs = invariants.get("lut_transposed_regs_per_lane")
            lut_cap = invariants.get("lut_max_zero_spill_regs")
            kbias_bpw = invariants.get("kbias_extra_bpw")

            require_ok(
                type(pkt_bytes) is int and pkt_bytes == 64,
                "ERR_CODEC_PACKET_ALIGNMENT",
                f"{cid}: kv_packet_bytes must be exact 64 B cache line, got {pkt_bytes!r}",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(pkt_words) is int
                and type(word_bits) is int
                and pkt_words == 32
                and word_bits == 16
                and pkt_words * word_bits == pkt_bytes * 8,
                "ERR_CODEC_PACKET_BIT_BUDGET",
                f"{cid}: 32 x uint16_t packet must total exact 512 bits (64 B)",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(idx_bits) is int
                and type(rad_bits) is int
                and idx_bits == 10
                and rad_bits == 6
                and idx_bits + rad_bits == word_bits,
                "ERR_CODEC_BIT_PACKING",
                f"{cid}: V720 index/radius split must be 10 + 6 = 16 bits",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(v720_size) is int and 1 <= v720_size <= (1 << idx_bits),
                "ERR_CODEC_CODEBOOK_OVERFLOW",
                f"{cid}: V720 codebook size {v720_size!r} exceeds 10-bit index range",
                exc_type=SmokeContractError,
            )
            max_packed = (((1 << rad_bits) - 1) << idx_bits) | (v720_size - 1)
            require_ok(
                max_packed < (1 << word_bits),
                "ERR_CODEC_UINT16_OVERFLOW",
                f"{cid}: packed uint16_t word overflows 16 bits",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(lut_regs) is int
                and type(lut_cap) is int
                and 1 <= lut_regs <= lut_cap <= 48,
                "ERR_CODEC_LUT_REGISTER_SPILL",
                f"{cid}: LUT registers/lane ({lut_regs!r}) exceeds zero-spill cap ({lut_cap!r} <= 48)",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(kbias_bpw) is int and kbias_bpw == 0,
                "ERR_CODEC_KBIAS_BPW",
                f"{cid}: linear-RoPE k_bias separation must cost exact 0 bpw, got {kbias_bpw!r}",
                exc_type=SmokeContractError,
            )

            v120_br = invariants.get("v120_covering_cos2_bracket_q")
            require_ok(
                isinstance(v120_br, list) and len(v120_br) == 2,
                "ERR_CODEC_V120_COVERING",
                f"{cid}: missing v120_covering_cos2_bracket_q",
                exc_type=SmokeContractError,
            )
            v120_lo = _parse_exact_fraction(v120_br[0], f"{cid}.v120_lo")
            v120_hi = _parse_exact_fraction(v120_br[1], f"{cid}.v120_hi")
            require_ok(
                _V120_COV_COS2_LO_Q <= v120_lo < v120_hi <= _V120_COV_COS2_HI_Q
                and v120_hi < _PACK_18_COS2_LOWER_Q,
                "ERR_CODEC_V120_COVERING_UNSOUND",
                f"{cid}: V120 covering cos^2 bracket {v120_br!r} must satisfy exact 22.2388 deg bound (< cos^2 18 deg)",
                exc_type=SmokeContractError,
            )

            v720_br = invariants.get("v720_covering_cos2_bracket_q")
            require_ok(
                isinstance(v720_br, list) and len(v720_br) == 2,
                "ERR_CODEC_V720_COVERING",
                f"{cid}: missing v720_covering_cos2_bracket_q",
                exc_type=SmokeContractError,
            )
            v720_lo = _parse_exact_fraction(v720_br[0], f"{cid}.v720_lo")
            v720_hi = _parse_exact_fraction(v720_br[1], f"{cid}.v720_hi")
            require_ok(
                _V720_COV_COS2_LO_Q <= v720_lo < v720_hi <= _V720_COV_COS2_HI_Q
                and v720_hi < _MC_136_COS2_LOWER_Q,
                "ERR_CODEC_V720_COVERING_UNSOUND",
                f"{cid}: V720 covering cos^2 bracket {v720_br!r} must satisfy exact 13.8923 deg bound (< cos^2 13.6 deg)",
                exc_type=SmokeContractError,
            )
            checks_passed.extend(
                [
                    "exact_64b_packet",
                    "v720_uint16_bijection",
                    "lut_zero_spill_cap",
                    "kbias_0bpw",
                    "v120_v720_exact_covering_q",
                ]
            )
        elif ext == ".slgb":
            require_ok(
                type(invariants.get("group_size")) is int and invariants["group_size"] == 32,
                "ERR_CODEC_SLGB_GROUP",
                f"{cid}: .slgb group_size must be 32",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(invariants.get("bos_token_id")) is int and invariants["bos_token_id"] == 2,
                "ERR_CODEC_SLGB_BOS",
                f"{cid}: .slgb bos_token_id must be 2",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(invariants.get("zero_spill_reg_budget")) is int and 1 <= invariants["zero_spill_reg_budget"] <= 48,
                "ERR_CODEC_ZERO_SPILL_CAP",
                f"{cid}: zero_spill_reg_budget must be in 1..48",
                exc_type=SmokeContractError,
            )
            checks_passed.extend(["slgb_g32_bos2", "zero_spill_cap"])
        elif ext == ".slqi":
            require_ok(
                invariants.get("secded_code") == "[16,11,4]",
                "ERR_CODEC_SLQI_SECDED",
                f"{cid}: .slqi secded_code must be '[16,11,4]'",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(invariants.get("alignment_bytes")) is int and invariants["alignment_bytes"] == 16,
                "ERR_CODEC_SLQI_ALIGN",
                f"{cid}: .slqi alignment_bytes must be 16",
                exc_type=SmokeContractError,
            )
            require_ok(
                type(invariants.get("zero_spill_reg_budget")) is int and 1 <= invariants["zero_spill_reg_budget"] <= 48,
                "ERR_CODEC_ZERO_SPILL_CAP",
                f"{cid}: zero_spill_reg_budget must be in 1..48",
                exc_type=SmokeContractError,
            )
            checks_passed.extend(["slqi_secded_align16", "zero_spill_cap"])
        elif ext == ".slhs":
            require_ok(
                type(invariants.get("zero_spill_reg_budget")) is int and 1 <= invariants["zero_spill_reg_budget"] <= 48,
                "ERR_CODEC_ZERO_SPILL_CAP",
                f"{cid}: zero_spill_reg_budget must be in 1..48",
                exc_type=SmokeContractError,
            )
            checks_passed.extend(["slhs_su2_zero_spill_cap"])

        verified.append(
            {
                "id": cid,
                "model_key": mkey,
                "extension": ext,
                "producer_repo": producer,
                "kernel_repos": sorted(kernels),
                "runtime_repo": runtime,
                "flagship_artifact": artifact,
                "checks_passed": checks_passed,
                "status": "PASS",
            }
        )

    return verified


def verify_hf_flagships(
    doc: Mapping[str, Any],
    *,
    model_id: str | None = None,
) -> list[dict[str, Any]]:
    """Audit Hugging Face Flagships collection alignment, visibility, pins, and wire extensions."""
    hf_cols = doc.get("huggingface_collections")
    require_ok(
        isinstance(hf_cols, Mapping) and isinstance(hf_cols.get("siliquant_flagships"), Mapping),
        "ERR_HF_COLLECTION_MISSING",
        "Missing huggingface_collections.siliquant_flagships",
        exc_type=HfBundleAuditError,
    )
    items = hf_cols["siliquant_flagships"].get("items")
    models = doc["models"]
    require_ok(
        isinstance(items, list) and len(items) >= len(models),
        "ERR_HF_FLAGSHIPS_INCOMPLETE",
        "SiliQuant Flagships collection must declare all flagship artifacts",
        exc_type=HfBundleAuditError,
    )

    repos_by_id = {r["id"]: r for r in doc["repositories"]}
    codecs_by_model = {c["model_key"]: c for c in doc.get("codec_contracts", []) if isinstance(c, Mapping) and "model_key" in c}

    by_model: dict[str, dict[str, Any]] = {}
    for entry in items:
        require_ok(
            isinstance(entry, Mapping),
            "ERR_HF_ITEM_TYPE",
            "HF flagship item must be an object",
            exc_type=HfBundleAuditError,
        )
        fid = entry.get("id")
        url = entry.get("url")
        runtime_repo = entry.get("runtime_repo")
        mkey = entry.get("model_key")
        rev_sha = entry.get("revision_sha")
        ext = entry.get("wire_extension")
        artifact = entry.get("flagship_artifact")

        require_ok(
            entry.get("is_private") is False,
            "ERR_HF_PRIVATE_FORBIDDEN",
            f"HF flagship {fid!r} must have is_private == false",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(url, str) and url.startswith(ALLOWED_HF_PREFIX) and bool(_HF_REPO_URL_RE.match(url)),
            "ERR_HF_URL_NOT_ALLOWED",
            f"HF flagship URL outside allowlist: {url!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(fid, str) and url == f"https://huggingface.co/{fid}",
            "ERR_HF_ID_URL_MISMATCH",
            f"HF flagship id {fid!r} does not match url {url!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(rev_sha, str) and bool(_HEX40_RE.match(rev_sha)),
            "ERR_HF_REVISION_SHA",
            f"HF flagship {fid!r} missing valid 40-hex revision_sha",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(runtime_repo, str) and runtime_repo in repos_by_id,
            "ERR_HF_RUNTIME_REPO",
            f"HF flagship {fid!r} references unknown runtime_repo {runtime_repo!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(mkey, str) and mkey in models and mkey not in by_model,
            "ERR_HF_MODEL_KEY",
            f"HF flagship {fid!r} has unknown or duplicate model_key {mkey!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            models[mkey]["runtime_repo"] == runtime_repo,
            "ERR_HF_RUNTIME_MISMATCH",
            f"HF flagship {fid!r} runtime_repo mismatch for model {mkey!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            models[mkey]["huggingface_repo"] == url,
            "ERR_HF_MODEL_URL_DRIFT",
            f"Model {mkey!r} huggingface_repo {models[mkey]['huggingface_repo']!r} drifted from flagship {url!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(ext, str) and ext in ALLOWED_CODEC_EXTENSIONS,
            "ERR_HF_WIRE_EXTENSION",
            f"HF flagship {fid!r} has invalid wire_extension {ext!r}",
            exc_type=HfBundleAuditError,
        )
        require_ok(
            isinstance(artifact, str) and artifact.endswith(ext),
            "ERR_HF_ARTIFACT_EXTENSION",
            f"HF flagship {fid!r} artifact {artifact!r} does not match {ext!r}",
            exc_type=HfBundleAuditError,
        )
        if mkey in codecs_by_model:
            cc = codecs_by_model[mkey]
            require_ok(
                cc.get("extension") == ext and cc.get("flagship_artifact") == artifact and cc.get("flagship_id") == fid,
                "ERR_HF_CODEC_DRIFT",
                f"HF flagship {fid!r} drifted from codec_contracts entry for {mkey!r}",
                exc_type=HfBundleAuditError,
            )

        by_model[mkey] = {
            "id": fid,
            "model_key": mkey,
            "runtime_repo": runtime_repo,
            "revision_sha": rev_sha,
            "wire_extension": ext,
            "flagship_artifact": artifact,
            "status": "PASS",
        }

    required_models = [model_id] if model_id is not None else sorted(models.keys())
    for req_m in required_models:
        require_ok(
            req_m in by_model,
            "ERR_HF_FLAGSHIP_MISSING_MODEL",
            f"Missing SiliQuant Flagships item for model {req_m!r}",
            exc_type=HfBundleAuditError,
        )

    return [by_model[m] for m in sorted(required_models)]


def compute_smoke_receipt_sha256(
    *,
    manifest_sha256: str,
    mode: str,
    model_filter: str | None,
    sorted_layer_results: Sequence[Mapping[str, Any]],
) -> str:
    """Compute canonical deterministic SHA-256 over the unvolatile smoke receipt core."""
    receipt_core = {
        "manifest_sha256": manifest_sha256,
        "mode": mode,
        "model_filter": model_filter,
        "sorted_layer_results": list(sorted_layer_results),
    }
    canon = json.dumps(receipt_core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(canon).hexdigest()


def run_smoke(
    *,
    manifest_path: Path | None = None,
    mode: str = "offline",
    model_id: str | None = None,
    workspace_root: Path | None = None,
    fetch_timeout_s: float = 60.0,
    probe_timeout_s: float = 30.0,
    allowed_local_root: Path | None = None,
    remote_overrides: Mapping[str, Path] | None = None,
) -> dict[str, Any]:
    """Execute hardened SiliStack smoke verification in `--offline` or `--online` mode."""
    require_ok(
        mode in ("offline", "online"),
        "ERR_SMOKE_MODE",
        f"Smoke mode must be 'offline' or 'online', got {mode!r}",
        exc_type=ManifestValidationError,
    )
    if remote_overrides is not None:
        require_ok(
            allowed_local_root is not None,
            "ERR_SMOKE_OVERRIDE_DISALLOWED",
            "remote_overrides requires an explicit allowed_local_root",
            exc_type=SmokeContractError,
        )

    doc = load_manifest(manifest_path)
    manifest_sha256 = canonical_manifest_sha256(doc)
    ordered_all = topological_sort_repos(doc)
    target_repos = resolve_model_closure(doc, model_id) if model_id is not None else ordered_all
    ancestors_by_repo = compute_ancestor_closure(doc)

    # Validate URL allowlist and public visibility for every targeted repo before any action.
    for repo in target_repos:
        validate_repo_url(repo["url"], is_private=repo["is_private"])
        if remote_overrides is not None and repo["id"] in remote_overrides:
            _resolve_remote_target(
                str(remote_overrides[repo["id"]]),
                is_private=repo["is_private"],
                allowed_local_root=allowed_local_root,
            )

    codec_checks = verify_codec_boundaries(doc, model_id=model_id)
    hf_checks = verify_hf_flagships(doc, model_id=model_id)

    codecs_by_runtime: dict[str, list[str]] = {}
    for cc in codec_checks:
        codecs_by_runtime.setdefault(cc["runtime_repo"], []).append(cc["id"])
    hf_by_runtime: dict[str, str] = {h["runtime_repo"]: h["id"] for h in hf_checks}

    all_repo_ids = [r["id"] for r in ordered_all]
    layer_results: list[dict[str, Any]] = []
    network_calls = 0
    fetched_repos = 0
    workspace_verified = False
    started_ns = time.monotonic_ns() if mode == "online" else 0
    layer_timings_ms: dict[str, int] = {}

    if mode == "offline":
        if workspace_root is not None:
            require_ok(
                workspace_root.exists() and workspace_root.is_dir() and not workspace_root.is_symlink(),
                "ERR_SMOKE_WORKSPACE_MISSING",
                "Smoke workspace directory missing or symlinked",
                exc_type=SmokeContractError,
            )
            workspace_verified = True
            for repo in target_repos:
                rid = repo["id"]
                repo_dir = workspace_root / rid
                chk = verify_checkout_contract(repo_dir, repo["pinned_commit_sha"], timeout_s=min(probe_timeout_s, 15.0))
                probe = run_isolated_layer_probe(
                    repo,
                    ancestors_by_repo[rid],
                    workspace_root,
                    all_repo_ids,
                    timeout_s=probe_timeout_s,
                )
                layer_results.append(
                    {
                        "repo_id": rid,
                        "layer": repo["layer"],
                        "layer_index": repo["layer_index"],
                        "pinned_commit_sha": repo["pinned_commit_sha"],
                        "ancestors": ancestors_by_repo[rid],
                        "url_allowlisted": True,
                        "checkout_verified": chk["sha_verified"] and chk["clean_tree"] and chk["symlinks_clean"],
                        "probe_kind": probe["probe_kind"],
                        "codec_contracts": sorted(codecs_by_runtime.get(rid, [])),
                        "hf_flagship": hf_by_runtime.get(rid),
                        "status": "PASS",
                    }
                )
        else:
            for repo in target_repos:
                rid = repo["id"]
                layer_results.append(
                    {
                        "repo_id": rid,
                        "layer": repo["layer"],
                        "layer_index": repo["layer_index"],
                        "pinned_commit_sha": repo["pinned_commit_sha"],
                        "ancestors": ancestors_by_repo[rid],
                        "url_allowlisted": True,
                        "checkout_verified": False,
                        "probe_kind": "offline_contract",
                        "codec_contracts": sorted(codecs_by_runtime.get(rid, [])),
                        "hf_flagship": hf_by_runtime.get(rid),
                        "status": "PASS",
                    }
                )
    else:
        if workspace_root is not None:
            require_ok(
                workspace_root.exists() and workspace_root.is_dir() and not workspace_root.is_symlink(),
                "ERR_SMOKE_WORKSPACE_MISSING",
                "Smoke workspace directory missing or symlinked",
                exc_type=SmokeContractError,
            )
            active_root = workspace_root
            temp_ctx: tempfile.TemporaryDirectory[str] | None = None
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="silistack_smoke_")
            active_root = Path(temp_ctx.name)
        workspace_verified = True
        try:
            for repo in target_repos:
                rid = repo["id"]
                t0 = time.monotonic_ns()
                dest_dir = active_root / rid
                fetch_url = (
                    str(remote_overrides[rid])
                    if (remote_overrides is not None and rid in remote_overrides)
                    else repo["url"]
                )
                chk = fetch_pinned_repo(
                    fetch_url,
                    repo["pinned_commit_sha"],
                    dest_dir,
                    is_private=repo["is_private"],
                    timeout_s=fetch_timeout_s,
                    allowed_local_root=allowed_local_root,
                )
                network_calls += 1
                fetched_repos += 1
                probe = run_isolated_layer_probe(
                    repo,
                    ancestors_by_repo[rid],
                    active_root,
                    all_repo_ids,
                    timeout_s=probe_timeout_s,
                )
                layer_timings_ms[rid] = (time.monotonic_ns() - t0) // 1_000_000
                layer_results.append(
                    {
                        "repo_id": rid,
                        "layer": repo["layer"],
                        "layer_index": repo["layer_index"],
                        "pinned_commit_sha": repo["pinned_commit_sha"],
                        "ancestors": ancestors_by_repo[rid],
                        "url_allowlisted": True,
                        "checkout_verified": chk["sha_verified"] and chk["clean_tree"] and chk["symlinks_clean"],
                        "probe_kind": probe["probe_kind"],
                        "codec_contracts": sorted(codecs_by_runtime.get(rid, [])),
                        "hf_flagship": hf_by_runtime.get(rid),
                        "status": "PASS",
                    }
                )
        finally:
            if temp_ctx is not None:
                temp_ctx.cleanup()

    sorted_layer_results = sorted(layer_results, key=lambda x: (int(x["layer_index"]), str(x["repo_id"])))
    smoke_receipt_sha256 = compute_smoke_receipt_sha256(
        manifest_sha256=manifest_sha256,
        mode=mode,
        model_filter=model_id,
        sorted_layer_results=sorted_layer_results,
    )

    diagnostics: dict[str, Any] = {
        "excluded_from_receipt_hash": True,
        "network_calls": network_calls,
        "fetched_repos": fetched_repos,
        "workspace_verified": workspace_verified,
        "shell_false_enforced": True,
        "isolated_python_flags": ["-I", "-B"],
        "url_allowlist_prefix": ALLOWED_GITHUB_PREFIX,
    }
    if mode == "online":
        diagnostics["elapsed_ms"] = (time.monotonic_ns() - started_ns) // 1_000_000
        diagnostics["layer_timings_ms"] = layer_timings_ms

    return {
        "schema": SMOKE_SCHEMA,
        "status": "PASS",
        "mode": mode,
        "model_filter": model_id,
        "manifest_sha256": manifest_sha256,
        "repository_count": len(sorted_layer_results),
        "sorted_layer_results": sorted_layer_results,
        "codec_boundary_checks": codec_checks,
        "hf_flagship_checks": hf_checks,
        "smoke_receipt_sha256": smoke_receipt_sha256,
        "diagnostics": diagnostics,
    }
