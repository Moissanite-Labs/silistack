#!/usr/bin/env python3
"""Deterministic pure-CPU verification, negative-control, and hygiene suite for silistack.

Zero PyTorch/GPU, zero bare asserts, zero unseeded RNG, LF-only, bit-identical across:
  python3 -I -B tests/test_silistack_cpu.py
  python3 -I -O -B tests/test_silistack_cpu.py
  python3 -I -B -W error tests/test_silistack_cpu.py
"""

from __future__ import annotations

import ast
from contextlib import redirect_stdout
import copy
import hashlib
import io
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silistack import (  # noqa: E402
    DagCycleError,
    HfBundleAuditError,
    ManifestValidationError,
    SiliStackError,
    SmokeContractError,
    SmokeRuntimeError,
    build_clone_plan,
    build_model_plan,
    canonical_manifest_sha256,
    compute_smoke_receipt_sha256,
    fetch_pinned_repo,
    load_json_strict,
    load_manifest,
    render_clone_script,
    render_plan_text,
    resolve_model_closure,
    run_allowed_subprocess,
    run_doctor,
    run_smoke,
    topological_sort_repos,
    validate_manifest,
    validate_repo_url,
    verify_checkout_contract,
    verify_codec_boundaries,
    verify_hf_flagships,
)
from silistack.cli import main as cli_main, run_selftest  # noqa: E402

_FORBIDDEN_EXTS = {
    ".pyc", ".pyo", ".safetensors", ".slqi", ".slgb", ".slqw", ".slhs",
    ".so", ".o", ".a", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf",
}
_RX_INTERNAL = re.compile(
    r"(?:(?i:\btrack[-_ ]?s\d+[a-z0-9_-]*\b)"
    r"|\bEXP-[QS]\d+[A-Za-z0-9_-]*\b"
    r"|\bKG-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSOP-\d+[A-Za-z0-9-]*\b"
    r"|\bCS-\d+[A-Z0-9-]*\b"
    r"|\bAUDIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|\bP2[23][0-9][a-z]*\b"
    r"|\bS97\b|\bS164\b|\bS18[0-9][a-z0-9]*\b"
    r"|(?<![/A-Za-z0-9_])#[345]\d{3}\b)"
)
_RX_SECRET = re.compile(
    r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}|"
    r"github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
)


def _git_env_for_fixture(home_dir: Path) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home_dir),
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "SiliStack Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@moissanite-labs.invalid",
        "GIT_COMMITTER_NAME": "SiliStack Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@moissanite-labs.invalid",
        "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
        "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
        "LC_ALL": "C",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _git_must(args: list[str], *, env: dict[str, str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15.0,
        check=False,
        shell=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr}")
    return proc.stdout.strip()


def _make_git_fixture_repo(
    repo_dir: Path,
    files: dict[str, str],
    *,
    env: dict[str, str],
    extra_head_commit: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Create a local git repo and return (pinned_sha, head_sha)."""
    repo_dir.mkdir(parents=True, exist_ok=False)
    _git_must(["init", "-q", "-b", "main", str(repo_dir)], env=env)
    for rel, content in sorted(files.items()):
        fpath = repo_dir / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(content, encoding="utf-8")
    _git_must(["-C", str(repo_dir), "add", "-A"], env=env)
    _git_must(["-C", str(repo_dir), "commit", "-q", "-m", "pinned snapshot"], env=env)
    pinned_sha = _git_must(["-C", str(repo_dir), "rev-parse", "HEAD"], env=env)
    head_sha = pinned_sha
    if extra_head_commit:
        for rel, content in sorted(extra_head_commit.items()):
            fpath = repo_dir / rel
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
        _git_must(["-C", str(repo_dir), "add", "-A"], env=env)
        _git_must(["-C", str(repo_dir), "commit", "-q", "-m", "advance main past pin"], env=env)
        head_sha = _git_must(["-C", str(repo_dir), "rev-parse", "HEAD"], env=env)
    return pinned_sha, head_sha


def _build_synthetic_manifest(
    *,
    base_sha: str,
    kernel_sha: str,
    runtime_sha: str,
    side_sha: str,
) -> dict[str, object]:
    """Build a valid 4-repo synthetic manifest with explicit DAG edges and codec contracts."""
    base_doc = copy.deepcopy(load_manifest())
    base_doc["repositories"] = [
        {
            "id": "siliquant",
            "name": "Moissanite-Labs/siliquant",
            "layer": "2",
            "layer_index": 2,
            "url": "https://github.com/Moissanite-Labs/siliquant",
            "default_branch": "main",
            "pinned_commit_sha": base_sha,
            "license": "Apache-2.0",
            "is_private": False,
            "depends_on": [],
            "role": "Synthetic base quant layer.",
        },
        {
            "id": "holoemit",
            "name": "Moissanite-Labs/holoemit",
            "layer": "3B",
            "layer_index": 3,
            "url": "https://github.com/Moissanite-Labs/holoemit",
            "default_branch": "main",
            "pinned_commit_sha": side_sha,
            "license": "Apache-2.0",
            "is_private": False,
            "depends_on": [],
            "role": "Synthetic independent sibling (no dependency on siliquant).",
        },
        {
            "id": "silikernels",
            "name": "Moissanite-Labs/silikernels",
            "layer": "3A",
            "layer_index": 3,
            "url": "https://github.com/Moissanite-Labs/silikernels",
            "default_branch": "main",
            "pinned_commit_sha": kernel_sha,
            "license": "Apache-2.0",
            "is_private": False,
            "depends_on": ["siliquant"],
            "role": "Synthetic kernel layer depending on siliquant.",
        },
        {
            "id": "siliqwen",
            "name": "Moissanite-Labs/siliqwen",
            "layer": "7",
            "layer_index": 7,
            "url": "https://github.com/Moissanite-Labs/siliqwen",
            "default_branch": "main",
            "pinned_commit_sha": runtime_sha,
            "license": "Apache-2.0",
            "is_private": False,
            "depends_on": ["siliquant", "silikernels"],
            "role": "Synthetic runtime layer depending on siliquant and silikernels.",
        },
    ]
    # Keep all 4 required flagship models pointing to valid synthetic repos for validate_manifest().
    for mkey in ("siligemma", "silqing", "holosphere"):
        base_doc["models"][mkey]["runtime_repo"] = "siliqwen"
        base_doc["models"][mkey]["companion_repos"] = []
    for item in base_doc["huggingface_collections"]["siliquant_flagships"]["items"]:
        item["runtime_repo"] = "siliqwen"
    for cc in base_doc["codec_contracts"]:
        cc["runtime_repo"] = "siliqwen"
        cc["producer_repo"] = "siliquant"
        cc["kernel_repos"] = ["silikernels"]
    return base_doc

_SITE_TEXT_EXTS = {".html", ".css", ".js", ".mjs", ".svg"}
_SITE_ALLOWED_HOSTS = ("https://cdn.jsdelivr.net/", "https://fonts.googleapis.com", "https://fonts.gstatic.com")
_RX_JS_IMPORT = re.compile(r"""(?:from|import)\s*\(?\s*['"](\.{1,2}/[^'"$]+)['"]""")


class _SiteIndexParser(HTMLParser):
    """Collect ids, in-page anchors, instrument mounts, and asset references from docs/index.html."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.ids: list[str] = []
        self.anchors: list[str] = []
        self.viz: list[str] = []
        self.local_assets: list[str] = []
        self.remote_assets: list[tuple[str, bool]] = []
        self.inline_handlers: list[str] = []
        self.inline_scripts = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = {k: (v or "") for k, v in attrs}
        if "id" in amap:
            self.ids.append(amap["id"])
        if "data-viz" in amap:
            self.viz.append(amap["data-viz"])
        for key in amap:
            if key.startswith("on"):
                self.inline_handlers.append(f"{tag}[{key}]")
        if tag == "a" and amap.get("href", "").startswith("#"):
            self.anchors.append(amap["href"][1:])
        if tag == "script" and "src" not in amap:
            self.inline_scripts += 1
        ref = amap.get("src") if tag == "script" else amap.get("href") if tag == "link" else None
        if ref and tag == "link" and amap.get("rel") in ("canonical", "preconnect", "icon"):
            ref = None
        if ref:
            if ref.startswith(("http://", "https://")):
                self.remote_assets.append((ref, "integrity" in amap))
            else:
                self.local_assets.append(ref)


class TestSiliStackCpu(unittest.TestCase):
    def test_01_manifest_valid_and_dag_acyclic(self) -> None:
        doc = load_manifest()
        ordered = topological_sort_repos(doc)
        ids = [r["id"] for r in ordered]
        self.assertEqual(len(ids), 13)
        self.assertEqual(len(ids), len(set(ids)))
        # Ensure every dependency appears strictly earlier in topological order.
        pos = {rid: idx for idx, rid in enumerate(ids)}
        for r in ordered:
            for dep in r["depends_on"]:
                self.assertLess(pos[dep], pos[r["id"]])
        self.assertEqual(doc["umbrella"]["id"], "silistack")
        self.assertEqual(doc["umbrella"]["layer_index"], 8)

    def test_02_model_plans_and_clone_plans(self) -> None:
        doc = load_manifest()
        for model_id in ("siliqwen", "siligemma", "silqing", "holosphere"):
            closure = resolve_model_closure(doc, model_id)
            self.assertGreaterEqual(len(closure), 3)
            plan = build_model_plan(doc, model_id)
            self.assertEqual(plan["model"], model_id)
            txt = render_plan_text(plan)
            self.assertIn(plan["huggingface_repo"], txt)
            cplan = build_clone_plan(doc, model_id=model_id, target_dir="./ws", depth=1)
            self.assertEqual(cplan["repository_count"], len(closure))
            script = render_clone_script(cplan)
            self.assertIn("git clone --depth 1", script)
            self.assertIn("checkout --detach", script)

        full_clone = build_clone_plan(doc)
        self.assertEqual(full_clone["repository_count"], len(doc["repositories"]))

    def test_03_doctor_and_selftest_deterministic(self) -> None:
        d1 = run_doctor()
        d2 = run_doctor()
        self.assertEqual(d1, d2)
        self.assertEqual(d1["status"], "PASS")
        self.assertTrue(d1["dag_acyclic"])
        self.assertTrue(d1["python_ge_311"])

        s1 = run_selftest()
        s2 = run_selftest()
        self.assertEqual(s1, s2)
        self.assertEqual(s1["status"], "PASS")
        self.assertEqual(len(s1["smoke_offline_receipt_sha256"]), 64)
        self.assertEqual(cli_main(["doctor", "--json"]), 0)
        self.assertEqual(cli_main(["plan", "--model", "siligemma"]), 0)
        self.assertEqual(cli_main(["clone-plan", "--model", "siliqwen", "--shell"]), 0)
        self.assertEqual(cli_main(["smoke", "--offline", "--json"]), 0)

    def test_04_negative_controls_fail_closed(self) -> None:
        doc = load_manifest()
        with self.assertRaises(DagCycleError) as cyc:
            topological_sort_repos({
                "repositories": [
                    {"id": "x", "layer_index": 1, "depends_on": ["y"]},
                    {"id": "y", "layer_index": 2, "depends_on": ["x"]},
                ]
            })
        self.assertEqual(cyc.exception.code, "ERR_DAG_CYCLE")

        with self.assertRaises(DagCycleError) as self_dep:
            topological_sort_repos({"repositories": [{"id": "x", "layer_index": 1, "depends_on": ["x"]}]})
        self.assertEqual(self_dep.exception.code, "ERR_DAG_SELF_LOOP")

        with self.assertRaises(ManifestValidationError):
            build_model_plan(doc, "unknown_model")

        with self.assertRaises(ManifestValidationError):
            build_clone_plan(doc, target_dir="../bad")

        bad_priv = json.loads(json.dumps(doc))
        bad_priv["repositories"][0]["is_private"] = True
        with self.assertRaises(ManifestValidationError) as priv_err:
            validate_manifest(bad_priv)
        self.assertEqual(priv_err.exception.code, "ERR_PRIVATE_REPO_FORBIDDEN")

        with tempfile.TemporaryDirectory(prefix="silistack_neg_") as tmp_str:
            tmp = Path(tmp_str).resolve()
            dup = tmp / "dup.json"
            dup.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            with self.assertRaises(ManifestValidationError) as dup_err:
                load_json_strict(dup)
            self.assertEqual(dup_err.exception.code, "ERR_DUPLICATE_JSON_KEY")

            nan_f = tmp / "nan.json"
            nan_f.write_text('{"x": NaN}\n', encoding="utf-8")
            with self.assertRaises(ManifestValidationError) as nan_err:
                load_json_strict(nan_f)
            self.assertEqual(nan_err.exception.code, "ERR_NON_FINITE_JSON")

            sym = tmp / "sym.json"
            sym.symlink_to(dup)
            with self.assertRaises(ManifestValidationError) as sym_err:
                load_json_strict(sym)
            self.assertEqual(sym_err.exception.code, "ERR_SYMLINK_REFUSED")

        self.assertEqual(cli_main(["plan", "--model", "does-not-exist", "--json"]), 2)

    def test_05_repository_hygiene_and_zero_leaks(self) -> None:
        home_unix = "/" + "home/"
        home_mac = "/" + "Users/"
        py_count = 0
        for p in sorted(REPO_ROOT.rglob("*")):
            if ".git" in p.parts:
                continue
            self.assertFalse(p.is_symlink(), f"Symlink forbidden: {p}")
            self.assertNotEqual(p.name, "__pycache__", f"Bytecode cache forbidden: {p}")
            self.assertNotIn(p.suffix.lower(), _FORBIDDEN_EXTS, f"Forbidden artifact: {p}")
            if not p.is_file():
                continue
            raw = p.read_bytes()
            self.assertFalse(raw.startswith(b"\x7fELF"), f"ELF binary forbidden: {p}")
            if p.suffix in (".py", ".md", ".txt", ".json", ".yml", ".yaml", ".toml") or p.name == "Makefile":
                self.assertNotIn(b"\r", raw, f"CRLF forbidden: {p}")
                txt = raw.decode("utf-8")
                self.assertNotIn(home_unix, txt, f"Unix home leak in {p}")
                self.assertNotIn(home_mac, txt, f"macOS home leak in {p}")
                self.assertIsNone(_RX_SECRET.search(txt), f"Secret leak in {p}")
                self.assertIsNone(_RX_INTERNAL.search(txt), f"Internal ID leak in {p}")
                if p.suffix == ".py":
                    py_count += 1
                    tree = ast.parse(txt, filename=str(p))
                    for node in ast.walk(tree):
                        self.assertNotIsInstance(node, ast.Assert, f"Bare assert forbidden in {p.name}")
        self.assertGreaterEqual(py_count, 7)

    def test_06_flagship_sync_and_offline_smoke_determinism(self) -> None:
        doc = load_manifest()
        flagships = verify_hf_flagships(doc)
        ids = {f["id"] for f in flagships}
        self.assertEqual(
            ids,
            {
                "ahrazzle/SiliQwen-2.0",
                "ahrazzle/SiliGemma-2.0",
                "ahrazzle/Silqing",
                "ahrazzle/SiliSphere",
            },
        )
        self.assertEqual(doc["models"]["siliqwen"]["huggingface_repo"], "https://huggingface.co/ahrazzle/SiliQwen-2.0")
        self.assertEqual(doc["models"]["holosphere"]["huggingface_repo"], "https://huggingface.co/ahrazzle/SiliSphere")

        codecs = verify_codec_boundaries(doc)
        self.assertEqual(len(codecs), 4)
        self.assertEqual({c["extension"] for c in codecs}, {".slqw", ".slgb", ".slqi", ".slhs"})

        r1 = run_smoke(mode="offline")
        r2 = run_smoke(mode="offline")
        self.assertEqual(r1, r2)
        self.assertEqual(r1["status"], "PASS")
        self.assertEqual(r1["mode"], "offline")
        self.assertEqual(r1["repository_count"], 13)
        self.assertEqual(r1["diagnostics"]["network_calls"], 0)
        self.assertTrue(r1["diagnostics"]["shell_false_enforced"])
        self.assertTrue(r1["diagnostics"]["excluded_from_receipt_hash"])

        for mid in ("siliqwen", "siligemma", "silqing", "holosphere"):
            rm = run_smoke(mode="offline", model_id=mid)
            self.assertEqual(rm["status"], "PASS")
            self.assertEqual(rm["model_filter"], mid)
            self.assertEqual(len(rm["codec_boundary_checks"]), 1)
            self.assertEqual(len(rm["hf_flagship_checks"]), 1)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["smoke", "--offline", "--model", mid, "--json"])
            self.assertEqual(rc, 0)
            parsed = json.loads(buf.getvalue())
            self.assertEqual(parsed["smoke_receipt_sha256"], rm["smoke_receipt_sha256"])

    def test_07_smoke_receipt_hash_excludes_volatile_diagnostics(self) -> None:
        r_off = run_smoke(mode="offline")
        recomputed = compute_smoke_receipt_sha256(
            manifest_sha256=r_off["manifest_sha256"],
            mode=r_off["mode"],
            model_filter=r_off["model_filter"],
            sorted_layer_results=r_off["sorted_layer_results"],
        )
        self.assertEqual(recomputed, r_off["smoke_receipt_sha256"])

        # Mutating diagnostics must not alter smoke_receipt_sha256.
        r_copy = copy.deepcopy(r_off)
        r_copy["diagnostics"]["elapsed_ms"] = 999999
        r_copy["diagnostics"]["temp_path"] = "/tmp/arbitrary-host-dir"
        recomputed_copy = compute_smoke_receipt_sha256(
            manifest_sha256=r_copy["manifest_sha256"],
            mode=r_copy["mode"],
            model_filter=r_copy["model_filter"],
            sorted_layer_results=r_copy["sorted_layer_results"],
        )
        self.assertEqual(recomputed_copy, r_off["smoke_receipt_sha256"])

        # Verify exit code mapping on error classes.
        self.assertEqual(SmokeContractError("ERR_X", "x").exit_code, 1)
        self.assertEqual(HfBundleAuditError("ERR_X", "x").exit_code, 1)
        self.assertEqual(SmokeRuntimeError("ERR_X", "x").exit_code, 2)
        self.assertEqual(ManifestValidationError("ERR_X", "x").exit_code, 2)

    def test_08_pinned_shallow_fetch_older_sha_and_dag_edge_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="silistack_smoke_fix_") as tmp_str:
            tmp = Path(tmp_str).resolve()
            env = _git_env_for_fixture(tmp)
            remotes = tmp / "remotes"
            remotes.mkdir()

            # siliquant has pinned commit #1, while main advances to commit #2 (tests fetch --depth 1 <older_sha>).
            base_pinned, base_head = _make_git_fixture_repo(
                remotes / "siliquant",
                {"siliquant_fixture_mod.py": "TOKEN_VALUE = 42\n"},
                env=env,
                extra_head_commit={"siliquant_fixture_mod.py": "TOKEN_VALUE = 999\n"},
            )
            self.assertNotEqual(base_pinned, base_head)

            # silikernels declares depends_on=["siliquant"] and imports siliquant_fixture_mod cleanly.
            kern_pinned, _ = _make_git_fixture_repo(
                remotes / "silikernels",
                {
                    "silikernels_fixture_mod.py": "import siliquant_fixture_mod\nVAL = siliquant_fixture_mod.TOKEN_VALUE + 1\n",
                    ".silistack_smoke_probe.py": (
                        "import siliquant_fixture_mod\n"
                        "if siliquant_fixture_mod.TOKEN_VALUE != 42:\n"
                        "    raise RuntimeError('fetched wrong commit instead of older pinned SHA')\n"
                    ),
                },
                env=env,
            )

            # siliqwen declares depends_on=["siliquant", "silikernels"] and imports both ancestors.
            rt_pinned, _ = _make_git_fixture_repo(
                remotes / "siliqwen",
                {
                    ".silistack_smoke_probe.py": (
                        "import siliquant_fixture_mod\n"
                        "import silikernels_fixture_mod\n"
                        "if silikernels_fixture_mod.VAL != 43:\n"
                        "    raise RuntimeError('unexpected ancestor value')\n"
                    ),
                },
                env=env,
            )

            # holoemit has depends_on=[] (no edge to siliquant): clean probe passes.
            side_pinned, _ = _make_git_fixture_repo(
                remotes / "holoemit",
                {".silistack_smoke_probe.py": "x = 1 + 1\n"},
                env=env,
            )

            manifest_doc = _build_synthetic_manifest(
                base_sha=base_pinned,
                kernel_sha=kern_pinned,
                runtime_sha=rt_pinned,
                side_sha=side_pinned,
            )
            mpath = tmp / "stack_manifest.json"
            mpath.write_text(json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            remote_map = {
                "siliquant": remotes / "siliquant",
                "silikernels": remotes / "silikernels",
                "siliqwen": remotes / "siliqwen",
                "holoemit": remotes / "holoemit",
            }

            # Run online shallow fetch twice into two distinct workspaces and verify bit-identical receipt hash.
            ws1 = tmp / "ws_alpha"
            ws2 = tmp / "ws_beta"
            ws1.mkdir()
            ws2.mkdir()
            res1 = run_smoke(
                manifest_path=mpath,
                mode="online",
                workspace_root=ws1,
                allowed_local_root=tmp,
                remote_overrides=remote_map,
            )
            res2 = run_smoke(
                manifest_path=mpath,
                mode="online",
                workspace_root=ws2,
                allowed_local_root=tmp,
                remote_overrides=remote_map,
            )
            self.assertEqual(res1["status"], "PASS")
            self.assertEqual(res1["smoke_receipt_sha256"], res2["smoke_receipt_sha256"])
            self.assertEqual(res1["diagnostics"]["fetched_repos"], 4)

            # Now test offline --workspace verification on ws1 directly via CLI (exit 0).
            ok_buf = io.StringIO()
            with redirect_stdout(ok_buf):
                ok_rc = cli_main(["smoke", "--offline", "--manifest", str(mpath), "--workspace", str(ws1), "--json"])
            self.assertEqual(ok_rc, 0)
            ok_parsed = json.loads(ok_buf.getvalue())
            self.assertEqual(ok_parsed["status"], "PASS")
            self.assertEqual(ok_parsed["repository_count"], 4)

            # Adversarial DAG-edge isolation test:
            # Make holoemit attempt an UNDECLARED import of siliquant_fixture_mod,
            # AND poison ambient os.environ["PYTHONPATH"] with ws1/siliquant.
            bad_side_pinned, _ = _make_git_fixture_repo(
                remotes / "holoemit_coupled",
                {".silistack_smoke_probe.py": "import siliquant_fixture_mod\n"},
                env=env,
            )
            bad_manifest = _build_synthetic_manifest(
                base_sha=base_pinned,
                kernel_sha=kern_pinned,
                runtime_sha=rt_pinned,
                side_sha=bad_side_pinned,
            )
            bad_mpath = tmp / "bad_manifest.json"
            bad_mpath.write_text(json.dumps(bad_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            bad_ws = tmp / "ws_coupled"
            bad_ws.mkdir()
            for rid, rpath, sha in (
                ("siliquant", remotes / "siliquant", base_pinned),
                ("silikernels", remotes / "silikernels", kern_pinned),
                ("siliqwen", remotes / "siliqwen", rt_pinned),
                ("holoemit", remotes / "holoemit_coupled", bad_side_pinned),
            ):
                fetch_pinned_repo(str(rpath), sha, bad_ws / rid, allowed_local_root=tmp)

            prev_pypath = os.environ.get("PYTHONPATH")
            os.environ["PYTHONPATH"] = str(bad_ws / "siliquant")
            try:
                with self.assertRaises(SmokeContractError) as iso_err:
                    run_smoke(manifest_path=bad_mpath, mode="offline", workspace_root=bad_ws)
                self.assertEqual(iso_err.exception.code, "ERR_SMOKE_DAG_ISOLATION")
                self.assertEqual(iso_err.exception.exit_code, 1)
                fail_buf = io.StringIO()
                with redirect_stdout(fail_buf):
                    fail_rc = cli_main(
                        ["smoke", "--offline", "--manifest", str(bad_mpath), "--workspace", str(bad_ws), "--json"]
                    )
                self.assertEqual(fail_rc, 1)
                fail_parsed = json.loads(fail_buf.getvalue())
                self.assertEqual(fail_parsed["status"], "FAIL")
                self.assertEqual(fail_parsed["error"], "ERR_SMOKE_DAG_ISOLATION")
            finally:
                if prev_pypath is None:
                    os.environ.pop("PYTHONPATH", None)
                else:
                    os.environ["PYTHONPATH"] = prev_pypath

    def test_09_smoke_adversarial_negative_controls(self) -> None:
        # 1. URL allowlist & private repo guardrails
        for bad_url in (
            "https://evil.example.invalid/Moissanite-Labs/silitok",
            "http://github.com/Moissanite-Labs/silitok",
            "git@github.com:Moissanite-Labs/silitok.git",
            "file:///etc/passwd",
            "https://github.com/Moissanite-Labs/silitok/../other",
            "https://github.com/Moissanite-Labs/silitok?foo=bar",
        ):
            with self.assertRaises(SmokeContractError) as url_err:
                validate_repo_url(bad_url, is_private=False)
            self.assertEqual(url_err.exception.code, "ERR_SMOKE_URL_NOT_ALLOWED")
            self.assertEqual(url_err.exception.exit_code, 1)

        with self.assertRaises(SmokeContractError) as priv_err:
            validate_repo_url("https://github.com/Moissanite-Labs/silitok", is_private=True)
        self.assertEqual(priv_err.exception.code, "ERR_SMOKE_PRIVATE_REPO")

        # 2. Subprocess executable allowlist (shell=False)
        with self.assertRaises(SmokeContractError) as exec_err:
            run_allowed_subprocess(["sh", "-c", "echo blocked"])
        self.assertEqual(exec_err.exception.code, "ERR_SMOKE_EXEC_NOT_ALLOWED")
        self.assertEqual(exec_err.exception.exit_code, 1)

        # 3. Checkout contract controls: SHA mismatch (exit 1), dirty tree (exit 1), symlink (exit 1), missing SHA fetch (exit 2)
        with tempfile.TemporaryDirectory(prefix="silistack_chk_") as tmp_str:
            tmp = Path(tmp_str).resolve()
            env = _git_env_for_fixture(tmp)
            src = tmp / "src_repo"
            sha_ok, _ = _make_git_fixture_repo(src, {"README.md": "ok\n"}, env=env)
            dest = tmp / "checkout_repo"
            fetch_pinned_repo(str(src), sha_ok, dest, allowed_local_root=tmp)

            wrong_sha = "0" * 40
            with self.assertRaises(SmokeContractError) as sha_err:
                verify_checkout_contract(dest, wrong_sha)
            self.assertEqual(sha_err.exception.code, "ERR_SMOKE_SHA_MISMATCH")
            self.assertEqual(sha_err.exception.exit_code, 1)

            # Dirty tree control
            (dest / "untracked.txt").write_text("dirty\n", encoding="utf-8")
            with self.assertRaises(SmokeContractError) as dirty_err:
                verify_checkout_contract(dest, sha_ok)
            self.assertEqual(dirty_err.exception.code, "ERR_SMOKE_DIRTY_TREE")
            (dest / "untracked.txt").unlink()

            # Symlink inside checkout control (committed or present)
            (dest / "bad_link").symlink_to(dest / "README.md")
            _git_must(["-C", str(dest), "add", "bad_link"], env=env)
            _git_must(["-C", str(dest), "commit", "-q", "-m", "add symlink"], env=env)
            sym_sha = _git_must(["-C", str(dest), "rev-parse", "HEAD"], env=env)
            with self.assertRaises(SmokeContractError) as sym_err:
                verify_checkout_contract(dest, sym_sha)
            self.assertEqual(sym_err.exception.code, "ERR_SMOKE_SYMLINK")

            # Missing SHA fetch failure -> SmokeRuntimeError (exit 2)
            with self.assertRaises(SmokeRuntimeError) as fetch_err:
                fetch_pinned_repo(str(src), "f" * 40, tmp / "missing_sha_dest", allowed_local_root=tmp)
            self.assertEqual(fetch_err.exception.code, "ERR_SMOKE_GIT_FETCH")
            self.assertEqual(fetch_err.exception.exit_code, 2)

        # 4. Codec boundary adversarial mutations (all SmokeContractError, exit 1)
        doc = load_manifest()

        bad_66b = copy.deepcopy(doc)
        bad_66b["codec_contracts"][0]["boundary_invariants"]["kv_packet_bytes"] = 66
        with self.assertRaises(SmokeContractError) as e66:
            verify_codec_boundaries(bad_66b)
        self.assertEqual(e66.exception.code, "ERR_CODEC_PACKET_ALIGNMENT")

        bad_v120_18 = copy.deepcopy(doc)
        bad_v120_18["codec_contracts"][0]["boundary_invariants"]["v120_covering_cos2_bracket_q"] = [
            "9045/10000",
            "9046/10000",
        ]
        with self.assertRaises(SmokeContractError) as e18:
            verify_codec_boundaries(bad_v120_18)
        self.assertEqual(e18.exception.code, "ERR_CODEC_V120_COVERING_UNSOUND")

        bad_v720_mc = copy.deepcopy(doc)
        bad_v720_mc["codec_contracts"][0]["boundary_invariants"]["v720_covering_cos2_bracket_q"] = [
            "9448/10000",
            "9450/10000",
        ]
        with self.assertRaises(SmokeContractError) as emc:
            verify_codec_boundaries(bad_v720_mc)
        self.assertEqual(emc.exception.code, "ERR_CODEC_V720_COVERING_UNSOUND")

        bad_lut = copy.deepcopy(doc)
        bad_lut["codec_contracts"][0]["boundary_invariants"]["lut_transposed_regs_per_lane"] = 60
        with self.assertRaises(SmokeContractError) as elut:
            verify_codec_boundaries(bad_lut)
        self.assertEqual(elut.exception.code, "ERR_CODEC_LUT_REGISTER_SPILL")

        bad_kbias = copy.deepcopy(doc)
        bad_kbias["codec_contracts"][0]["boundary_invariants"]["kbias_extra_bpw"] = 1
        with self.assertRaises(SmokeContractError) as ekb:
            verify_codec_boundaries(bad_kbias)
        self.assertEqual(ekb.exception.code, "ERR_CODEC_KBIAS_BPW")

        bad_edge = copy.deepcopy(doc)
        bad_edge["codec_contracts"][0]["producer_repo"] = "siligemma"
        with self.assertRaises(SmokeContractError) as eedge:
            verify_codec_boundaries(bad_edge)
        self.assertEqual(eedge.exception.code, "ERR_CODEC_DAG_BOUNDARY")

        # 5. HF Flagship drift adversarial mutations (all HfBundleAuditError, exit 1)
        bad_hf_url = copy.deepcopy(doc)
        bad_hf_url["models"]["siliqwen"]["huggingface_repo"] = "https://huggingface.co/ahrazzle/SiliQwen-1.0"
        with self.assertRaises(HfBundleAuditError) as ehf:
            verify_hf_flagships(bad_hf_url)
        self.assertEqual(ehf.exception.code, "ERR_HF_MODEL_URL_DRIFT")
        self.assertEqual(ehf.exception.exit_code, 1)

        bad_hf_priv = copy.deepcopy(doc)
        bad_hf_priv["huggingface_collections"]["siliquant_flagships"]["items"][0]["is_private"] = True
        with self.assertRaises(HfBundleAuditError) as ehfp:
            verify_hf_flagships(bad_hf_priv)
        self.assertEqual(ehfp.exception.code, "ERR_HF_PRIVATE_FORBIDDEN")

        bad_hf_missing = copy.deepcopy(doc)
        bad_hf_missing["huggingface_collections"]["siliquant_flagships"]["items"].pop()
        with self.assertRaises(HfBundleAuditError) as ehfm:
            verify_hf_flagships(bad_hf_missing)
        self.assertEqual(ehfm.exception.code, "ERR_HF_FLAGSHIPS_INCOMPLETE")

    def test_06_pages_site_integrity(self) -> None:
        site = REPO_ROOT / "docs"
        index = site / "index.html"
        self.assertTrue(index.is_file(), "docs/index.html missing")
        self.assertTrue((site / ".nojekyll").is_file(), "docs/.nojekyll missing")

        parser = _SiteIndexParser()
        parser.feed(index.read_text(encoding="utf-8"))
        self.assertEqual(len(parser.ids), len(set(parser.ids)), "Duplicate element ids in docs/index.html")
        ids = set(parser.ids)
        for anchor in parser.anchors:
            self.assertIn(anchor, ids, f"Dangling in-page anchor #{anchor}")
        for layer in range(1, 9):
            self.assertIn(f"layer-{layer}", ids, f"Layer section {layer} missing from site")
        self.assertGreaterEqual(len(parser.viz), 8)
        for name in parser.viz:
            self.assertRegex(name, r"^[a-z0-9-]+$")
            self.assertTrue((site / "assets" / "js" / "viz" / f"{name}.js").is_file(), f"Instrument module missing: {name}")
        for ref in parser.local_assets:
            self.assertTrue((site / ref).is_file(), f"Missing local asset: {ref}")
        for ref, has_integrity in parser.remote_assets:
            self.assertTrue(ref.startswith(_SITE_ALLOWED_HOSTS), f"Unexpected third-party host: {ref}")
            if ref.startswith("https://cdn.jsdelivr.net/"):
                self.assertTrue(has_integrity, f"CDN asset without subresource integrity: {ref}")
        # The page ships a strict Content-Security-Policy: no inline scripts or event handlers.
        self.assertEqual(parser.inline_scripts, 0, "Inline <script> forbidden")
        self.assertEqual(parser.inline_handlers, [], "Inline event handlers forbidden")

        home_unix = "/" + "home/"
        home_mac = "/" + "Users/"
        unseeded_rng = "Math." + "random"
        js_count = 0
        for p in sorted(site.rglob("*")):
            if not p.is_file() or p.suffix not in _SITE_TEXT_EXTS:
                continue
            raw = p.read_bytes()
            self.assertNotIn(b"\r", raw, f"CRLF forbidden: {p}")
            txt = raw.decode("utf-8")
            self.assertNotIn(home_unix, txt, f"Unix home leak in {p}")
            self.assertNotIn(home_mac, txt, f"macOS home leak in {p}")
            self.assertIsNone(_RX_SECRET.search(txt), f"Secret leak in {p}")
            self.assertIsNone(_RX_INTERNAL.search(txt), f"Internal ID leak in {p}")
            if p.suffix in (".js", ".mjs"):
                js_count += 1
                # Every visitor must see the same thing: instruments draw from a seeded generator.
                self.assertNotIn(unseeded_rng, txt, f"Unseeded RNG in {p}")
                for spec in _RX_JS_IMPORT.findall(txt):
                    self.assertTrue((p.parent / spec).resolve().is_file(), f"{p.name}: unresolved import {spec}")
        self.assertGreaterEqual(js_count, 8)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSiliStackCpu)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=1)
    result = runner.run(suite)
    ok = result.wasSuccessful() and len(result.skipped) == 0
    payload = {
        "schema": "silistack.tests.cpu.v1",
        "passed": ok,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "manifest_sha256": canonical_manifest_sha256(load_manifest()),
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    payload["summary_sha256"] = hashlib.sha256(canon).hexdigest()
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
