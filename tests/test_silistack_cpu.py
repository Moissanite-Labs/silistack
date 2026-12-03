#!/usr/bin/env python3
"""Deterministic pure-CPU verification, negative-control, and hygiene suite for silistack.

Zero PyTorch/GPU, zero bare asserts, zero unseeded RNG, LF-only, bit-identical across:
  python3 -I -B tests/test_silistack_cpu.py
  python3 -I -O -B tests/test_silistack_cpu.py
  python3 -I -B -W error tests/test_silistack_cpu.py
"""

from __future__ import annotations

import ast
import hashlib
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
    ManifestValidationError,
    SiliStackError,
    build_clone_plan,
    build_model_plan,
    canonical_manifest_sha256,
    load_json_strict,
    load_manifest,
    render_clone_script,
    render_plan_text,
    resolve_model_closure,
    run_doctor,
    topological_sort_repos,
    validate_manifest,
)
from silistack.cli import main as cli_main, run_selftest  # noqa: E402

_FORBIDDEN_EXTS = {
    ".pyc", ".pyo", ".safetensors", ".slqi", ".slgb", ".slqw",
    ".so", ".o", ".a", ".bin", ".pt", ".pth", ".ckpt", ".onnx", ".gguf",
}
_RX_INTERNAL = re.compile(
    r"(?:(?i:\btrack[-_ ]?s\d+[a-z0-9_-]*\b)"
    r"|\bEXP-Q\d+[A-Za-z0-9_-]*\b"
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
        self.assertGreaterEqual(len(ids), 12)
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
        self.assertEqual(cli_main(["doctor", "--json"]), 0)
        self.assertEqual(cli_main(["plan", "--model", "siligemma"]), 0)
        self.assertEqual(cli_main(["clone-plan", "--model", "siliqwen", "--shell"]), 0)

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
            tmp = Path(tmp_str)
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
        self.assertGreaterEqual(py_count, 6)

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
