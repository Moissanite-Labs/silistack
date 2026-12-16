#!/usr/bin/env python3
"""Pure-CPU verification, C11/C++20 parity, negative controls, and hygiene suite for silitok.

Strictly CPU-only (CUDA_VISIBLE_DEVICES="", zero PyTorch/HF weight loads, pure stdlib).
Zero bare asserts, zero unseeded RNG, LF-only, bit-identical deterministic output across:
  python3 -I -B tests/test_silitok_cpu.py
  python3 -I -O -B tests/test_silitok_cpu.py
  python3 -I -B -W error tests/test_silitok_cpu.py
"""

from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silitok import (  # noqa: E402
    GEMMA4_262K_PLE_SPEC,
    GEMMA4_E2B_CONTRACT,
    INKLING2_CONTRACT,
    QWEN25_CONTRACT,
    AsyncDoubleBufferedPleStreamer,
    ChatTemplateParityError,
    CpuPleHostTable,
    NllAggregationError,
    PleContractError,
    PleLayoutSpec,
    StrictJsonError,
    TokenizerContractError,
    TokenWeightedNllAccumulator,
    aggregate_token_nll,
    assert_sequence_has_bos,
    bf16_bits_from_f32,
    check_batch_bos_invariant,
    check_chat_template_parity,
    compute_cross_entropy_from_logits,
    diagnose_upstream_bos_drop,
    encode_with_bos_guard,
    f32_from_bf16_bits,
    slice_wt2_windows_with_bos,
    verify_async_double_buffer_parity,
    verify_bos_nll_recovery,
    verify_prompt_completion_prefix,
    verify_token_weighted_vs_example_mean,
    verify_tokenizer_dir,
)
from silitok.io_utils import read_strict_json  # noqa: E402


def _check(cond: bool, name: str, failures: list[str]) -> None:
    if not cond:
        failures.append(name)


def _check_repo_hygiene(failures: list[str]) -> dict[str, int]:
    slash = chr(47)
    rx_home = re.compile(slash + "ho" + "me" + slash + r"[A-Za-z0-9._-]+")
    rx_users = re.compile(slash + "Us" + "ers" + slash + r"[A-Za-z0-9._-]+")
    rx_secret = re.compile(
        r"(?:hf_[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|gho_[A-Za-z0-9]{20}"
        r"|github_pat_[A-Za-z0-9_]{20}|sk-[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16})"
    )
    rx_internal = re.compile(
        r"(?:\bTrack[-_ ]?S\d+\w*\b|\bEXP-" + r"Q\d+\w*\b|\bKG-" + r"[A-Z0-9_-]+\b"
        r"|\bSOP-" + r"\d+\w*\b|\bCS-" + r"\d+\w*\b|\bAUDIT-" + r"[A-Z0-9_-]+\b"
        r"|\bP23" + r"[0-9][a-z]*\b|(?<![/A-Za-z0-9_])#45" + r"\d{2}\b)"
    )
    bad_exts = {".slqi", ".slgb", ".slqw", ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".so", ".o", ".a"}
    text_exts = {".py", ".c", ".cpp", ".h", ".hpp", ".md", ".json", ".yml", ".yaml", ".toml", ".txt"}

    checked = 0
    elf = 0
    weights = 0
    pycache = 0

    for p in sorted(REPO_ROOT.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_symlink():
            failures.append(f"symlink:{p.name}")
            continue
        if p.name == "__pycache__" or p.suffix in (".pyc", ".pyo"):
            pycache += 1
        if not p.is_file():
            continue
        if p.suffix in bad_exts:
            weights += 1
        raw = p.read_bytes()
        if raw[:4] == b"\x7fELF":
            elf += 1
        if p.suffix in text_exts or p.name == "Makefile":
            checked += 1
            rel = str(p.relative_to(REPO_ROOT))
            _check(b"\r" not in raw, f"crlf:{rel}", failures)
            txt = raw.decode("utf-8", "strict")
            _check(rx_home.search(txt) is None, f"home_leak:{rel}", failures)
            _check(rx_users.search(txt) is None, f"users_leak:{rel}", failures)
            _check(rx_secret.search(txt) is None, f"secret_leak:{rel}", failures)
            _check(rx_internal.search(txt) is None, f"internal_id:{rel}", failures)
            if p.suffix == ".py":
                tree = ast.parse(txt, filename=rel)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assert):
                        failures.append(f"bare_assert:{rel}:{getattr(node, 'lineno', 0)}")
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name) and node.func.value.id == "random":
                            if node.func.attr != "Random":
                                failures.append(f"unseeded_rng:{rel}:{node.func.attr}")
    _check(elf == 0 and weights == 0 and pycache == 0, f"artifacts_elf={elf}_wt={weights}_pyc={pycache}", failures)
    return {"files_checked": checked, "elf": elf, "weights": weights, "pycache": pycache}


class _UpstreamNoBosGemma4Tokenizer:
    """Mock mimicking upstream Gemma4Tokenizer omitting bos=2 even with add_special_tokens=True."""

    vocab_size = 262144
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0
    bos_token = "<bos>"
    eos_token = "<eos>"
    pad_token = "<pad>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [100 + (ord(ch) % 200) for ch in text] if text else [31]

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str | list[int]:
        chunks = ["<bos>"]
        for m in messages:
            chunks.append(f"<start_of_turn>{m['role']}\n{m['content']}<end_of_turn>\n")
        if add_generation_prompt:
            chunks.append("<start_of_turn>model\n")
        rendered = "".join(chunks)
        if not tokenize:
            return rendered
        return [2, *self.encode(rendered, add_special_tokens=False)]


def _test_bos_guard(failures: list[str]) -> None:
    tok = _UpstreamNoBosGemma4Tokenizer()
    diag = diagnose_upstream_bos_drop(tok, "Solve 2 + 2", contract=GEMMA4_E2B_CONTRACT)
    _check(diag.upstream_dropped_bos, "detects_upstream_bos_drop", failures)
    _check(diag.guarded_ids[0] == 2, "guarded_ids_prepend_bos2", failures)

    strict_caught = False
    try:
        encode_with_bos_guard(tok, "Solve 2 + 2", contract=GEMMA4_E2B_CONTRACT, strict_upstream=True)
    except ValueError as exc:
        strict_caught = isinstance(exc, TokenizerContractError)
    _check(strict_caught, "strict_upstream_raises_ValueError", failures)

    for bad_seq in ([], [31, 42], [1, 42], [2, 262144]):
        raised = False
        try:
            assert_sequence_has_bos(bad_seq, bos_id=2, vocab_size=262144, label="neg")
        except ValueError:
            raised = True
        _check(raised, f"rejects_bad_seq:{bad_seq}", failures)

    bool_caught = False
    try:
        assert_sequence_has_bos([True, 10], bos_id=2)  # type: ignore[list-item]
    except ValueError:
        bool_caught = True
    _check(bool_caught, "rejects_bool_token_id", failures)

    # Left-padded batch BOS check + negative control
    check_batch_bos_invariant([[0, 0, 2, 10], [2, 11, 12, 13]], [[0, 0, 1, 1], [1, 1, 1, 1]], bos_id=2, vocab_size=262144)
    left_bad = False
    try:
        check_batch_bos_invariant([[0, 0, 99, 10]], [[0, 0, 1, 1]], bos_id=2)
    except ValueError:
        left_bad = True
    _check(left_bad, "rejects_left_padded_missing_bos", failures)

    # WT2 slicing + collapse recovery verification (-6.453 nat rescue)
    wins, raw0 = slice_wt2_windows_with_bos(list(range(100, 600)), n_chunks=4, seq_len=32, seed=182, bos_id=2)
    _check(len(wins) == 4 and all(w[0] == 2 and len(w) == 32 for w in wins), "wt2_bos_windows", failures)
    _check(raw0[0] != 2 and len(raw0) == 32, "wt2_raw0_unprefixed", failures)
    rec = verify_bos_nll_recovery(11.101388, 4.648381)
    _check(rec["nll_delta"] < -6.0, "bos_nll_recovery_delta", failures)

    rec_fail = False
    try:
        verify_bos_nll_recovery(11.1, 10.9)
    except ValueError:
        rec_fail = True
    _check(rec_fail, "rejects_unrecovered_bos_collapse", failures)

    pids, fids = verify_prompt_completion_prefix(tok, "2+2=", "4", contract=GEMMA4_E2B_CONTRACT)
    _check(fids[: len(pids)] == pids and pids[0] == 2, "prompt_completion_prefix_bos2", failures)

    # Verify presets are well-formed
    _check(QWEN25_CONTRACT.vocab_size == 151936 and INKLING2_CONTRACT.vocab_size == 200058, "preset_contracts", failures)


def _test_dir_and_chat_template_parity(failures: list[str]) -> None:
    tok = _UpstreamNoBosGemma4Tokenizer()
    msgs = [{"role": "user", "content": "Hello"}]
    parity = check_chat_template_parity(
        tok_a=tok,
        tok_b=tok,
        messages=msgs,
        required_markers=("<start_of_turn>", "<end_of_turn>"),
        bos_token="<bos>",
        bos_token_id=2,
    )
    _check(parity["status"] == "PASS", "chat_render_parity", failures)

    mismatch_caught = False
    try:
        check_chat_template_parity(template_a="<start_of_turn>A<end_of_turn>", template_b="<start_of_turn>B<end_of_turn>")
    except ChatTemplateParityError:
        mismatch_caught = True
    _check(mismatch_caught, "rejects_template_mismatch", failures)

    with tempfile.TemporaryDirectory(prefix="silitok_dir_") as td:
        d = Path(td)
        tpl = "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
        (d / "config.json").write_text(
            json.dumps({"text_config": {"vocab_size": 262144, "bos_token_id": 2, "eos_token_id": [1, 106], "pad_token_id": 0}}) + "\n",
            encoding="utf-8",
        )
        (d / "generation_config.json").write_text(
            json.dumps({"bos_token_id": 2, "eos_token_id": [1, 106], "pad_token_id": 0}) + "\n",
            encoding="utf-8",
        )
        (d / "tokenizer_config.json").write_text(
            json.dumps({
                "bos_token": "<bos>",
                "eos_token": "<eos>",
                "pad_token": "<pad>",
                "chat_template": tpl,
                "added_tokens_decoder": {"0": {"content": "<pad>"}, "1": {"content": "<eos>"}, "2": {"content": "<bos>"}},
            }) + "\n",
            encoding="utf-8",
        )
        (d / "chat_template.jinja").write_text(tpl, encoding="utf-8")
        res = verify_tokenizer_dir(d, contract=GEMMA4_E2B_CONTRACT, require_chat_template=True)
        _check(res["status"] == "PASS", "verify_tokenizer_dir_pass", failures)

        # Negative control: corrupt chat_template.jinja vs tokenizer_config.json
        (d / "chat_template.jinja").write_text(tpl + "DRIFT", encoding="utf-8")
        drift_caught = False
        try:
            verify_tokenizer_dir(d, contract=GEMMA4_E2B_CONTRACT, require_chat_template=True)
        except ChatTemplateParityError:
            drift_caught = True
        _check(drift_caught, "rejects_jinja_vs_config_drift", failures)

        # Strict JSON negative controls: duplicate key + symlink
        dup_p = d / "dup.json"
        dup_p.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
        dup_caught = False
        try:
            read_strict_json(dup_p)
        except StrictJsonError:
            dup_caught = True
        _check(dup_caught, "rejects_duplicate_json_key", failures)


def _test_token_weighted_nll(failures: list[str]) -> None:
    # Unequal lengths: seq0 has 2 tokens @ 1.0 nat, seq1 has 6 tokens @ 3.0 nats -> exact weighted = (2 + 18) / 8 = 2.5
    # Naive per-example mean would erroneously give (1.0 + 3.0) / 2 = 2.0!
    res = aggregate_token_nll([[1.0, 1.0, 99.0], [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]], masks=[[1, 1, 0], [1, 1, 1, 1, 1, 1]])
    _check(math.isclose(res.token_weighted_nll, 2.5, abs_tol=1e-12), "exact_token_weighted_nll", failures)
    _check(math.isclose(res.unweighted_example_mean_nll, 2.0, abs_tol=1e-12), "unweighted_mean_diag", failures)
    _check(math.isclose(res.aggregation_skew_nats, 0.5, abs_tol=1e-12), "aggregation_skew", failures)

    acc = TokenWeightedNllAccumulator()
    acc.add_weighted_summary(2.0, 2)
    acc.add_weighted_summary(18.0, 6)
    acc.verify_no_mixing(2.5)
    mix_caught = False
    try:
        verify_token_weighted_vs_example_mean([1.0, 3.0], [2, 6], 2.0)
    except NllAggregationError:
        mix_caught = True
    _check(mix_caught, "rejects_per_example_nll_mixing", failures)

    ce = compute_cross_entropy_from_logits([[4.0, 0.0], [0.0, 4.0]], [0, 1], softcap=30.0)
    _check(ce.token_weighted_nll < 0.05 and ce.total_tokens == 2, "softcap_cross_entropy", failures)


def _test_262k_cpu_ple(failures: list[str]) -> None:
    _check(GEMMA4_262K_PLE_SPEC.vocab_size == 262144, "ple_262k_vocab", failures)
    _check(GEMMA4_262K_PLE_SPEC.bytes_per_token == 17920, "ple_17920_b_per_tok", failures)
    _check(GEMMA4_262K_PLE_SPEC.table_bytes == 4697620480, "ple_table_bytes", failures)
    _check(GEMMA4_262K_PLE_SPEC.total_stage_bytes == 573440, "ple_stage_bytes", failures)
    _check(math.isclose(GEMMA4_262K_PLE_SPEC.embed_scale, 16.0, abs_tol=1e-12), "ple_scale_16", failures)

    # BF16 bit-roundtrip check
    b16 = bf16_bits_from_f32(1.25)
    _check(math.isclose(f32_from_bf16_bits(b16), 1.25, abs_tol=1e-6), "bf16_roundtrip", failures)

    # Ping-pong double-buffered async DMA parity vs synchronous lookup across 262K vocab boundaries
    spec = PleLayoutSpec(vocab_size=262144, num_layers=6, ple_dim=16, max_batch=4)
    tbl = CpuPleHostTable(spec, pad_token_id=0)
    rng = random.Random(184262)
    for tid in (2, 106, 4096, 262143):
        tbl.set_row_f32(tid, [rng.uniform(-2.0, 2.0) for _ in range(spec.row_elems)])
    parity = verify_async_double_buffer_parity(tbl, [[2, 106], [0, 4096, 262143], [2, 4096], [262143]])
    _check(parity["status"] == "PASS" and parity["max_abs_diff"] == 0.0, "ple_async_ping_pong_parity", failures)

    # Hazard & OOB negative controls
    streamer = AsyncDoubleBufferedPleStreamer(tbl)
    streamer.submit_gather(0, [2])
    streamer.submit_gather(1, [106])
    hazard_caught = False
    try:
        streamer.submit_gather(2, [262143])  # Bank 0 still in flight!
    except PleContractError:
        hazard_caught = True
    _check(hazard_caught, "rejects_dma_bank_overwrite_hazard", failures)

    oob_caught = False
    try:
        tbl.get_row_bf16_bytes(262144)
    except PleContractError:
        oob_caught = True
    _check(oob_caught, "rejects_ple_oob_token", failures)


def _test_c_and_cli(failures: list[str]) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    c_bin = Path("/tmp/silitok_build/silitok_c_test")
    cpp_bin = Path("/tmp/silitok_build/silitok_cpp_test")
    if not c_bin.is_file() or not cpp_bin.is_file():
        subprocess.run(["make", "compile-c", "compile-cpp"], cwd=str(REPO_ROOT), env=env, check=True)
    pc = subprocess.run([str(c_bin)], env=env, capture_output=True, text=True, check=False)
    pcpp = subprocess.run([str(cpp_bin)], env=env, capture_output=True, text=True, check=False)
    _check(pc.returncode == 0 and json.loads(pc.stdout)["fails"] == 0, "c11_header_test", failures)
    _check(pcpp.returncode == 0 and json.loads(pcpp.stdout)["fails"] == 0, "cpp20_header_test", failures)

    # CLI checks: valid verify, fail-closed missing BOS verify, ple-layout, selftest
    cli_path = str(REPO_ROOT / "silitok" / "cli.py")
    p_ok = subprocess.run(
        [sys.executable, "-I", "-B", cli_path, "verify", "--contract", "gemma4", "--tokens", "2,31,106", "--json"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    ok_json = json.loads(p_ok.stdout) if p_ok.stdout.strip().startswith("{") else {}
    _check(p_ok.returncode == 0 and ok_json.get("status") == "PASS", "cli_verify_pass", failures)

    p_bad = subprocess.run(
        [sys.executable, "-I", "-B", cli_path, "verify", "--contract", "gemma4", "--tokens", "31,106", "--json"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    bad_json = json.loads(p_bad.stderr) if p_bad.stderr.strip().startswith("{") else {}
    _check(p_bad.returncode != 0 and bad_json.get("status") == "FAIL", "cli_verify_rejects_no_bos", failures)

    p_st = subprocess.run(
        [sys.executable, "-I", "-B", cli_path, "selftest"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
    )
    st_json = json.loads(p_st.stdout) if p_st.stdout.strip().startswith("{") else {}
    _check(p_st.returncode == 0 and st_json.get("status") == "PASS", "cli_selftest_pass", failures)


def main() -> int:
    failures: list[str] = []
    hygiene = _check_repo_hygiene(failures)
    _test_bos_guard(failures)
    _test_dir_and_chat_template_parity(failures)
    _test_token_weighted_nll(failures)
    _test_262k_cpu_ple(failures)
    _test_c_and_cli(failures)

    out = {
        "suite": "test_silitok_cpu",
        "status": "PASS" if not failures else "FAIL",
        "fails": len(failures),
        "failures": failures,
        "hygiene": hygiene,
        "ple_262k_table_bytes": GEMMA4_262K_PLE_SPEC.table_bytes,
    }
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
