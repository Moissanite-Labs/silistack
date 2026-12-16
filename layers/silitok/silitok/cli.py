"""Command-line interface for silitok verification and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Sequence

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from silitok.contracts import (  # type: ignore[import-not-found]
        GEMMA4_E2B_CONTRACT,
        TokenizerContract,
        assert_sequence_has_bos,
        assert_valid_token_ids,
        check_batch_bos_invariant,
        check_chat_template_parity,
        get_contract,
        slice_wt2_windows_with_bos,
        verify_bos_nll_recovery,
        verify_tokenizer_dir,
    )
    from silitok.cpu_ple import (  # type: ignore[import-not-found]
        GEMMA4_262K_PLE_SPEC,
        CpuPleHostTable,
        PleLayoutSpec,
        verify_async_double_buffer_parity,
    )
    from silitok.errors import SilitokError  # type: ignore[import-not-found]
    from silitok.io_utils import read_strict_json  # type: ignore[import-not-found]
    from silitok.nll import (  # type: ignore[import-not-found]
        aggregate_token_nll,
        compute_cross_entropy_from_logits,
        verify_token_weighted_vs_example_mean,
    )
else:
    from .contracts import (
        GEMMA4_E2B_CONTRACT,
        TokenizerContract,
        assert_sequence_has_bos,
        assert_valid_token_ids,
        check_batch_bos_invariant,
        check_chat_template_parity,
        get_contract,
        slice_wt2_windows_with_bos,
        verify_bos_nll_recovery,
        verify_tokenizer_dir,
    )
    from .cpu_ple import (
        GEMMA4_262K_PLE_SPEC,
        CpuPleHostTable,
        PleLayoutSpec,
        verify_async_double_buffer_parity,
    )
    from .errors import SilitokError
    from .io_utils import read_strict_json
    from .nll import (
        aggregate_token_nll,
        compute_cross_entropy_from_logits,
        verify_token_weighted_vs_example_mean,
    )


def _parse_int_csv(raw: str) -> list[int]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("Expected non-empty comma-separated integer list")
    return [int(p) for p in parts]


def _run_selftest() -> dict[str, object]:
    # 1. Fail-closed BOS guard + collapse recovery
    neg_caught = False
    try:
        assert_sequence_has_bos([31, 42, 53], bos_id=GEMMA4_E2B_CONTRACT.bos_token_id, label="selftest")
    except ValueError:
        neg_caught = True
    if not neg_caught:
        raise RuntimeError("BOS negative control failed")
    rec = verify_bos_nll_recovery(11.101388, 4.648381)
    wins, raw0 = slice_wt2_windows_with_bos(
        list(range(100, 600)), n_chunks=4, seq_len=32, seed=42, bos_id=2, vocab_size=262144
    )
    check_batch_bos_invariant(wins, [[1] * 32 for _ in wins], bos_id=2, vocab_size=262144)

    # 2. Token-weighted vs unweighted example mean anti-mixing check
    res_nll = aggregate_token_nll([[1.0, 1.0], [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]])
    mixing_caught = False
    try:
        verify_token_weighted_vs_example_mean([1.0, 3.0], [2, 6], 2.0)
    except ValueError:
        mixing_caught = True
    if not mixing_caught:
        raise RuntimeError("NLL anti-mixing control failed")
    ce_res = compute_cross_entropy_from_logits([[2.0, 0.5, -1.0], [0.1, 3.0, 0.2]], [0, 1], softcap=30.0)

    # 3. 262K CPU-PLE ping-pong double-buffered parity check (compact layer/dim view + full 262K spec)
    compact_spec = PleLayoutSpec(vocab_size=262144, num_layers=4, ple_dim=16, max_batch=4)
    tbl = CpuPleHostTable(compact_spec, pad_token_id=0)
    rng = random.Random(262144)
    for tid in (2, 100, 1000, 262143):
        tbl.set_row_f32(tid, [rng.uniform(-1.5, 1.5) for _ in range(compact_spec.row_elems)])
    ple_res = verify_async_double_buffer_parity(tbl, [[2, 100], [0, 1000, 262143], [2, 262143]])

    # 4. Chat template parity check
    tpl = "{{ bos_token }}{% for m in messages %}<start_of_turn>{{ m['role'] }}\n{{ m['content'] }}<end_of_turn>\n{% endfor %}"
    tpl_res = check_chat_template_parity(
        template_a=tpl,
        template_b=tpl,
        required_markers=("<start_of_turn>", "<end_of_turn>"),
    )

    return {
        "schema": "silitok.selftest.v1",
        "bos_guard": "PASS",
        "bos_recovery_delta_nats": round(float(rec["nll_delta"]), 6),
        "wt2_raw0_len": len(raw0),
        "token_weighted_nll": res_nll.token_weighted_nll,
        "unweighted_skew_nats": res_nll.aggregation_skew_nats,
        "softcap_ce_nll": round(ce_res.token_weighted_nll, 8),
        "ple_262k_table_bytes": GEMMA4_262K_PLE_SPEC.table_bytes,
        "ple_262k_per_tok_bytes": GEMMA4_262K_PLE_SPEC.bytes_per_token,
        "ple_262k_stage_bytes": GEMMA4_262K_PLE_SPEC.total_stage_bytes,
        "ple_async_max_diff": ple_res["max_abs_diff"],
        "chat_template_sha256": tpl_res["template_sha256"],
        "status": "PASS",
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="silitok", description="Tokenizer contract, BOS guard, and 262K CPU-PLE CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="Verify tokenizer directory and/or token sequence contract")
    pv.add_argument("--model-dir", type=Path, default=None, help="Directory with tokenizer_config.json / tokenizer.json")
    pv.add_argument("--contract", type=str, default="gemma4", help="Contract preset: gemma4, qwen25, inkling2")
    pv.add_argument("--tokens", type=str, default=None, help="Comma-separated token IDs to validate")
    pv.add_argument("--bos-id", type=int, default=None, help="Override expected BOS token ID")
    pv.add_argument("--eos-ids", type=str, default=None, help="Override comma-separated EOS token IDs")
    pv.add_argument("--pad-id", type=int, default=None, help="Override expected PAD token ID")
    pv.add_argument("--check-chat-template", action="store_true", help="Require chat template presence and parity")
    pv.add_argument("--json", action="store_true", help="Emit structured JSON output")

    pn = sub.add_parser("check-nll", help="Verify token-weighted NLL JSON summary against unweighted mixing")
    pn.add_argument("--summary-json", type=Path, required=True, help="JSON with per_example_means, token_counts, reported_nll")
    pn.add_argument("--tol", type=float, default=1e-9, help="Tolerance in nats")

    pp = sub.add_parser("ple-layout", help="Compute 262K CPU-PLE async double-buffered DMA layout")
    pp.add_argument("--vocab-size", type=int, default=262144)
    pp.add_argument("--layers", type=int, default=35)
    pp.add_argument("--ple-dim", type=int, default=256)
    pp.add_argument("--max-batch", type=int, default=16)
    pp.add_argument("--dtype-bytes", type=int, default=2)
    pp.add_argument("--pcie-gb-s", type=float, default=16.0)

    sub.add_parser("selftest", help="Run pure-CPU deterministic self-test")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "selftest":
            out = _run_selftest()
            sys.stdout.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 0

        if args.command == "ple-layout":
            spec = PleLayoutSpec(
                vocab_size=int(args.vocab_size),
                num_layers=int(args.layers),
                ple_dim=int(args.ple_dim),
                max_batch=int(args.max_batch),
                dtype_bytes=int(args.dtype_bytes),
                pcie_bandwidth_gb_s=float(args.pcie_gb_s),
            )
            sys.stdout.write(json.dumps(spec.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 0

        if args.command == "check-nll":
            data = read_strict_json(args.summary_json)
            res = verify_token_weighted_vs_example_mean(
                data["per_example_means"],
                data["token_counts"],
                float(data["reported_nll"]),
                tol=float(args.tol),
            )
            payload = {
                "status": "PASS",
                "token_weighted_nll": res.token_weighted_nll,
                "perplexity": res.perplexity,
                "total_tokens": res.total_tokens,
                "example_count": res.example_count,
                "unweighted_example_mean_nll": res.unweighted_example_mean_nll,
                "aggregation_skew_nats": res.aggregation_skew_nats,
            }
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
            return 0

        if args.command == "verify":
            base_c = get_contract(args.contract)
            contract = TokenizerContract(
                name=base_c.name,
                vocab_size=base_c.vocab_size,
                bos_token_id=args.bos_id if args.bos_id is not None else base_c.bos_token_id,
                eos_token_ids=tuple(_parse_int_csv(args.eos_ids)) if args.eos_ids is not None else base_c.eos_token_ids,
                pad_token_id=args.pad_id if args.pad_id is not None else base_c.pad_token_id,
                require_bos=(args.bos_id is not None) or base_c.require_bos,
                bos_token=base_c.bos_token,
                eos_token=base_c.eos_token,
                pad_token=base_c.pad_token,
                required_chat_markers=base_c.required_chat_markers,
                padded_vocab_size=base_c.padded_vocab_size,
            )
            report: dict[str, object] = {"contract": contract.name, "status": "PASS"}
            if args.model_dir is None and args.tokens is None:
                raise SilitokError("MISSING_TARGET", "Provide --model-dir and/or --tokens to verify")
            if args.model_dir is not None:
                report["directory"] = verify_tokenizer_dir(
                    args.model_dir,
                    contract=contract,
                    require_chat_template=bool(args.check_chat_template),
                )
            if args.tokens is not None:
                toks = _parse_int_csv(args.tokens)
                max_v = contract.padded_vocab_size if contract.padded_vocab_size is not None else contract.vocab_size
                if contract.require_bos:
                    checked = assert_sequence_has_bos(
                        toks,
                        bos_id=int(contract.bos_token_id),
                        vocab_size=max_v,
                        label="cli.tokens",
                    )
                else:
                    checked = assert_valid_token_ids(toks, vocab_size=max_v, label="cli.tokens")
                report["sequence"] = {
                    "length": len(checked),
                    "first_token": checked[0],
                    "bos_verified": bool(contract.require_bos),
                }
            if args.json:
                sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            else:
                sys.stdout.write(f"SILITOK_VERIFY_PASS contract={contract.name}\n")
            return 0

    except (SilitokError, ValueError, OSError) as exc:
        err_payload = {"status": "FAIL", "error": str(exc)}
        sys.stderr.write(json.dumps(err_payload, sort_keys=True) + "\n")
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
