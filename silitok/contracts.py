"""Strict tokenizer contract verification, fail-closed BOS guard, and chat-template parity."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

from .errors import ChatTemplateParityError, TokenizerContractError
from .io_utils import read_strict_json, read_strict_utf8_lf, sha256_text


def _as_strict_int(value: Any, *, label: str) -> int:
    """Convert an integer value while rejecting bools masquerading as ints."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenizerContractError("INVALID_INT_TOKEN", f"{label} must be an integer, got {type(value).__name__}")
    return int(value)


def _normalize_eos_ids(raw_eos: Any) -> tuple[int, ...]:
    if raw_eos is None:
        return ()
    if isinstance(raw_eos, (list, tuple)):
        return tuple(_as_strict_int(x, label="eos_token_id") for x in raw_eos)
    return (_as_strict_int(raw_eos, label="eos_token_id"),)


@dataclasses.dataclass(frozen=True)
class TokenizerContract:
    """Immutable specification of a model family's tokenizer invariants."""

    name: str
    vocab_size: int
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    pad_token_id: int | None
    require_bos: bool = True
    bos_token: str | None = None
    eos_token: str | None = None
    pad_token: str | None = None
    required_chat_markers: tuple[str, ...] = ()
    padded_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise TokenizerContractError("BAD_VOCAB", f"vocab_size must be positive, got {self.vocab_size}")
        max_vocab = self.padded_vocab_size if self.padded_vocab_size is not None else self.vocab_size
        if max_vocab < self.vocab_size:
            raise TokenizerContractError("BAD_VOCAB", "padded_vocab_size < vocab_size")
        if not self.eos_token_ids:
            raise TokenizerContractError("MISSING_EOS", f"{self.name}: eos_token_ids must be non-empty")
        for eid in self.eos_token_ids:
            if eid < 0 or eid >= max_vocab:
                raise TokenizerContractError("INVALID_EOS", f"{self.name}: eos_token_id={eid} out of [0, {max_vocab})")
        if self.pad_token_id is not None and (self.pad_token_id < 0 or self.pad_token_id >= max_vocab):
            raise TokenizerContractError("INVALID_PAD", f"{self.name}: pad_token_id={self.pad_token_id} out of range")
        if self.require_bos:
            if self.bos_token_id is None or self.bos_token_id < 0 or self.bos_token_id >= max_vocab:
                raise TokenizerContractError(
                    "MISSING_BOS_CONTRACT",
                    f"{self.name}: require_bos=True requires valid bos_token_id, got {self.bos_token_id}",
                )


GEMMA4_E2B_CONTRACT = TokenizerContract(
    name="gemma4",
    vocab_size=262144,
    bos_token_id=2,
    eos_token_ids=(1, 106),
    pad_token_id=0,
    require_bos=True,
    bos_token="<bos>",
    eos_token="<eos>",
    pad_token="<pad>",
    required_chat_markers=("<start_of_turn>", "<end_of_turn>"),
)

QWEN25_CONTRACT = TokenizerContract(
    name="qwen25",
    vocab_size=151936,
    bos_token_id=None,
    eos_token_ids=(151645, 151643),
    pad_token_id=151643,
    require_bos=False,
    eos_token="<|im_end|>",
    pad_token="<|endoftext|>",
    required_chat_markers=("<|im_start|>", "<|im_end|>"),
)

INKLING2_CONTRACT = TokenizerContract(
    name="inkling2",
    vocab_size=200058,
    padded_vocab_size=201024,
    bos_token_id=None,
    eos_token_ids=(200006,),
    pad_token_id=200006,
    require_bos=False,
)

BUILTIN_CONTRACTS: dict[str, TokenizerContract] = {
    "gemma4": GEMMA4_E2B_CONTRACT,
    "qwen25": QWEN25_CONTRACT,
    "inkling2": INKLING2_CONTRACT,
}


def get_contract(name: str) -> TokenizerContract:
    """Lookup a built-in tokenizer contract by canonical name."""
    key = name.strip().lower()
    if key not in BUILTIN_CONTRACTS:
        known = ", ".join(sorted(BUILTIN_CONTRACTS))
        raise TokenizerContractError("UNKNOWN_CONTRACT", f"Unknown contract {name!r}; expected one of: {known}")
    return BUILTIN_CONTRACTS[key]


def assert_valid_token_ids(
    ids: Sequence[int],
    *,
    vocab_size: int,
    label: str = "input",
    allow_empty: bool = False,
) -> list[int]:
    """Validate token ID sequence type and vocabulary bounds [0, vocab_size)."""
    if vocab_size <= 0:
        raise TokenizerContractError("BAD_VOCAB", f"vocab_size must be positive, got {vocab_size}")
    seq = [_as_strict_int(t, label=label) for t in ids]
    if not seq and not allow_empty:
        raise TokenizerContractError("EMPTY_TOKENS", f"Empty token sequence for {label}")
    for idx, tid in enumerate(seq):
        if tid < 0 or tid >= vocab_size:
            raise TokenizerContractError(
                "TOKEN_OOB",
                f"Token ID out of vocabulary bounds [0, {vocab_size}) at {label}[{idx}]: got {tid}",
            )
    return seq


def assert_sequence_has_bos(
    ids: Sequence[int],
    *,
    bos_id: int = 2,
    vocab_size: int | None = None,
    label: str = "input",
) -> list[int]:
    """Enforce fail-closed ValueError when sequence is empty or missing explicit BOS."""
    bos_val = _as_strict_int(bos_id, label="bos_id")
    if bos_val < 0:
        raise TokenizerContractError("INVALID_BOS_ID", f"bos_id must be >= 0, got {bos_val}")
    seq = [_as_strict_int(t, label=label) for t in ids]
    if not seq:
        raise TokenizerContractError("EMPTY_TOKENS", f"Empty token sequence for {label}; expected ids[0] == {bos_val}")
    if seq[0] != bos_val:
        raise TokenizerContractError(
            "MISSING_BOS",
            f"Missing explicit BOS token for {label}: expected ids[0] == {bos_val}, got {seq[0]}",
        )
    if vocab_size is not None:
        assert_valid_token_ids(seq, vocab_size=vocab_size, label=label)
    return seq


def verify_tokenizer_metadata(tok: Any, contract: TokenizerContract) -> dict[str, Any]:
    """Validate runtime tokenizer attributes (BOS/EOS/PAD/vocab) against contract."""
    tok_bos = getattr(tok, "bos_token_id", None)
    tok_eos = getattr(tok, "eos_token_id", None)
    tok_pad = getattr(tok, "pad_token_id", None)
    tok_vocab = getattr(tok, "vocab_size", None)

    if contract.require_bos:
        if tok_bos is None:
            raise TokenizerContractError(
                "MISSING_TOK_BOS",
                f"{contract.name}: tokenizer.bos_token_id is None (expected {contract.bos_token_id})",
            )
        bos_int = _as_strict_int(tok_bos, label="tokenizer.bos_token_id")
        if bos_int != contract.bos_token_id:
            raise TokenizerContractError(
                "BOS_MISMATCH",
                f"{contract.name}: tokenizer.bos_token_id={bos_int} != expected {contract.bos_token_id}",
            )
    elif contract.bos_token_id is not None and tok_bos is not None:
        bos_int = _as_strict_int(tok_bos, label="tokenizer.bos_token_id")
        if bos_int != contract.bos_token_id:
            raise TokenizerContractError(
                "BOS_MISMATCH",
                f"{contract.name}: tokenizer.bos_token_id={bos_int} != expected {contract.bos_token_id}",
            )

    if tok_eos is None:
        raise TokenizerContractError("MISSING_TOK_EOS", f"{contract.name}: tokenizer.eos_token_id is None")
    eos_int = _as_strict_int(tok_eos, label="tokenizer.eos_token_id")
    if eos_int not in contract.eos_token_ids:
        raise TokenizerContractError(
            "EOS_MISMATCH",
            f"{contract.name}: tokenizer.eos_token_id={eos_int} not in {contract.eos_token_ids}",
        )

    if contract.pad_token_id is not None:
        if tok_pad is None:
            raise TokenizerContractError("MISSING_TOK_PAD", f"{contract.name}: tokenizer.pad_token_id is None")
        pad_int = _as_strict_int(tok_pad, label="tokenizer.pad_token_id")
        if pad_int != contract.pad_token_id:
            raise TokenizerContractError(
                "PAD_MISMATCH",
                f"{contract.name}: tokenizer.pad_token_id={pad_int} != expected {contract.pad_token_id}",
            )

    if tok_vocab is not None:
        vocab_int = _as_strict_int(tok_vocab, label="tokenizer.vocab_size")
        if vocab_int != contract.vocab_size:
            raise TokenizerContractError(
                "VOCAB_SIZE_MISMATCH",
                f"{contract.name}: tokenizer.vocab_size={vocab_int} != expected {contract.vocab_size}",
            )

    for attr, expected_str in (
        ("bos_token", contract.bos_token),
        ("eos_token", contract.eos_token),
        ("pad_token", contract.pad_token),
    ):
        if expected_str is not None and hasattr(tok, attr):
            actual_str = getattr(tok, attr)
            if actual_str is not None and actual_str != expected_str:
                raise ChatTemplateParityError(
                    "SPECIAL_TOKEN_STR_MISMATCH",
                    f"{contract.name}: {attr}={actual_str!r} != expected {expected_str!r}",
                )

    return {
        "contract": contract.name,
        "bos_token_id": tok_bos,
        "eos_token_id": eos_int,
        "pad_token_id": tok_pad,
        "vocab_size": tok_vocab if tok_vocab is not None else contract.vocab_size,
    }


def _call_encode(tok: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    if hasattr(tok, "encode"):
        out = tok.encode(text, add_special_tokens=add_special_tokens)
    elif callable(tok):
        res = tok(text, add_special_tokens=add_special_tokens)
        out = res["input_ids"] if isinstance(res, Mapping) else res
    else:
        raise TokenizerContractError("INVALID_TOKENIZER", "Tokenizer object lacks encode() and __call__()")
    return [_as_strict_int(t, label="encoded_id") for t in out]


@dataclasses.dataclass(frozen=True)
class BosDiagnostic:
    """Diagnostic record comparing upstream add_special_tokens=True vs BOS-guarded output."""

    raw_add_special_ids: tuple[int, ...]
    guarded_ids: tuple[int, ...]
    upstream_dropped_bos: bool
    bos_token_id: int


def diagnose_upstream_bos_drop(
    tok: Any,
    text: str,
    *,
    contract: TokenizerContract = GEMMA4_E2B_CONTRACT,
    label: str = "diagnostic",
) -> BosDiagnostic:
    """Detect whether upstream tok.encode(..., add_special_tokens=True) silently omits BOS."""
    verify_tokenizer_metadata(tok, contract)
    raw_special = _call_encode(tok, text, add_special_tokens=True)
    guarded = encode_with_bos_guard(tok, text, contract=contract, label=label)
    if contract.bos_token_id is None:
        dropped = False
    else:
        dropped = (not raw_special) or (raw_special[0] != contract.bos_token_id)
    return BosDiagnostic(
        raw_add_special_ids=tuple(raw_special),
        guarded_ids=tuple(guarded),
        upstream_dropped_bos=dropped,
        bos_token_id=int(contract.bos_token_id) if contract.bos_token_id is not None else -1,
    )


def encode_with_bos_guard(
    tok: Any,
    text: str,
    *,
    contract: TokenizerContract = GEMMA4_E2B_CONTRACT,
    label: str = "input",
    strict_upstream: bool = False,
) -> list[int]:
    """Encode text with explicit BOS enforcement and fail-closed contract checks.

    If `strict_upstream=False` (default), repairs upstream tokenizers such as
    Gemma4Tokenizer when `add_special_tokens=False/True` omits `bos_token_id` by
    explicitly prepending `contract.bos_token_id`, then enforces the prefix and
    vocab invariant. If `strict_upstream=True`, raises TokenizerContractError
    immediately whenever `tok.encode(text, add_special_tokens=True)` lacks BOS.
    """
    if not isinstance(text, str):
        raise TokenizerContractError("INVALID_TEXT", f"Expected str for {label}, got {type(text).__name__}")
    verify_tokenizer_metadata(tok, contract)
    max_vocab = contract.padded_vocab_size if contract.padded_vocab_size is not None else contract.vocab_size

    if strict_upstream and contract.require_bos:
        raw_special = _call_encode(tok, text, add_special_tokens=True)
        assert_sequence_has_bos(
            raw_special,
            bos_id=int(contract.bos_token_id),
            vocab_size=max_vocab,
            label=f"{label}.upstream",
        )
        return raw_special

    raw_ids = _call_encode(tok, text, add_special_tokens=False)
    if contract.require_bos:
        bos_id = int(contract.bos_token_id)
        ids = raw_ids if (raw_ids and raw_ids[0] == bos_id) else [bos_id, *raw_ids]
        return assert_sequence_has_bos(ids, bos_id=bos_id, vocab_size=max_vocab, label=label)
    return assert_valid_token_ids(raw_ids, vocab_size=max_vocab, label=label, allow_empty=True)


def verify_bos_nll_recovery(
    no_bos_nll: float,
    with_bos_nll: float,
    *,
    min_improvement_nats: float = 2.0,
    max_healthy_nll: float = 8.5,
) -> dict[str, Any]:
    """Verify BOS restoration resolves the ~-6.5 nat missing-BOS collapse."""
    delta = float(with_bos_nll) - float(no_bos_nll)
    improvement = float(no_bos_nll) - float(with_bos_nll)
    if float(with_bos_nll) > max_healthy_nll or improvement < min_improvement_nats:
        raise TokenizerContractError(
            "BOS_RECOVERY_FAILED",
            f"BOS restoration did not recover NLL: no_bos={no_bos_nll:.6f}, "
            f"with_bos={with_bos_nll:.6f}, improvement={improvement:.6f} < {min_improvement_nats:.6f}",
        )
    return {
        "no_bos_nll": float(no_bos_nll),
        "with_bos_nll": float(with_bos_nll),
        "nll_delta": delta,
        "improvement_nats": improvement,
        "status": "RECOVERED",
    }


def _to_int_matrix(obj: Any, *, label: str) -> list[list[int]]:
    if hasattr(obj, "tolist"):
        obj = obj.tolist()
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes)):
        raise TokenizerContractError("INVALID_BATCH", f"{label}: expected 2D sequence")
    rows: list[list[int]] = []
    for r_i, row in enumerate(obj):
        if hasattr(row, "tolist"):
            row = row.tolist()
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
            raise TokenizerContractError("INVALID_BATCH_ROW", f"{label}[{r_i}]: expected 1D sequence")
        rows.append([_as_strict_int(v, label=f"{label}[{r_i}]") for v in row])
    return rows


def check_batch_bos_invariant(
    input_ids: Any,
    attention_mask: Any,
    *,
    bos_id: int = 2,
    vocab_size: int | None = None,
    label: str = "batch",
) -> None:
    """Verify every non-empty row in a padded batch starts its active tokens with bos_id."""
    bos_val = _as_strict_int(bos_id, label="bos_id")
    ids_rows = _to_int_matrix(input_ids, label=f"{label}.input_ids")
    mask_rows = _to_int_matrix(attention_mask, label=f"{label}.attention_mask")
    if not ids_rows:
        raise TokenizerContractError("EMPTY_BATCH", f"Empty batch for {label}")
    if len(ids_rows) != len(mask_rows):
        raise TokenizerContractError(
            "BATCH_ROW_MISMATCH",
            f"{label}: input_ids rows ({len(ids_rows)}) != attention_mask rows ({len(mask_rows)})",
        )
    for i, (id_row, m_row) in enumerate(zip(ids_rows, mask_rows)):
        if len(id_row) != len(m_row) or not id_row:
            raise TokenizerContractError("BATCH_SHAPE_MISMATCH", f"{label}[{i}]: invalid row shape")
        if vocab_size is not None:
            assert_valid_token_ids(id_row, vocab_size=vocab_size, label=f"{label}[{i}]")
        first_active = -1
        for pos, mv in enumerate(m_row):
            if mv not in (0, 1):
                raise TokenizerContractError("INVALID_MASK_VAL", f"{label}[{i}][{pos}]: mask must be 0/1, got {mv}")
            if mv != 0:
                first_active = pos
                break
        if first_active < 0:
            raise TokenizerContractError("ALL_MASKED_ROW", f"{label}[{i}]: all tokens are masked")
        if id_row[first_active] != bos_val:
            raise TokenizerContractError(
                "BATCH_BOS_VIOLATION",
                f"{label}[{i}, {first_active}]: expected BOS={bos_val}, got {id_row[first_active]}",
            )


def slice_wt2_windows_with_bos(
    raw_ids: Sequence[int],
    *,
    n_chunks: int,
    seq_len: int,
    seed: int,
    bos_id: int = 2,
    vocab_size: int | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Deterministically slice disjoint windows and prepend BOS=2 to every chunk."""
    if seq_len < 2:
        raise TokenizerContractError("BAD_SEQ_LEN", f"seq_len must be >= 2, got {seq_len}")
    if n_chunks <= 0:
        raise TokenizerContractError("BAD_N_CHUNKS", f"n_chunks must be >= 1, got {n_chunks}")
    clean_raw = [_as_strict_int(t, label="raw_ids") for t in raw_ids]
    if vocab_size is not None:
        assert_valid_token_ids(clean_raw, vocab_size=vocab_size, label="raw_ids")
    windows = [clean_raw[s : s + seq_len] for s in range(0, len(clean_raw) - seq_len + 1, seq_len)]
    if len(windows) < n_chunks:
        raise TokenizerContractError(
            "INSUFFICIENT_WINDOWS",
            f"Insufficient windows ({len(windows)} < {n_chunks}) for seq_len={seq_len}",
        )
    idxs = list(range(len(windows)))
    rng = random.Random(int(seed))
    rng.shuffle(idxs)
    picked = [windows[i] for i in idxs[:n_chunks]]
    bos_chunks: list[list[int]] = []
    for c_i, win in enumerate(picked):
        chunk = [int(bos_id), *win[: seq_len - 1]]
        assert_sequence_has_bos(chunk, bos_id=bos_id, vocab_size=vocab_size, label=f"wt2_chunk_{c_i}")
        bos_chunks.append(chunk)
    return bos_chunks, list(picked[0])


def verify_prompt_completion_prefix(
    tok: Any,
    prompt: str,
    completion: str,
    *,
    contract: TokenizerContract = GEMMA4_E2B_CONTRACT,
) -> tuple[list[int], list[int]]:
    """Verify prompt + completion shares exact token prefix with guarded prompt."""
    pids = encode_with_bos_guard(tok, prompt, contract=contract, label="prompt")
    fids = encode_with_bos_guard(tok, prompt + completion, contract=contract, label="prompt_completion")
    if fids[: len(pids)] != pids:
        raise TokenizerContractError(
            "BPE_PREFIX_MISMATCH",
            f"Tokenization of prompt+completion diverged at prompt prefix boundary (len={len(pids)})",
        )
    return pids, fids


def check_chat_template_parity(
    *,
    template_a: str | None = None,
    template_b: str | None = None,
    tok_a: Any | None = None,
    tok_b: Any | None = None,
    messages: Sequence[Mapping[str, str]] | None = None,
    required_markers: Sequence[str] = (),
    bos_token: str | None = None,
    bos_token_id: int | None = None,
) -> dict[str, Any]:
    """Check chat template string/SHA-256 parity, marker presence, and rendered prompt parity."""
    result: dict[str, Any] = {}
    if template_a is not None and template_b is not None:
        norm_a = template_a.replace("\r\n", "\n")
        norm_b = template_b.replace("\r\n", "\n")
        if "\r" in template_a or "\r" in template_b:
            raise ChatTemplateParityError("TEMPLATE_CRLF", "CRLF forbidden inside chat templates")
        sha_a = sha256_text(norm_a)
        sha_b = sha256_text(norm_b)
        if sha_a != sha_b:
            raise ChatTemplateParityError(
                "CHAT_TEMPLATE_SHA_MISMATCH",
                f"Chat template mismatch: {sha_a[:12]} != {sha_b[:12]}",
            )
        for marker in required_markers:
            if marker not in norm_a:
                raise ChatTemplateParityError(
                    "MISSING_TEMPLATE_MARKER",
                    f"Required marker {marker!r} missing from chat template",
                )
        result["template_sha256"] = sha_a

    if tok_a is not None and messages is not None:
        if not hasattr(tok_a, "apply_chat_template"):
            raise ChatTemplateParityError("NO_CHAT_TEMPLATE_METHOD", "tok_a lacks apply_chat_template()")
        rendered_a = tok_a.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
        if not isinstance(rendered_a, str) or not rendered_a:
            raise ChatTemplateParityError("EMPTY_RENDERED_CHAT", "Rendered chat template is empty")
        for marker in required_markers:
            if marker not in rendered_a:
                raise ChatTemplateParityError(
                    "MISSING_RENDERED_MARKER",
                    f"Rendered chat output missing required marker {marker!r}",
                )
        if bos_token is not None and not rendered_a.startswith(bos_token):
            raise ChatTemplateParityError(
                "RENDERED_MISSING_BOS_STR",
                f"Rendered chat prompt does not start with {bos_token!r}",
            )
        if tok_b is not None:
            if not hasattr(tok_b, "apply_chat_template"):
                raise ChatTemplateParityError("NO_CHAT_TEMPLATE_METHOD", "tok_b lacks apply_chat_template()")
            rendered_b = tok_b.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True)
            if rendered_a != rendered_b:
                raise ChatTemplateParityError(
                    "CHAT_RENDER_PARITY_MISMATCH",
                    f"Rendered chat prompts differ: sha({sha256_text(rendered_a)[:12]}) != sha({sha256_text(rendered_b)[:12]})",
                )
        if bos_token_id is not None:
            ids_a = tok_a.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True)
            assert_sequence_has_bos(ids_a, bos_id=bos_token_id, label="chat_template.tok_a")
            if tok_b is not None:
                ids_b = tok_b.apply_chat_template(list(messages), tokenize=True, add_generation_prompt=True)
                if list(ids_a) != list(ids_b):
                    raise ChatTemplateParityError("CHAT_TOKEN_PARITY_MISMATCH", "Tokenized chat outputs differ")
        result["rendered_sha256"] = sha256_text(rendered_a)

    if not result:
        raise ChatTemplateParityError("NO_PARITY_INPUTS", "Provide template_a+template_b and/or tok_a+messages")
    result["status"] = "PASS"
    return result


def _extract_added_tokens(tok_cfg: dict[str, Any], tok_json: dict[str, Any] | None) -> dict[int, str]:
    """Extract {token_id: content} from tokenizer_config.json and tokenizer.json."""
    mapping: dict[int, str] = {}
    dec = tok_cfg.get("added_tokens_decoder")
    if isinstance(dec, dict):
        for k_str, entry in dec.items():
            if isinstance(entry, dict) and "content" in entry:
                try:
                    tid = int(k_str)
                except ValueError as exc:
                    raise ChatTemplateParityError("BAD_ADDED_TOKEN_ID", f"Non-integer token key {k_str!r}") from exc
                mapping[tid] = str(entry["content"])
    if tok_json is not None and isinstance(tok_json.get("added_tokens"), list):
        for entry in tok_json["added_tokens"]:
            if isinstance(entry, dict) and "id" in entry and "content" in entry:
                tid = _as_strict_int(entry["id"], label="added_tokens[].id")
                content = str(entry["content"])
                if tid in mapping and mapping[tid] != content:
                    raise ChatTemplateParityError(
                        "ADDED_TOKEN_DRIFT",
                        f"Token ID {tid} mismatch between tokenizer_config ({mapping[tid]!r}) and tokenizer.json ({content!r})",
                    )
                mapping[tid] = content
    return mapping


def _check_special_token_entry(
    tok_cfg: dict[str, Any],
    added: dict[int, str],
    field: str,
    expected_str: str | None,
    expected_id: int | None,
) -> None:
    if expected_str is None or expected_id is None:
        return
    raw_val = tok_cfg.get(field)
    if isinstance(raw_val, dict):
        actual_str = raw_val.get("content")
    else:
        actual_str = raw_val
    if actual_str is not None and actual_str != expected_str:
        raise ChatTemplateParityError(
            "CONFIG_SPECIAL_TOKEN_MISMATCH",
            f"tokenizer_config.json[{field!r}]={actual_str!r} != {expected_str!r}",
        )
    if expected_id in added and added[expected_id] != expected_str:
        raise ChatTemplateParityError(
            "ADDED_TOKEN_STR_MISMATCH",
            f"ID {expected_id} maps to {added[expected_id]!r} instead of {expected_str!r}",
        )


def verify_tokenizer_dir(
    model_dir: Path,
    *,
    contract: TokenizerContract = GEMMA4_E2B_CONTRACT,
    require_chat_template: bool = False,
    expected_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify an on-disk tokenizer directory against a strict contract (pure stdlib, no symlinks)."""
    if not model_dir.is_dir():
        raise TokenizerContractError("MISSING_DIR", f"Model directory not found: {model_dir.name}")

    tok_cfg_p = model_dir / "tokenizer_config.json"
    tok_cfg = read_strict_json(tok_cfg_p) if tok_cfg_p.is_file() else {}
    tok_json_p = model_dir / "tokenizer.json"
    tok_json = read_strict_json(tok_json_p) if tok_json_p.is_file() else None
    gen_cfg_p = model_dir / "generation_config.json"
    gen_cfg = read_strict_json(gen_cfg_p) if gen_cfg_p.is_file() else None
    cfg_p = model_dir / "config.json"
    cfg = read_strict_json(cfg_p) if cfg_p.is_file() else None

    if expected_sha256:
        for fname, exp_hex in expected_sha256.items():
            fp = model_dir / fname
            actual_hex = sha256_text(read_strict_utf8_lf(fp))
            if actual_hex != exp_hex.lower():
                raise TokenizerContractError(
                    "ARTIFACT_SHA256_MISMATCH",
                    f"{fname}: sha256 {actual_hex} != expected {exp_hex.lower()}",
                )

    text_cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    if isinstance(text_cfg, dict):
        if "vocab_size" in text_cfg:
            vsz = _as_strict_int(text_cfg["vocab_size"], label="config.vocab_size")
            if vsz != contract.vocab_size:
                raise TokenizerContractError("CONFIG_VOCAB_MISMATCH", f"config.vocab_size={vsz} != {contract.vocab_size}")
        if contract.require_bos and "bos_token_id" in text_cfg:
            cbos = _as_strict_int(text_cfg["bos_token_id"], label="config.bos_token_id")
            if cbos != contract.bos_token_id:
                raise TokenizerContractError("CONFIG_BOS_MISMATCH", f"config.bos_token_id={cbos} != {contract.bos_token_id}")
        if "eos_token_id" in text_cfg:
            ceos = _normalize_eos_ids(text_cfg["eos_token_id"])
            if not set(ceos).issubset(set(contract.eos_token_ids)):
                raise TokenizerContractError("CONFIG_EOS_MISMATCH", f"config.eos_token_id={ceos} not in {contract.eos_token_ids}")

    if isinstance(gen_cfg, dict):
        if contract.require_bos and "bos_token_id" in gen_cfg:
            gbos = _as_strict_int(gen_cfg["bos_token_id"], label="generation_config.bos_token_id")
            if gbos != contract.bos_token_id:
                raise TokenizerContractError("GEN_BOS_MISMATCH", f"generation_config.bos_token_id={gbos} != {contract.bos_token_id}")
        if "eos_token_id" in gen_cfg:
            geos = _normalize_eos_ids(gen_cfg["eos_token_id"])
            if not set(geos).issubset(set(contract.eos_token_ids)):
                raise TokenizerContractError("GEN_EOS_MISMATCH", f"generation_config.eos_token_id={geos} not in {contract.eos_token_ids}")

    if tok_json is not None and isinstance(tok_json.get("model"), dict):
        vocab_map = tok_json["model"].get("vocab")
        if isinstance(vocab_map, dict) and len(vocab_map) != contract.vocab_size:
            # Allow added tokens supplementing base vocab when explicit vocab_size matches total
            added_list = tok_json.get("added_tokens")
            total_tok = len(vocab_map) + (len(added_list) if isinstance(added_list, list) else 0)
            if total_tok < contract.vocab_size:
                raise TokenizerContractError(
                    "TOKENIZER_JSON_VOCAB",
                    f"tokenizer.json vocab entries ({len(vocab_map)}/{total_tok}) < contract {contract.vocab_size}",
                )

    added = _extract_added_tokens(tok_cfg, tok_json)
    _check_special_token_entry(tok_cfg, added, "bos_token", contract.bos_token, contract.bos_token_id)
    _check_special_token_entry(tok_cfg, added, "eos_token", contract.eos_token, contract.eos_token_ids[0])
    _check_special_token_entry(tok_cfg, added, "pad_token", contract.pad_token, contract.pad_token_id)

    jinja_p = model_dir / "chat_template.jinja"
    jinja_txt = read_strict_utf8_lf(jinja_p) if jinja_p.is_file() else None
    cfg_tpl = tok_cfg.get("chat_template") if isinstance(tok_cfg, dict) else None
    if isinstance(cfg_tpl, list) and cfg_tpl and isinstance(cfg_tpl[0], dict):
        cfg_tpl = cfg_tpl[0].get("template")
    if cfg_tpl is not None and not isinstance(cfg_tpl, str):
        raise ChatTemplateParityError("BAD_CHAT_TEMPLATE", "tokenizer_config.json chat_template must be string")

    tpl_sha: str | None = None
    if cfg_tpl is not None and jinja_txt is not None:
        parity = check_chat_template_parity(
            template_a=cfg_tpl,
            template_b=jinja_txt,
            required_markers=contract.required_chat_markers,
        )
        tpl_sha = str(parity["template_sha256"])
    elif cfg_tpl is not None or jinja_txt is not None:
        only_tpl = cfg_tpl if cfg_tpl is not None else str(jinja_txt)
        parity = check_chat_template_parity(
            template_a=only_tpl,
            template_b=only_tpl,
            required_markers=contract.required_chat_markers,
        )
        tpl_sha = str(parity["template_sha256"])
    elif require_chat_template:
        raise ChatTemplateParityError("MISSING_CHAT_TEMPLATE", "No chat_template found in directory")

    return {
        "contract": contract.name,
        "vocab_size": contract.vocab_size,
        "bos_token_id": contract.bos_token_id,
        "eos_token_ids": list(contract.eos_token_ids),
        "pad_token_id": contract.pad_token_id,
        "require_bos": contract.require_bos,
        "added_tokens_checked": len(added),
        "chat_template_sha256": tpl_sha,
        "status": "PASS",
    }
