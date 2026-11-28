# SiliTok (`Moissanite-Labs/silitok`)

**Fail-Closed Tokenizer Contracts, BOS Prefix Enforcement, Token-Weighted NLL Verification, and `262K` CPU-PLE Async Double-Buffered DMA.**

`silitok` is a pure-Python standard-library + C11/C++20 header-compatible subsystem that isolates every tokenization, special-token, chat-template, NLL aggregation, and host-resident Per-Layer Embedding (PLE) invariant from downstream quantization, kernel, and training layers.

---

## Why `silitok` Exists

Silent tokenizer and evaluation contract bugs can mask themselves as quantization or model regressions:

1. **Silent Missing-BOS Collapse (`Gemma4Tokenizer`):** Upstream encoding paths may emit token IDs without prepending `bos_token_id = 2` (`ids[0] != 2`), causing a **~`6.5` nat perplexity collapse** on WikiText-2 (`11.10 -> 4.65` nats) and degraded reasoning (`2.38 -> 1.33` nats) even when `add_special_tokens=True` is passed. `silitok` enforces explicit `BOS`/`EOS`/`PAD` contracts and fails closed with `ValueError` (`TokenizerContractError`) on any violation.
2. **Chat-Template & Special-Token Drift:** Divergent `tokenizer_config.json`, `tokenizer.json`, `generation_config.json`, and `chat_template.jinja` files or stripped role markers (`<start_of_turn>`, `<end_of_turn>`) silently corrupt instruction evaluation.
3. **Unweighted Per-Example vs. Token-Weighted NLL Mixing:** Averaging per-sequence mean NLLs across uneven sequence lengths silently mis-weights short sequences against long sequences. `silitok` separates Neumaier-compensated token-weighted aggregation from unweighted per-example diagnostics and rejects mixed summaries fail-closed.
4. **`262K` Vocabulary CPU-PLE Offload Contract:** Large per-layer embedding tables (`262,144 x 35 x 256` BF16 = `4,697,620,480 B` / `4.375 GiB`) stay pinned in host RAM and stream via `17,920 B/tok` double-buffered ping-pong DMA (`2 x 16 x 17,920 B = 573,440 B` staging), keeping VRAM footprint for the PLE table at `0 B`.

---

## Repository Layout

- **`silitok/contracts.py`** — Immutable `TokenizerContract` presets (`gemma4`, `qwen25`, `inkling2`), fail-closed `assert_sequence_has_bos`, `encode_with_bos_guard`, `diagnose_upstream_bos_drop`, `check_batch_bos_invariant`, `slice_wt2_windows_with_bos`, `verify_bos_nll_recovery`, `verify_tokenizer_dir`, and `check_chat_template_parity`.
- **`silitok/nll.py`** — `TokenWeightedNllAccumulator` (Neumaier compensated FP64 summation), `aggregate_token_nll`, `verify_token_weighted_vs_example_mean`, and pure-Python `compute_cross_entropy_from_logits` with optional softcapping (`30.0`).
- **`silitok/cpu_ple.py`** — `PleLayoutSpec` (`GEMMA4_262K_PLE_SPEC`), IEEE-754 RNE `bf16_bits_from_f32` / `f32_from_bf16_bits`, `CpuPleHostTable`, `AsyncDoubleBufferedPleStreamer` (bank hazard detection), and `verify_async_double_buffer_parity`.
- **`silitok/io_utils.py` & `silitok/errors.py`** — `O_NOFOLLOW` regular-file readers, strict JSON parsers (rejecting BOM, CRLF, duplicate keys, and `NaN`/`Infinity`), and `ValueError`-derived typed exceptions.
- **`silitok/cli.py`** — Standalone CLI (`silitok verify`, `silitok check-nll`, `silitok ple-layout`, `silitok selftest`).
- **`include/silitok_contract.h`** — Zero-dependency C11/C++20 compatible header defining identical binary structs, contract validators, `262K` CPU-PLE DMA layout math, BF16 gather/unpack routines, and Neumaier token-weighted NLL accumulators.
- **`tests/`** — C11 (`silitok_c_test.c`), C++20 (`silitok_cpp_test.cpp`), and 3-mode isolated Python verification suite (`test_silitok_cpu.py`).

---

## Quickstart (CPU-Only, Zero Heavy Dependencies)

```bash
# Editable install (pure Python stdlib, zero torch/transformers required)
python3 -m pip install --no-build-isolation --no-deps -e .

# Verify a token sequence or tokenizer directory (works standalone with -I or via `silitok`)
python3 -I -B silitok/cli.py verify --contract gemma4 --tokens 2,31,106 --json
python3 -I -B silitok/cli.py ple-layout
python3 -I -B silitok/cli.py selftest

# Run C11 + C++20 + 3x isolated Python parity suite (-I -B, -I -O -B, -I -B -W error)
make test-3mode
```

```python
from silitok import (
    GEMMA4_E2B_CONTRACT,
    TokenWeightedNllAccumulator,
    assert_sequence_has_bos,
    encode_with_bos_guard,
)

# Fail-closed BOS=2 check (raises ValueError / TokenizerContractError on missing BOS)
assert_sequence_has_bos([2, 31, 42], bos_id=2, vocab_size=262144)

# Guarded encoding repairs upstream Gemma4 tokenizers that drop BOS=2
# ids = encode_with_bos_guard(tokenizer, prompt, contract=GEMMA4_E2B_CONTRACT)

acc = TokenWeightedNllAccumulator()
acc.add_sequence([1.0, 1.0])
acc.add_sequence([3.0, 3.0, 3.0, 3.0, 3.0, 3.0])
report = acc.finalize()
# report.token_weighted_nll == 2.5 (vs unweighted per-example mean == 2.0)
```

---

## License

Licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE).
