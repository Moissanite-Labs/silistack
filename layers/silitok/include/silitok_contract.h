/* SPDX-License-Identifier: Apache-2.0
 * silitok_contract.h - C11/C++20 Header-Only Tokenizer Contract, BOS Guard,
 *                      262K CPU-PLE Double-Buffered DMA Layout & Token-Weighted NLL.
 *
 * Pure standard C11 / C++20 (<math.h>, <stddef.h>, <stdint.h>, <string.h>).
 * Zero heap allocation, zero third-party anchors, fail-closed error codes.
 */

#ifndef SILITOK_CONTRACT_H
#define SILITOK_CONTRACT_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------- */
/* 1. Canonical Architectural Constants (262K Gemma-4 & Sibling Families)    */
/* ------------------------------------------------------------------------- */

#define SILITOK_GEMMA4_VOCAB_SIZE       262144u
#define SILITOK_GEMMA4_BOS_TOKEN_ID     2
#define SILITOK_GEMMA4_EOS_TOKEN_ID_0   1
#define SILITOK_GEMMA4_EOS_TOKEN_ID_1   106
#define SILITOK_GEMMA4_PAD_TOKEN_ID     0

#define SILITOK_PLE_NUM_LAYERS          35u
#define SILITOK_PLE_DIM                 256u
#define SILITOK_PLE_ROW_ELEMS           (SILITOK_PLE_NUM_LAYERS * SILITOK_PLE_DIM) /* 8960 */
#define SILITOK_PLE_BYTES_PER_TOK       (SILITOK_PLE_ROW_ELEMS * 2u)               /* 17920 B */
#define SILITOK_PLE_MAX_BATCH           16u
#define SILITOK_PLE_DMA_ALIGN           256u
#define SILITOK_PLE_TABLE_BYTES         4697620480ULL /* 262144 * 8960 * 2 B = 4.375 GiB */
#define SILITOK_PLE_BANK_BYTES          286720ULL     /* 16 * 17920 B (256-B aligned) */
#define SILITOK_PLE_TOTAL_STAGE_BYTES   573440ULL     /* 2 * 16 * 17920 B ping-pong */
#define SILITOK_PLE_DEFAULT_SCALE       16.0f         /* sqrt(256.0f) */

#define SILITOK_MAX_EOS_IDS             4u

typedef enum SilitokStatus {
    SILITOK_OK = 0,
    SILITOK_ERR_NULL_PTR = -101,
    SILITOK_ERR_EMPTY_TOKENS = -102,
    SILITOK_ERR_MISSING_BOS = -103,
    SILITOK_ERR_INVALID_EOS = -104,
    SILITOK_ERR_INVALID_PAD = -105,
    SILITOK_ERR_TOKEN_OOB = -106,
    SILITOK_ERR_BAD_PLE_DIMS = -107,
    SILITOK_ERR_BAD_DMA_SLOT = -108,
    SILITOK_ERR_BAD_NLL_VALUE = -109,
    SILITOK_ERR_ZERO_TOKENS_NLL = -110
} SilitokStatus;

typedef struct SilitokTokenizerContract {
    uint32_t vocab_size;
    int32_t  bos_token_id;                         /* -1 if optional */
    int32_t  eos_token_ids[SILITOK_MAX_EOS_IDS];
    uint32_t num_eos_ids;
    int32_t  pad_token_id;
    uint8_t  require_bos;                          /* 1 = fail closed if tokens[0] != bos */
    uint8_t  enforce_bos_matches_metadata;         /* 1 = require bos_token_id >= 0 */
    uint8_t  reserved[2];
} SilitokTokenizerContract;

typedef struct SilitokPleLayout {
    uint32_t vocab_size;
    uint32_t num_layers;
    uint32_t ple_dim;
    uint32_t max_batch;
    uint32_t elem_bytes;
    uint32_t align_bytes;
    uint32_t row_elems;
    uint32_t bytes_per_token;
    uint64_t table_bytes;
    uint64_t bank_bytes;
    uint64_t total_stage_bytes;
    uint64_t bank_offsets[2];
    float    embed_scale;
} SilitokPleLayout;

typedef struct SilitokPleDmaReceipt {
    uint32_t bank_idx;
    uint32_t batch_size;
    uint64_t step_idx;
    uint64_t stage_offset_bytes;
    uint64_t transfer_bytes;
} SilitokPleDmaReceipt;

typedef struct SilitokNllAccum {
    double   sum;
    double   comp;   /* Neumaier compensation */
    uint64_t total_tokens;
    uint64_t example_count;
} SilitokNllAccum;

/* ------------------------------------------------------------------------- */
/* 2. Built-in Preset Tokenizer Contracts                                    */
/* ------------------------------------------------------------------------- */

static inline SilitokTokenizerContract silitok_gemma4_contract(void) {
    SilitokTokenizerContract c;
    memset(&c, 0, sizeof(c));
    c.vocab_size = SILITOK_GEMMA4_VOCAB_SIZE;
    c.bos_token_id = SILITOK_GEMMA4_BOS_TOKEN_ID;
    c.eos_token_ids[0] = SILITOK_GEMMA4_EOS_TOKEN_ID_0;
    c.eos_token_ids[1] = SILITOK_GEMMA4_EOS_TOKEN_ID_1;
    c.num_eos_ids = 2u;
    c.pad_token_id = SILITOK_GEMMA4_PAD_TOKEN_ID;
    c.require_bos = 1u;
    c.enforce_bos_matches_metadata = 1u;
    return c;
}

static inline SilitokTokenizerContract silitok_qwen25_contract(void) {
    SilitokTokenizerContract c;
    memset(&c, 0, sizeof(c));
    c.vocab_size = 151936u;
    c.bos_token_id = -1;
    c.eos_token_ids[0] = 151645;
    c.eos_token_ids[1] = 151643;
    c.num_eos_ids = 2u;
    c.pad_token_id = 151643;
    c.require_bos = 0u;
    c.enforce_bos_matches_metadata = 0u;
    return c;
}

static inline SilitokTokenizerContract silitok_inkling2_contract(void) {
    SilitokTokenizerContract c;
    memset(&c, 0, sizeof(c));
    c.vocab_size = 200058u;
    c.bos_token_id = -1;
    c.eos_token_ids[0] = 200006;
    c.num_eos_ids = 1u;
    c.pad_token_id = 200006;
    c.require_bos = 0u;
    c.enforce_bos_matches_metadata = 0u;
    return c;
}

/* ------------------------------------------------------------------------- */
/* 3. Fail-Closed Contract & BOS Guard Validation                            */
/* ------------------------------------------------------------------------- */

static inline SilitokStatus silitok_validate_contract(const SilitokTokenizerContract* c) {
    uint32_t i;
    if (c == NULL) return SILITOK_ERR_NULL_PTR;
    if (c->vocab_size == 0u) return SILITOK_ERR_TOKEN_OOB;
    if (c->num_eos_ids == 0u || c->num_eos_ids > SILITOK_MAX_EOS_IDS) {
        return SILITOK_ERR_INVALID_EOS;
    }
    for (i = 0u; i < c->num_eos_ids; ++i) {
        if (c->eos_token_ids[i] < 0 || (uint32_t)c->eos_token_ids[i] >= c->vocab_size) {
            return SILITOK_ERR_INVALID_EOS;
        }
    }
    if (c->pad_token_id < 0 || (uint32_t)c->pad_token_id >= c->vocab_size) {
        return SILITOK_ERR_INVALID_PAD;
    }
    if (c->require_bos != 0u || c->enforce_bos_matches_metadata != 0u) {
        if (c->bos_token_id < 0 || (uint32_t)c->bos_token_id >= c->vocab_size) {
            return SILITOK_ERR_MISSING_BOS;
        }
    }
    return SILITOK_OK;
}

static inline SilitokStatus silitok_validate_sequence(
    const SilitokTokenizerContract* c,
    const uint32_t* tokens,
    size_t n_tokens
) {
    size_t i;
    SilitokStatus st = silitok_validate_contract(c);
    if (st != SILITOK_OK) return st;
    if (tokens == NULL) return SILITOK_ERR_NULL_PTR;
    if (n_tokens == 0u) return SILITOK_ERR_EMPTY_TOKENS;
    if (c->require_bos != 0u && tokens[0] != (uint32_t)c->bos_token_id) {
        return SILITOK_ERR_MISSING_BOS;
    }
    for (i = 0u; i < n_tokens; ++i) {
        if (tokens[i] >= c->vocab_size) {
            return SILITOK_ERR_TOKEN_OOB;
        }
    }
    return SILITOK_OK;
}

/* ------------------------------------------------------------------------- */
/* 4. 262K CPU-PLE Double-Buffered Ping-Pong DMA Layout & Gather             */
/* ------------------------------------------------------------------------- */

static inline uint64_t silitok_align_up_u64(uint64_t n, uint64_t align) {
    return (n + (align - 1ULL)) & ~(align - 1ULL);
}

static inline SilitokStatus silitok_compute_ple_layout(
    uint32_t vocab_size,
    uint32_t num_layers,
    uint32_t ple_dim,
    uint32_t max_batch,
    uint32_t elem_bytes,
    uint32_t align_bytes,
    SilitokPleLayout* out_layout
) {
    uint64_t row_elems_u64;
    uint64_t per_tok_u64;
    uint64_t raw_bank_u64;
    if (out_layout == NULL) return SILITOK_ERR_NULL_PTR;
    if (vocab_size == 0u || num_layers == 0u || ple_dim == 0u || max_batch == 0u ||
        (elem_bytes != 2u && elem_bytes != 4u) || align_bytes == 0u ||
        (align_bytes & (align_bytes - 1u)) != 0u) {
        return SILITOK_ERR_BAD_PLE_DIMS;
    }
    row_elems_u64 = (uint64_t)num_layers * (uint64_t)ple_dim;
    per_tok_u64 = row_elems_u64 * (uint64_t)elem_bytes;
    if (row_elems_u64 > 0xFFFFFFFFULL || per_tok_u64 > 0xFFFFFFFFULL) {
        return SILITOK_ERR_BAD_PLE_DIMS;
    }
    raw_bank_u64 = (uint64_t)max_batch * per_tok_u64;
    out_layout->vocab_size = vocab_size;
    out_layout->num_layers = num_layers;
    out_layout->ple_dim = ple_dim;
    out_layout->max_batch = max_batch;
    out_layout->elem_bytes = elem_bytes;
    out_layout->align_bytes = align_bytes;
    out_layout->row_elems = (uint32_t)row_elems_u64;
    out_layout->bytes_per_token = (uint32_t)per_tok_u64;
    out_layout->table_bytes = (uint64_t)vocab_size * per_tok_u64;
    out_layout->bank_bytes = silitok_align_up_u64(raw_bank_u64, (uint64_t)align_bytes);
    out_layout->total_stage_bytes = out_layout->bank_bytes * 2ULL;
    out_layout->bank_offsets[0] = 0ULL;
    out_layout->bank_offsets[1] = out_layout->bank_bytes;
    out_layout->embed_scale = sqrtf((float)ple_dim);
    return SILITOK_OK;
}

static inline float silitok_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint16_t silitok_f32_to_bf16(float val) {
    uint32_t u = 0u;
    uint32_t lsb;
    uint32_t rounding_bias;
    memcpy(&u, &val, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    lsb = (u >> 16) & 1u;
    rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((u + rounding_bias) >> 16);
}

static inline SilitokStatus silitok_ple_gather_bf16_bank(
    const SilitokPleLayout* layout,
    const uint16_t* table_bf16,
    const uint32_t* token_ids,
    uint32_t batch_size,
    uint64_t step_idx,
    int32_t pad_token_id,
    uint16_t* stage_ping_pong_bf16,
    SilitokPleDmaReceipt* out_receipt
) {
    uint32_t b;
    uint32_t bank_idx;
    uint16_t* dst_bank;
    if (layout == NULL || table_bf16 == NULL || token_ids == NULL || stage_ping_pong_bf16 == NULL) {
        return SILITOK_ERR_NULL_PTR;
    }
    if (layout->elem_bytes != 2u) return SILITOK_ERR_BAD_PLE_DIMS;
    if (batch_size == 0u || batch_size > layout->max_batch) return SILITOK_ERR_BAD_DMA_SLOT;

    bank_idx = (uint32_t)(step_idx & 1ULL);
    dst_bank = stage_ping_pong_bf16 + (layout->bank_offsets[bank_idx] / 2ULL);

    for (b = 0u; b < batch_size; ++b) {
        uint32_t tid = token_ids[b];
        uint16_t* dst_row = dst_bank + (size_t)b * (size_t)layout->row_elems;
        if (tid >= layout->vocab_size) return SILITOK_ERR_TOKEN_OOB;
        if (pad_token_id >= 0 && tid == (uint32_t)pad_token_id) {
            memset(dst_row, 0, (size_t)layout->bytes_per_token);
        } else {
            const uint16_t* src_row = table_bf16 + (size_t)tid * (size_t)layout->row_elems;
            memcpy(dst_row, src_row, (size_t)layout->bytes_per_token);
        }
    }

    if (out_receipt != NULL) {
        out_receipt->bank_idx = bank_idx;
        out_receipt->batch_size = batch_size;
        out_receipt->step_idx = step_idx;
        out_receipt->stage_offset_bytes = layout->bank_offsets[bank_idx];
        out_receipt->transfer_bytes = (uint64_t)batch_size * (uint64_t)layout->bytes_per_token;
    }
    return SILITOK_OK;
}

static inline SilitokStatus silitok_ple_unpack_layer_f32(
    const SilitokPleLayout* layout,
    const uint16_t* stage_ping_pong_bf16,
    uint32_t bank_idx,
    uint32_t batch_size,
    uint32_t layer_idx,
    float* out_f32
) {
    uint32_t b;
    uint32_t j;
    const uint16_t* src_bank;
    if (layout == NULL || stage_ping_pong_bf16 == NULL || out_f32 == NULL) {
        return SILITOK_ERR_NULL_PTR;
    }
    if (bank_idx > 1u || batch_size == 0u || batch_size > layout->max_batch ||
        layer_idx >= layout->num_layers) {
        return SILITOK_ERR_BAD_DMA_SLOT;
    }
    src_bank = stage_ping_pong_bf16 + (layout->bank_offsets[bank_idx] / 2ULL);
    for (b = 0u; b < batch_size; ++b) {
        const uint16_t* src = src_bank + (size_t)b * (size_t)layout->row_elems +
                              (size_t)layer_idx * (size_t)layout->ple_dim;
        float* dst = out_f32 + (size_t)b * (size_t)layout->ple_dim;
        for (j = 0u; j < layout->ple_dim; ++j) {
            dst[j] = silitok_bf16_to_f32(src[j]) * layout->embed_scale;
        }
    }
    return SILITOK_OK;
}

/* ------------------------------------------------------------------------- */
/* 5. Exact Token-Weighted NLL / Perplexity Accumulator                      */
/* ------------------------------------------------------------------------- */

static inline void silitok_nll_init(SilitokNllAccum* acc) {
    if (acc != NULL) {
        acc->sum = 0.0;
        acc->comp = 0.0;
        acc->total_tokens = 0ULL;
        acc->example_count = 0ULL;
    }
}

static inline SilitokStatus silitok_nll_add(
    SilitokNllAccum* acc,
    const double* token_nlls,
    const uint8_t* mask,
    size_t len
) {
    size_t i;
    uint64_t active = 0ULL;
    if (acc == NULL || token_nlls == NULL) return SILITOK_ERR_NULL_PTR;
    for (i = 0u; i < len; ++i) {
        uint8_t m = (mask != NULL) ? (mask[i] != 0u ? 1u : 0u) : 1u;
        if (m != 0u) {
            double x = token_nlls[i];
            double t;
            if (!isfinite(x) || x < 0.0) return SILITOK_ERR_BAD_NLL_VALUE;
            t = acc->sum + x;
            if (fabs(acc->sum) >= fabs(x)) {
                acc->comp += (acc->sum - t) + x;
            } else {
                acc->comp += (x - t) + acc->sum;
            }
            acc->sum = t;
            ++active;
        }
    }
    if (active > 0ULL) {
        acc->total_tokens += active;
        acc->example_count += 1ULL;
    }
    return SILITOK_OK;
}

static inline SilitokStatus silitok_nll_mean(const SilitokNllAccum* acc, double* out_nll, double* out_ppl) {
    double total;
    double mean;
    if (acc == NULL || out_nll == NULL) return SILITOK_ERR_NULL_PTR;
    if (acc->total_tokens == 0ULL) return SILITOK_ERR_ZERO_TOKENS_NLL;
    total = acc->sum + acc->comp;
    mean = total / (double)acc->total_tokens;
    *out_nll = mean;
    if (out_ppl != NULL) {
        *out_ppl = exp(mean < 709.0 ? mean : 709.0);
    }
    return SILITOK_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* SILITOK_CONTRACT_H */
