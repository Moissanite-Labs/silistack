/* SPDX-License-Identifier: Apache-2.0 */
#include "silitok_contract.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint32_t f32_to_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

int main(void) {
    int fails = 0;
    const SilitokTokenizerContract gemma4 = silitok_gemma4_contract();
    const SilitokTokenizerContract qwen25 = silitok_qwen25_contract();
    const SilitokTokenizerContract inkling2 = silitok_inkling2_contract();

    if (silitok_validate_contract(&gemma4) != SILITOK_OK) ++fails;
    if (silitok_validate_contract(&qwen25) != SILITOK_OK) ++fails;
    if (silitok_validate_contract(&inkling2) != SILITOK_OK) ++fails;

    const uint32_t good_seq[3] = {2u, 31u, 106u};
    const uint32_t missing_bos[3] = {31u, 42u, 106u};
    const uint32_t oob_seq[3] = {2u, 262144u, 106u};

    if (silitok_validate_sequence(&gemma4, good_seq, 3u) != SILITOK_OK) ++fails;
    if (silitok_validate_sequence(&gemma4, missing_bos, 3u) != SILITOK_ERR_MISSING_BOS) ++fails;
    if (silitok_validate_sequence(&gemma4, oob_seq, 3u) != SILITOK_ERR_TOKEN_OOB) ++fails;
    if (silitok_validate_sequence(&gemma4, good_seq, 0u) != SILITOK_ERR_EMPTY_TOKENS) ++fails;
    if (silitok_validate_sequence(&gemma4, NULL, 3u) != SILITOK_ERR_NULL_PTR) ++fails;

    /* 262K CPU-PLE DMA layout exact invariants */
    SilitokPleLayout ple262k;
    if (silitok_compute_ple_layout(
            SILITOK_GEMMA4_VOCAB_SIZE,
            SILITOK_PLE_NUM_LAYERS,
            SILITOK_PLE_DIM,
            SILITOK_PLE_MAX_BATCH,
            2u,
            SILITOK_PLE_DMA_ALIGN,
            &ple262k) != SILITOK_OK) {
        ++fails;
    }
    if (ple262k.bytes_per_token != SILITOK_PLE_BYTES_PER_TOK) ++fails;
    if (ple262k.table_bytes != SILITOK_PLE_TABLE_BYTES) ++fails;
    if (ple262k.bank_bytes != SILITOK_PLE_BANK_BYTES) ++fails;
    if (ple262k.total_stage_bytes != SILITOK_PLE_TOTAL_STAGE_BYTES) ++fails;
    if (fabsf(ple262k.embed_scale - SILITOK_PLE_DEFAULT_SCALE) > 1.0e-6f) ++fails;

    /* Compact ping-pong double-buffered gather + layer unpack check */
    SilitokPleLayout compact;
    if (silitok_compute_ple_layout(16u, 4u, 8u, 2u, 2u, 256u, &compact) != SILITOK_OK) ++fails;
    uint16_t* tbl = (uint16_t*)calloc((size_t)(compact.table_bytes / 2ULL), sizeof(uint16_t));
    uint16_t* stage = (uint16_t*)calloc((size_t)(compact.total_stage_bytes / 2ULL), sizeof(uint16_t));
    float out_f32[16];
    if (tbl == NULL || stage == NULL) return 2;

    for (uint32_t i = 0u; i < compact.row_elems; ++i) {
        tbl[2u * compact.row_elems + i] = silitok_f32_to_bf16(0.5f + 0.25f * (float)(i & 7u));
        tbl[5u * compact.row_elems + i] = silitok_f32_to_bf16(-1.0f + 0.125f * (float)(i & 7u));
    }

    const uint32_t b0[2] = {0u, 2u};
    const uint32_t b1[2] = {5u, 2u};
    SilitokPleDmaReceipt rec0, rec1;
    if (silitok_ple_gather_bf16_bank(&compact, tbl, b0, 2u, 0ULL, 0, stage, &rec0) != SILITOK_OK) ++fails;
    if (silitok_ple_gather_bf16_bank(&compact, tbl, b1, 2u, 1ULL, 0, stage, &rec1) != SILITOK_OK) ++fails;
    if (rec0.bank_idx != 0u || rec1.bank_idx != 1u) ++fails;

    if (silitok_ple_unpack_layer_f32(&compact, stage, 0u, 2u, 1u, out_f32) != SILITOK_OK) ++fails;
    /* Token 0 is pad -> zeroed; token 2 row has expected values * sqrt(8) */
    for (uint32_t j = 0u; j < 8u; ++j) {
        if (out_f32[j] != 0.0f) ++fails;
        const float expected = silitok_bf16_to_f32(tbl[2u * compact.row_elems + 8u + j]) * compact.embed_scale;
        if (f32_to_bits(out_f32[8u + j]) != f32_to_bits(expected)) ++fails;
    }

    /* Token-weighted NLL accumulator check */
    SilitokNllAccum acc;
    silitok_nll_init(&acc);
    const double s1[2] = {1.0, 1.0};
    const double s2[6] = {3.0, 3.0, 3.0, 3.0, 3.0, 3.0};
    if (silitok_nll_add(&acc, s1, NULL, 2u) != SILITOK_OK) ++fails;
    if (silitok_nll_add(&acc, s2, NULL, 6u) != SILITOK_OK) ++fails;
    double mean_nll = 0.0, ppl = 0.0;
    if (silitok_nll_mean(&acc, &mean_nll, &ppl) != SILITOK_OK) ++fails;
    if (fabs(mean_nll - 2.5) > 1.0e-12 || fabs(ppl - exp(2.5)) > 1.0e-10) ++fails;

    free(tbl);
    free(stage);
    printf("{\"target\":\"silitok_c_test\",\"fails\":%d,\"ple_table_bytes\":%llu,\"nll\":%.6f}\n",
           fails, (unsigned long long)ple262k.table_bytes, mean_nll);
    return fails == 0 ? 0 : 1;
}
