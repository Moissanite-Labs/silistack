#include "moe_routing.h"

#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(MOE_DISABLE_AVX512)
#include <immintrin.h>
#define MOE_VECTOR __attribute__((target("avx512f")))
#endif

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 &&
               sizeof(float) == 4, "binary32 required");

int moe_has_avx512f(void) {
#ifdef MOE_VECTOR
    static atomic_int cached = -1;
    int available = atomic_load_explicit(&cached, memory_order_relaxed);
    if (available >= 0) return available;
    available = 0;
    FILE *cpuinfo = fopen("/proc/cpuinfo", "r");
    if (cpuinfo) {
        char line[4096];
        while (fgets(line, sizeof line, cpuinfo)) {
            if (strncmp(line, "flags", 5) == 0) {
                available = strstr(line, " avx512f ") != NULL && __builtin_cpu_supports("avx512f");
                break;
            }
        }
        fclose(cpuinfo);
    }
    atomic_store_explicit(&cached, available, memory_order_relaxed);
    return available;
#else
    return 0;
#endif
}

/* The scalar scan inserts only strict improvements, preserving expert order. */
static int scalar_rows(const float *scores, const float *bias, uint32_t tokens,
                       uint32_t experts, uint32_t k, uint32_t *choice) {
    for (uint32_t t = 0; t < tokens; ++t, scores += experts, choice += k) {
        float best[8];
        for (uint32_t rank = 0; rank < k; ++rank) {
            best[rank] = -INFINITY;
            choice[rank] = UINT32_MAX;
        }
        for (uint32_t e = 0; e < experts; ++e) {
            float v = scores[e] + bias[e];
            if (!isfinite(v)) return MOE_NONFINITE;
            if (v <= best[k-1]) continue;
            uint32_t rank = k-1;
            while (rank && v > best[rank-1]) {
                best[rank] = best[rank-1];
                choice[rank] = choice[rank-1];
                --rank;
            }
            best[rank] = v;
            choice[rank] = e;
        }
    }
    return MOE_OK;
}

#ifdef MOE_VECTOR
/* A register tile holds one shifted row. Reduce its columns first, then
 * reduce horizontally. Invalidate just the lowest matching ID on each pass.
 * E=8 uses a masked load so the last row never needs padding. */
static MOE_VECTOR inline __attribute__((always_inline))
int vector_rows(const float *scores, const float *bias, uint32_t tokens,
                uint32_t experts, uint32_t k, uint32_t *choice) {
    const uint32_t blocks = (experts + 15) / 16;
    const __mmask16 active = experts == 8 ? 0xff : 0xffff;
    const __m512 empty = _mm512_set1_ps(-INFINITY);
    for (uint32_t t = 0; t < tokens; ++t, scores += experts, choice += k) {
        __m512 row[8];
        __mmask16 valid = active;
        for (uint32_t j = 0; j < blocks; ++j) {
            __m512 x = _mm512_maskz_loadu_ps(active, scores + 16*j);
            __m512 b = _mm512_maskz_loadu_ps(active, bias + 16*j);
            row[j] = _mm512_mask_add_ps(empty, active, x, b);
            valid &= _mm512_cmp_ps_mask(_mm512_abs_ps(row[j]),
                                        _mm512_set1_ps(FLT_MAX), _CMP_LE_OQ);
        }
        if (valid != active) return MOE_NONFINITE;
        for (uint32_t rank = 0; rank < k; ++rank) {
            __m512 maxima = row[0];
            for (uint32_t j = 1; j < blocks; ++j)
                maxima = _mm512_max_ps(maxima, row[j]);
            __m512 winner = _mm512_set1_ps(_mm512_reduce_max_ps(maxima));
            for (uint32_t j = 0; j < blocks; ++j) {
                unsigned matches = _mm512_cmp_ps_mask(row[j], winner, _CMP_EQ_OQ);
                if (matches) {
                    choice[rank] = j * 16 + (uint32_t)__builtin_ctz(matches);
                    row[j] = _mm512_mask_mov_ps(row[j], matches & -matches, empty);
                    break;
                }
            }
        }
    }
    return MOE_OK;
}

/* Specialize the tile width without requiring a global ISA compiler flag. */
static MOE_VECTOR int avx_rows(const float *scores, const float *bias, uint32_t tokens,
                               uint32_t experts, uint32_t k, uint32_t *choice) {
    switch (experts) {
    case 128: return vector_rows(scores, bias, tokens, 128, k, choice);
    case 64:  return vector_rows(scores, bias, tokens, 64, k, choice);
    case 16:  return vector_rows(scores, bias, tokens, 16, k, choice);
    default:  return vector_rows(scores, bias, tokens, 8, k, choice);
    }
}
#endif

static void dispatch(uint32_t n, uint32_t experts, uint32_t capacity, MoeOutput out) {
    uint32_t cursor[128] = {0};
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t e = out.choice[i];
        if (cursor[e] < capacity) ++cursor[e];
    }
    out.offset[0] = 0;
    for (uint32_t e = 0; e < experts; ++e) {
        out.offset[e+1] = out.offset[e] + cursor[e];
        cursor[e] = out.offset[e];
    }
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t e = out.choice[i];
        if (cursor[e] < out.offset[e+1]) {
            uint32_t j = cursor[e]++;
            out.slot[i] = j;
            out.scatter[j] = i;
        } else {
            out.slot[i] = UINT32_MAX;
        }
    }
    for (uint32_t i = out.offset[experts]; i < n; ++i) out.scatter[i] = UINT32_MAX;
}

int moe_route(const float *scores, const float *bias, uint32_t tokens,
              uint32_t experts, uint32_t k, uint32_t capacity,
              MoeOutput out, int backend) {
    if (!scores || !bias || !out.choice || !out.slot || !out.offset || !out.scatter ||
        !tokens || (experts != 8 && experts != 16 && experts != 64 && experts != 128) ||
        (k != 1 && k != 2 && k != 4 && k != 8) || tokens > UINT32_MAX / k ||
        backend < MOE_AUTO || backend > MOE_AVX512F) return MOE_INVALID;

    if (backend == MOE_AUTO) backend = moe_has_avx512f() ? MOE_AVX512F : MOE_SCALAR;
    int status;
    if (backend == MOE_SCALAR) {
        status = scalar_rows(scores, bias, tokens, experts, k, out.choice);
    } else {
#ifdef MOE_VECTOR
        if (!moe_has_avx512f()) return MOE_UNAVAILABLE;
        status = avx_rows(scores, bias, tokens, experts, k, out.choice);
#else
        return MOE_UNAVAILABLE;
#endif
    }
    if (status == MOE_OK) dispatch(tokens * k, experts, capacity, out);
    return status;
}

#ifndef MOE_KERNEL_ONLY
#include "certificates.inc"
#endif
