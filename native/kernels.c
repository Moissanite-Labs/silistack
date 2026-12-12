#include "kernels.h"

int valid(const struct batch *b, size_t n)
{
    if (n > CAP)
        return 0;
    for (size_t k = 0; k < n; ++k) {
        if (b->width[k] < 1 || b->width[k] > b->length[k] ||
            b->length[k] > INT32_MAX ||
            b->i[k] < 0 || b->i[k] >= b->length[k] ||
            b->j[k] < 0 || b->j[k] >= b->length[k] ||
            b->layers[k] < 0 || b->layers[k] > INT32_MAX ||
            b->slope[k] < 0 || b->slope[k] > INT32_MAX ||
            b->score[k] < -SCORE_LIMIT || b->score[k] > SCORE_LIMIT ||
            b->local[k] < -SCORE_LIMIT || b->local[k] > SCORE_LIMIT)
            return 0;
    }
    return 1;
}

static void score_tail(const struct batch *b, struct result *r, size_t k, size_t n)
{
    for (; k < n; ++k) {
        int64_t d = b->i[k] - b->j[k];
        int64_t y = b->score[k] - b->slope[k] * d;
        r->v[BIASED][k] = d >= 0 ? y : INT64_MIN;
        r->v[LOST][k] = (d >= 0) & (y < b->local[k]);
    }
}

static void window_tail(const struct batch *b, struct result *r, size_t k, size_t n)
{
    for (; k < n; ++k) {
        int64_t d = b->i[k] - b->j[k];
        int64_t reach = b->layers[k] * (b->width[k] - 1);
        r->v[ACTIVE][k] = (d >= 0) & (d < b->width[k]);
        r->v[REACHED][k] = (d >= 0) & (d <= reach);
    }
}

static void edges_tail(const struct batch *b, struct result *r, size_t k, size_t n)
{
    for (; k < n; ++k) {
        int64_t s = b->length[k], w = b->width[k], gap = s - w;
        r->v[FULL][k] = s * (s + 1) / 2;
        r->v[EDGES][k] = s * w - w * (w - 1) / 2;
        r->v[SAVED][k] = gap * (gap + 1) / 2;
    }
}

static void scalar_score(const struct batch *b, struct result *r, size_t n)
{
    score_tail(b, r, 0, n);
}

static void scalar_window(const struct batch *b, struct result *r, size_t n)
{
    window_tail(b, r, 0, n);
}

static void scalar_edges(const struct batch *b, struct result *r, size_t n)
{
    edges_tail(b, r, 0, n);
}

static const struct engine scalar = {
    "scalar", scalar_score, scalar_window, scalar_edges
};

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define LOAD4(a) _mm256_loadu_si256((const __m256i_u *)&(a)[k])
#define STORE4(field, v4) _mm256_storeu_si256((__m256i_u *)&r->v[field][k], (v4))

/* Every low signed 32-bit factor widens to a full 64-bit product. */
AVX2 static void score4(const struct batch *b, struct result *r, size_t n)
{
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i sentinel = _mm256_set1_epi64x(INT64_MIN);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256i d = _mm256_sub_epi64(LOAD4(b->i), LOAD4(b->j));
        __m256i causal = _mm256_cmpgt_epi64(d, _mm256_set1_epi64x(-1));
        __m256i penalty = _mm256_mul_epi32(d, LOAD4(b->slope));
        __m256i y = _mm256_sub_epi64(LOAD4(b->score), penalty);
        __m256i lost = _mm256_cmpgt_epi64(LOAD4(b->local), y);
        STORE4(BIASED, _mm256_blendv_epi8(sentinel, y, causal));
        STORE4(LOST, _mm256_and_si256(one, _mm256_and_si256(causal, lost)));
    }
    score_tail(b, r, k, n);
}

AVX2 static void window4(const struct batch *b, struct result *r, size_t n)
{
    const __m256i one = _mm256_set1_epi64x(1);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256i d = _mm256_sub_epi64(LOAD4(b->i), LOAD4(b->j));
        __m256i causal = _mm256_cmpgt_epi64(d, _mm256_set1_epi64x(-1));
        __m256i w = LOAD4(b->width);
        __m256i reach = _mm256_mul_epi32(LOAD4(b->layers), _mm256_sub_epi64(w, one));
        __m256i keep = _mm256_and_si256(one, causal);
        STORE4(ACTIVE, _mm256_and_si256(keep, _mm256_cmpgt_epi64(w, d)));
        STORE4(REACHED, _mm256_andnot_si256(_mm256_cmpgt_epi64(d, reach), keep));
    }
    window_tail(b, r, k, n);
}

/* Unsigned multiplication accommodates S + 1 = 2^31. */
AVX2 static void edges4(const struct batch *b, struct result *r, size_t n)
{
    const __m256i one = _mm256_set1_epi64x(1);
    size_t k = 0;
    for (; k + 4 <= n; k += 4) {
        __m256i s = LOAD4(b->length), w = LOAD4(b->width);
        __m256i gap = _mm256_sub_epi64(s, w);
        __m256i full = _mm256_mul_epu32(s, _mm256_add_epi64(s, one));
        __m256i trim = _mm256_mul_epu32(w, _mm256_sub_epi64(w, one));
        __m256i saved = _mm256_mul_epu32(gap, _mm256_add_epi64(gap, one));
        STORE4(FULL, _mm256_srli_epi64(full, 1));
        STORE4(EDGES, _mm256_sub_epi64(_mm256_mul_epu32(s, w), _mm256_srli_epi64(trim, 1)));
        STORE4(SAVED, _mm256_srli_epi64(saved, 1));
    }
    edges_tail(b, r, k, n);
}

#define AVX512F __attribute__((target("avx512f")))
#define LOAD8(a) _mm512_loadu_si512(&(a)[k])
#define STORE8(field, v8) _mm512_storeu_si512(&r->v[field][k], (v8))

AVX512F static void score8(const struct batch *b, struct result *r, size_t n)
{
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i sentinel = _mm512_set1_epi64(INT64_MIN);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m512i d = _mm512_sub_epi64(LOAD8(b->i), LOAD8(b->j));
        __mmask8 causal = _mm512_cmpge_epi64_mask(d, _mm512_setzero_si512());
        __m512i y = _mm512_sub_epi64(LOAD8(b->score), _mm512_mul_epi32(d, LOAD8(b->slope)));
        __mmask8 lost = _mm512_cmplt_epi64_mask(y, LOAD8(b->local));
        STORE8(BIASED, _mm512_mask_mov_epi64(sentinel, causal, y));
        STORE8(LOST, _mm512_maskz_mov_epi64(causal & lost, one));
    }
    score_tail(b, r, k, n);
}

AVX512F static void window8(const struct batch *b, struct result *r, size_t n)
{
    const __m512i one = _mm512_set1_epi64(1);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m512i d = _mm512_sub_epi64(LOAD8(b->i), LOAD8(b->j));
        __mmask8 causal = _mm512_cmpge_epi64_mask(d, _mm512_setzero_si512());
        __m512i w = LOAD8(b->width);
        __m512i reach = _mm512_mul_epi32(LOAD8(b->layers), _mm512_sub_epi64(w, one));
        STORE8(ACTIVE, _mm512_maskz_mov_epi64(causal & _mm512_cmplt_epi64_mask(d, w), one));
        STORE8(REACHED, _mm512_maskz_mov_epi64(causal & _mm512_cmple_epi64_mask(d, reach), one));
    }
    window_tail(b, r, k, n);
}

AVX512F static void edges8(const struct batch *b, struct result *r, size_t n)
{
    const __m512i one = _mm512_set1_epi64(1);
    size_t k = 0;
    for (; k + 8 <= n; k += 8) {
        __m512i s = LOAD8(b->length), w = LOAD8(b->width);
        __m512i gap = _mm512_sub_epi64(s, w);
        __m512i full = _mm512_mul_epu32(s, _mm512_add_epi64(s, one));
        __m512i trim = _mm512_mul_epu32(w, _mm512_sub_epi64(w, one));
        __m512i saved = _mm512_mul_epu32(gap, _mm512_add_epi64(gap, one));
        STORE8(FULL, _mm512_srli_epi64(full, 1));
        STORE8(EDGES, _mm512_sub_epi64(_mm512_mul_epu32(s, w), _mm512_srli_epi64(trim, 1)));
        STORE8(SAVED, _mm512_srli_epi64(saved, 1));
    }
    edges_tail(b, r, k, n);
}

static const struct engine avx2 = { "avx2", score4, window4, edges4 };
static const struct engine avx512f = { "avx512f", score8, window8, edges8 };
#endif

size_t engines(const struct engine *out[MAX_ENGINES])
{
    size_t n = 0;
    out[n++] = &scalar;
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        out[n++] = &avx2;
    if (__builtin_cpu_supports("avx512f"))
        out[n++] = &avx512f;
#endif
    return n;
}

const struct engine *evaluate(const struct batch *b, struct result *r, size_t n)
{
    if (!b || !r || !valid(b, n))
        return NULL;
    const struct engine *available[MAX_ENGINES];
    size_t count = engines(available);
    const struct engine *e = available[count - 1];
    e->score(b, r, n);
    e->window(b, r, n);
    e->edges(b, r, n);
    return e;
}
