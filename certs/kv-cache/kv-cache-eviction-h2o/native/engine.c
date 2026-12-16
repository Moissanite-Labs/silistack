#include "engine.h"

#include <string.h>

static void scalar_scores(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    memset(r->score, 0, n * sizeof(*r->score));
    for (size_t t = 0; t < b->steps; ++t)
        for (size_t i = 0; i < n; ++i)
            r->score[i] += b->weights[t * n + i];

    int64_t best = INT64_MAX;
    for (size_t i = 0; i < n; ++i) {
        if (!b->pin[i] && r->score[i] < best) {
            best = r->score[i];
            r->victim = (int64_t)i;
        }
    }
}

static void scalar_mass(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    const int64_t *p = b->weights + (b->steps - 1) * n;
    int64_t total = 0, kept = 0;
    for (size_t i = 0; i < n; ++i) {
        total += p[i];
        kept += b->keep[i] * p[i];
    }
    r->kept = kept;
    r->evicted = total - kept;
    for (size_t k = 0; k < b->dims; ++k) {
        int64_t full = 0, part = 0;
        for (size_t i = 0; i < n; ++i) {
            const int64_t term = p[i] * b->values[k * n + i];
            full += term;
            part += b->keep[i] * term;
        }
        r->residual[k] = total * part - kept * full;
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <immintrin.h>
#define SIMD_ENGINES
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

/* Ascending key (pin, score, index). Scores are below 2^26, indices
 * below 2^9, so a pinned candidate always loses to any unpinned one. */
enum { INDEX_BITS = 9, PIN_SHIFT = 35 };
_Static_assert(MAX_TOKENS <= 1 << INDEX_BITS, "index width");
_Static_assert(MAX_MASS * MAX_STEPS < 1 << (PIN_SHIFT - INDEX_BITS), "score width");

static void score_tail(const struct batch *b, struct result *r,
                       size_t i, int64_t best)
{
    for (; i < b->n; ++i) {
        int64_t score = 0;
        for (size_t t = 0; t < b->steps; ++t)
            score += b->weights[t * b->n + i];
        r->score[i] = score;
        const int64_t key = (b->pin[i] << PIN_SHIFT) + (score << INDEX_BITS) + (int64_t)i;
        if (key < best)
            best = key;
    }
    r->victim = best & ((1 << INDEX_BITS) - 1);
}

AVX2 static inline __m256i load4(const int64_t *p)
{
    return _mm256_loadu_si256((const __m256i *)p);
}

AVX2 static void scores4(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    __m256i mins = _mm256_set1_epi64x(INT64_MAX);
    __m256i ids = _mm256_setr_epi64x(0, 1, 2, 3);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i sum = _mm256_setzero_si256();
        for (size_t t = 0; t < b->steps; ++t)
            sum = _mm256_add_epi64(sum, load4(b->weights + t * n + i));
        _mm256_storeu_si256((__m256i *)(r->score + i), sum);
        const __m256i pin = _mm256_slli_epi64(load4(b->pin + i), PIN_SHIFT);
        const __m256i keys = _mm256_or_si256(pin, _mm256_or_si256(ids,
                                              _mm256_slli_epi64(sum, INDEX_BITS)));
        mins = _mm256_blendv_epi8(mins, keys, _mm256_cmpgt_epi64(mins, keys));
        ids = _mm256_add_epi64(ids, _mm256_set1_epi64x(4));
    }
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, mins);
    int64_t best = lanes[0];
    for (size_t j = 1; j < 4; ++j)
        if (lanes[j] < best)
            best = lanes[j];
    score_tail(b, r, i, best);
}

AVX512 static void scores8(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    __m512i mins = _mm512_set1_epi64(INT64_MAX);
    __m512i ids = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i sum = _mm512_setzero_si512();
        for (size_t t = 0; t < b->steps; ++t)
            sum = _mm512_add_epi64(sum, _mm512_loadu_si512(b->weights + t * n + i));
        _mm512_storeu_si512(r->score + i, sum);
        const __m512i pin = _mm512_slli_epi64(_mm512_loadu_si512(b->pin + i), PIN_SHIFT);
        const __m512i keys = _mm512_or_si512(pin, _mm512_or_si512(ids,
                                              _mm512_slli_epi64(sum, INDEX_BITS)));
        mins = _mm512_min_epi64(mins, keys);
        ids = _mm512_add_epi64(ids, _mm512_set1_epi64(8));
    }
    score_tail(b, r, i, _mm512_reduce_min_epi64(mins));
}

AVX2 static inline int64_t sum4(__m256i x)
{
    const __m128i pair = _mm_add_epi64(_mm256_castsi256_si128(x),
                                       _mm256_extracti128_si256(x, 1));
    int64_t lanes[2];
    _mm_storeu_si128((__m128i *)lanes, pair);
    return lanes[0] + lanes[1];
}

/* Both signed factors fit in the low 32 bits of each 64-bit lane.
 * mul_epi32 produces the full signed 64-bit products without AVX-512DQ.
 * Each weighted sum is bounded by 4096 D and the subtraction by 8192 D^2. */
AVX2 static void mass4(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    const int64_t *p = b->weights + (b->steps - 1) * n;
    const __m256i z = _mm256_setzero_si256();
    __m256i sum = z, part = z;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i w = load4(p + i);
        sum = _mm256_add_epi64(sum, w);
        part = _mm256_add_epi64(part, _mm256_mul_epi32(w, load4(b->keep + i)));
    }
    int64_t total = sum4(sum), kept = sum4(part);
    for (; i < n; ++i) {
        total += p[i];
        kept += b->keep[i] * p[i];
    }
    r->kept = kept;
    r->evicted = total - kept;
    for (size_t k = 0; k < b->dims; ++k) {
        const int64_t *v = b->values + k * n;
        sum = part = z;
        for (i = 0; i + 4 <= n; i += 4) {
            const __m256i term = _mm256_mul_epi32(load4(p + i), load4(v + i));
            const __m256i mask = _mm256_sub_epi64(z, load4(b->keep + i));
            sum = _mm256_add_epi64(sum, term);
            part = _mm256_add_epi64(part, _mm256_and_si256(mask, term));
        }
        int64_t full = sum4(sum), selected = sum4(part);
        for (; i < n; ++i) {
            full += p[i] * v[i];
            selected += b->keep[i] * p[i] * v[i];
        }
        r->residual[k] = total * selected - kept * full;
    }
}

AVX512 static void mass8(const struct batch *b, struct result *r)
{
    const size_t n = b->n;
    const int64_t *p = b->weights + (b->steps - 1) * n;
    const __m512i z = _mm512_setzero_si512();
    __m512i sum = z, part = z;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512i w = _mm512_loadu_si512(p + i);
        sum = _mm512_add_epi64(sum, w);
        part = _mm512_add_epi64(part, _mm512_mul_epi32(w, _mm512_loadu_si512(b->keep + i)));
    }
    int64_t total = _mm512_reduce_add_epi64(sum), kept = _mm512_reduce_add_epi64(part);
    for (; i < n; ++i) {
        total += p[i];
        kept += b->keep[i] * p[i];
    }
    r->kept = kept;
    r->evicted = total - kept;
    for (size_t k = 0; k < b->dims; ++k) {
        const int64_t *v = b->values + k * n;
        sum = part = z;
        for (i = 0; i + 8 <= n; i += 8) {
            const __m512i term = _mm512_mul_epi32(_mm512_loadu_si512(p + i),
                                                   _mm512_loadu_si512(v + i));
            const __m512i mask = _mm512_sub_epi64(z, _mm512_loadu_si512(b->keep + i));
            sum = _mm512_add_epi64(sum, term);
            part = _mm512_add_epi64(part, _mm512_and_si512(mask, term));
        }
        int64_t full = _mm512_reduce_add_epi64(sum), selected = _mm512_reduce_add_epi64(part);
        for (; i < n; ++i) {
            full += p[i] * v[i];
            selected += b->keep[i] * p[i] * v[i];
        }
        r->residual[k] = total * selected - kept * full;
    }
}
#endif

size_t available(struct engine engines[MAX_ENGINES])
{
    size_t count = 0;
    engines[count++] = (struct engine){"scalar", scalar_scores, scalar_mass};
#ifdef SIMD_ENGINES
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (struct engine){"AVX2", scores4, mass4};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (struct engine){"AVX-512F", scores8, mass8};
#endif
    return count;
}
