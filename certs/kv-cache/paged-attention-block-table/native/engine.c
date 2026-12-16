#include "engine.h"

#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#endif

/* The histogram uses scalar increments even in the vector paths. Repeated
   page ids in a single vector are legal. A scatter-add would lose updates. */
static bool count_tail(const Table *t, Audit *a, uint32_t i)
{
    for (; i < t->entries; ++i) {
        const uint32_t p = t->page[i];
        if (p >= t->blocks)
            return false;
        ++a->counts[p];
    }
    return true;
}

static bool check_tail(const Table *t, const Audit *a, uint32_t i, uint32_t free_count)
{
    for (; i < t->blocks; ++i) {
        const uint32_t unused = a->counts[i] == 0;
        if (a->counts[i] != t->refs[i] || unused != t->is_free[i])
            return false;
        free_count += unused;
    }
    return free_count == t->free_count;
}

static bool rows_tail(const Table *t, Audit *a, uint32_t i)
{
    const uint32_t b = t->block_size;
    for (; i < t->rows; ++i) {
        const uint32_t n = t->length[i];
        if (n > MAX_LENGTH)
            return false;
        const uint32_t blocks = (n + b - 1) / b;
        if (t->start[i] + blocks != t->start[i + 1])
            return false;
        a->waste[i] = blocks * b - n;
        a->total += a->waste[i];
    }
    return a->total <= (int64_t)t->rows * (b - 1);
}

static bool begin(const Table *t, Audit *a)
{
    const uint32_t b = t->block_size;
    if ((b != 4 && b != 8 && b != 16 && b != 32) ||
        t->rows > MAX_ROWS || t->blocks > MAX_ROWS * (MAX_LENGTH / 4) ||
        t->entries > t->rows * (MAX_LENGTH / b) ||
        t->start[0] != 0 || t->start[t->rows] != t->entries)
        return false;
    memset(a->counts, 0, sizeof(*a->counts) * t->blocks);
    a->total = 0;
    return true;
}

static bool audit_scalar(const Table *t, Audit *a)
{
    return begin(t, a) && rows_tail(t, a, 0) && count_tail(t, a, 0)
        && check_tail(t, a, 0, 0);
}

/* |score| <= 128 * 7^2 = 6272. Thus 1 + score^2 fits int32_t.
   Even the sum of 2048 weighted values has magnitude below 2^40. */
static int32_t token_scalar(const int32_t *q, const int32_t *k, const int32_t *v,
                            int64_t *num, uint32_t dim)
{
    int32_t score = 0;
    for (uint32_t j = 0; j < dim; ++j)
        score += q[j] * k[j];
    const int32_t w = 1 + score * score;
    for (uint32_t j = 0; j < dim; ++j)
        num[j] += (int64_t)w * v[j];
    return score;
}

#ifdef SIMD
#define LOAD256(p) _mm256_loadu_si256((const __m256i *)(p))
#define STORE256(p, x) _mm256_storeu_si256((__m256i *)(p), (x))

AVX2 static int32_t sum8(__m256i v)
{
    __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}

AVX2 static bool audit_avx2(const Table *t, Audit *a)
{
    if (!begin(t, a))
        return false;
    const __m256i mask = _mm256_set1_epi32((int)t->block_size - 1);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i limit = _mm256_set1_epi32(MAX_LENGTH);
    const __m128i shift = _mm_cvtsi32_si128(__builtin_ctz(t->block_size));
    __m256i total = zero;
    uint32_t i;
    for (i = 0; i + 8 <= t->rows; i += 8) {
        const __m256i n = LOAD256(t->length + i);
        const __m256i want = _mm256_srl_epi32(_mm256_add_epi32(n, mask), shift);
        const __m256i have = _mm256_sub_epi32(LOAD256(t->start + i + 1), LOAD256(t->start + i));
        const __m256i good = _mm256_and_si256(_mm256_cmpeq_epi32(want, have),
                                    _mm256_cmpeq_epi32(n, _mm256_min_epu32(n, limit)));
        if (_mm256_movemask_epi8(good) != -1)
            return false;
        const __m256i waste = _mm256_and_si256(_mm256_sub_epi32(zero, n), mask);
        STORE256(a->waste + i, waste);
        total = _mm256_add_epi32(total, waste);
    }
    a->total = sum8(total);
    if (!rows_tail(t, a, i))
        return false;
    const __m256i bound = _mm256_set1_epi32((int)t->blocks);
    for (i = 0; i + 8 <= t->entries; i += 8) {
        const __m256i id = LOAD256(t->page + i);
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(id, _mm256_max_epu32(id, bound))))
            return false;
        for (uint32_t j = i; j < i + 8; ++j)
            ++a->counts[t->page[j]];
    }
    if (!count_tail(t, a, i))
        return false;
    __m256i unused = zero;
    for (i = 0; i + 8 <= t->blocks; i += 8) {
        const __m256i count = LOAD256(a->counts + i);
        const __m256i free_bits = _mm256_sub_epi32(zero, _mm256_cmpeq_epi32(count, zero));
        const __m256i good = _mm256_and_si256(_mm256_cmpeq_epi32(count, LOAD256(t->refs + i)),
                                      _mm256_cmpeq_epi32(free_bits, LOAD256(t->is_free + i)));
        if (_mm256_movemask_epi8(good) != -1)
            return false;
        unused = _mm256_add_epi32(unused, free_bits);
    }
    return check_tail(t, a, i, (uint32_t)sum8(unused));
}

AVX512 static bool audit_avx512(const Table *t, Audit *a)
{
    if (!begin(t, a))
        return false;
    const __m512i mask = _mm512_set1_epi32((int)t->block_size - 1);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i limit = _mm512_set1_epi32(MAX_LENGTH);
    const __m128i shift = _mm_cvtsi32_si128(__builtin_ctz(t->block_size));
    __m512i total = zero;
    uint32_t i;
    for (i = 0; i + 16 <= t->rows; i += 16) {
        const __m512i n = _mm512_loadu_si512(t->length + i);
        const __m512i want = _mm512_srl_epi32(_mm512_add_epi32(n, mask), shift);
        const __m512i have = _mm512_sub_epi32(_mm512_loadu_si512(t->start + i + 1),
                                              _mm512_loadu_si512(t->start + i));
        if (_mm512_cmpgt_epu32_mask(n, limit) || _mm512_cmpneq_epi32_mask(want, have))
            return false;
        const __m512i waste = _mm512_and_si512(_mm512_sub_epi32(zero, n), mask);
        _mm512_storeu_si512(a->waste + i, waste);
        total = _mm512_add_epi32(total, waste);
    }
    a->total = _mm512_reduce_add_epi32(total);
    if (!rows_tail(t, a, i))
        return false;
    const __m512i bound = _mm512_set1_epi32((int)t->blocks);
    for (i = 0; i + 16 <= t->entries; i += 16) {
        const __m512i id = _mm512_loadu_si512(t->page + i);
        if (_mm512_cmpge_epu32_mask(id, bound))
            return false;
        for (uint32_t j = i; j < i + 16; ++j)
            ++a->counts[t->page[j]];
    }
    if (!count_tail(t, a, i))
        return false;
    __m512i unused = zero;
    for (i = 0; i + 16 <= t->blocks; i += 16) {
        const __m512i count = _mm512_loadu_si512(a->counts + i);
        const __m512i free_bits = _mm512_maskz_set1_epi32(_mm512_cmpeq_epi32_mask(count, zero), 1);
        if (_mm512_cmpneq_epi32_mask(count, _mm512_loadu_si512(t->refs + i))
            || _mm512_cmpneq_epi32_mask(free_bits, _mm512_loadu_si512(t->is_free + i)))
            return false;
        unused = _mm512_add_epi32(unused, free_bits);
    }
    return check_tail(t, a, i, (uint32_t)_mm512_reduce_add_epi32(unused));
}

AVX2 static int32_t token_avx2(const int32_t *q, const int32_t *k, const int32_t *v,
                               int64_t *num, uint32_t dim)
{
    __m256i dots = _mm256_setzero_si256();
    uint32_t j;
    for (j = 0; j + 8 <= dim; j += 8)
        dots = _mm256_add_epi32(dots, _mm256_mullo_epi32(LOAD256(q + j), LOAD256(k + j)));
    int32_t score = sum8(dots);
    for (; j < dim; ++j)
        score += q[j] * k[j];
    const int32_t w = 1 + score * score;
    const __m256i weights = _mm256_set1_epi32(w);
    for (j = 0; j + 4 <= dim; j += 4) {
        const __m256i vals = _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(v + j)));
        STORE256(num + j, _mm256_add_epi64(LOAD256(num + j), _mm256_mul_epi32(weights, vals)));
    }
    for (; j < dim; ++j)
        num[j] += (int64_t)w * v[j];
    return score;
}

AVX512 static int32_t token_avx512(const int32_t *q, const int32_t *k, const int32_t *v,
                                   int64_t *num, uint32_t dim)
{
    __m512i dots = _mm512_setzero_si512();
    uint32_t j;
    for (j = 0; j + 16 <= dim; j += 16)
        dots = _mm512_add_epi32(dots, _mm512_mullo_epi32(_mm512_loadu_si512(q + j),
                                                         _mm512_loadu_si512(k + j)));
    int32_t score = _mm512_reduce_add_epi32(dots);
    for (; j < dim; ++j)
        score += q[j] * k[j];
    const int32_t w = 1 + score * score;
    const __m512i weights = _mm512_set1_epi32(w);
    for (j = 0; j + 8 <= dim; j += 8) {
        const __m512i vals = _mm512_cvtepi32_epi64(LOAD256(v + j));
        _mm512_storeu_si512(num + j, _mm512_add_epi64(_mm512_loadu_si512(num + j),
                                                       _mm512_mul_epi32(weights, vals)));
    }
    for (; j < dim; ++j)
        num[j] += (int64_t)w * v[j];
    return score;
}
#endif

unsigned engines(Engine available[3])
{
    unsigned n = 0;
    available[n++] = (Engine){"scalar", audit_scalar, token_scalar};
#ifdef SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        available[n++] = (Engine){"avx2", audit_avx2, token_avx2};
    if (__builtin_cpu_supports("avx512f"))
        available[n++] = (Engine){"avx512f", audit_avx512, token_avx512};
#endif
    return n;
}

void attend(const Engine *e, const Table *t, const Input *x, Output *out)
{
    const uint32_t b = t->block_size, d = x->dim;
    size_t pos = 0;
    for (uint32_t s = 0; s < t->rows; ++s) {
        int64_t *num = out->numerator + s * d;
        memset(num, 0, sizeof(*num) * d);
        int64_t den = 0;
        uint32_t left = t->length[s];
        for (uint32_t j = t->start[s]; j < t->start[s + 1]; ++j) {
            const uint32_t take = left < b ? left : b;
            const size_t base = (size_t)t->page[j] * b * d;
            for (uint32_t i = 0; i < take; ++i) {
                const size_t slot = base + i * d;
                const int32_t score = e->token(x->q + s * d, x->k + slot, x->v + slot, num, d);
                out->score[pos++] = score;
                den += 1 + (int64_t)score * score;
            }
            left -= take;
        }
        out->denominator[s] = den;
    }
}
