#include "kernels.h"

/* The largest butterfly is bounded by 64 * 32767. Every partial row
 * product is bounded by 64 * 25 * 32767 = 52,427,200. Widen before
 * squaring, since even 64 * 52,427,200^2 fits in a signed 64-bit lane. */
#ifndef KIND
#error "Select KIND=0 (scalar), 1 (AVX2) or 2 (AVX-512F)"
#elif KIND == 0

void fwht_scalar(const int32_t *x, int32_t *restrict y, int d)
{
    for (int j = 0; j < d; j += 2) {
        y[j] = x[j] + x[j + 1];
        y[j + 1] = x[j] - x[j + 1];
    }
    for (int span = 2; span < d; span *= 2) {
        for (int base = 0; base < d; base += 2 * span) {
            for (int j = base; j < base + span; ++j) {
                int32_t a = y[j], b = y[j + span];
                y[j] = a + b;
                y[j + span] = a - b;
            }
        }
    }
}

void apply_scalar(const int32_t *x, const int32_t *matrix, int32_t *restrict y, int d)
{
    for (int j = 0; j < d; ++j)
        y[j] = 0;
    for (int i = 0; i < d; ++i)
        for (int j = 0; j < d; ++j)
            y[j] += x[i] * matrix[i * d + j];
}

metrics measure_scalar(const int32_t *x, int d)
{
    metrics result = {0, 0};
    for (int i = 0; i < d; ++i) {
        int64_t value = x[i];
        uint64_t square = (uint64_t)(value * value);
        if (square > result.peak2)
            result.peak2 = square;
        result.energy += square;
    }
    return result;
}

#else
#include <immintrin.h>

/* At each stage, exchange lanes whose indices differ in one bit.
 * Low lanes take peer + self, high lanes take peer - self. */
#if KIND == 1
typedef __m256i vec;
enum { LANES = 8 };
#define FWHT fwht_avx2
#define APPLY apply_avx2
#define ADD _mm256_add_epi32
#define SUB _mm256_sub_epi32
#define MUL _mm256_mullo_epi32
#define SPLAT _mm256_set1_epi32

static inline vec load(const int32_t *p)
{
    return _mm256_loadu_si256((const __m256i_u *)p);
}

static inline void store(int32_t *p, vec v)
{
    _mm256_storeu_si256((__m256i_u *)p, v);
}

static inline vec butterfly(vec v)
{
    const vec s1 = _mm256_setr_epi32(1, -1, 1, -1, 1, -1, 1, -1);
    const vec s2 = _mm256_setr_epi32(1, 1, -1, -1, 1, 1, -1, -1);
    const vec s4 = _mm256_setr_epi32(1, 1, 1, 1, -1, -1, -1, -1);
    v = ADD(_mm256_shuffle_epi32(v, 0xb1), _mm256_sign_epi32(v, s1));
    v = ADD(_mm256_shuffle_epi32(v, 0x4e), _mm256_sign_epi32(v, s2));
    return ADD(_mm256_permute2x128_si256(v, v, 0x01), _mm256_sign_epi32(v, s4));
}

metrics measure_avx2(const int32_t *x, int d)
{
    vec peak = SPLAT(0), energy = SPLAT(0);
    for (int i = 0; i < d; i += LANES) {
        vec v = load(x + i);
        vec odd = _mm256_srli_epi64(v, 32);
        peak = _mm256_max_epi32(peak, _mm256_abs_epi32(v));
        vec pairs = _mm256_add_epi64(_mm256_mul_epi32(v, v),
                                     _mm256_mul_epi32(odd, odd));
        energy = _mm256_add_epi64(energy, pairs);
    }
    __m128i m = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4e));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xb1));
    uint64_t maximum = (uint64_t)_mm_cvtsi128_si32(m);
    __m128i e = _mm_add_epi64(_mm256_castsi256_si128(energy), _mm256_extracti128_si256(energy, 1));
    e = _mm_add_epi64(e, _mm_srli_si128(e, 8));
    return (metrics){maximum * maximum, (uint64_t)_mm_cvtsi128_si64(e)};
}

#elif KIND == 2
typedef __m512i vec;
enum { LANES = 16 };
#define FWHT fwht_avx512
#define APPLY apply_avx512
#define ADD _mm512_add_epi32
#define SUB _mm512_sub_epi32
#define MUL _mm512_mullo_epi32
#define SPLAT _mm512_set1_epi32
#define load _mm512_loadu_si512
#define store _mm512_storeu_si512

static inline vec combine(vec v, vec peer, __mmask16 high)
{
    return _mm512_mask_sub_epi32(ADD(peer, v), high, peer, v);
}

static inline vec butterfly(vec v)
{
    v = combine(v, _mm512_shuffle_epi32(v, 0xb1), 0xaaaa);
    v = combine(v, _mm512_shuffle_epi32(v, 0x4e), 0xcccc);
    v = combine(v, _mm512_shuffle_i32x4(v, v, 0xb1), 0xf0f0);
    return combine(v, _mm512_shuffle_i32x4(v, v, 0x4e), 0xff00);
}

metrics measure_avx512(const int32_t *x, int d)
{
    vec peak = SPLAT(0), energy = SPLAT(0);
    for (int i = 0; i < d; i += LANES) {
        vec v = load(x + i);
        vec odd = _mm512_srli_epi64(v, 32);
        peak = _mm512_max_epi32(peak, _mm512_abs_epi32(v));
        vec pairs = _mm512_add_epi64(_mm512_mul_epi32(v, v),
                                     _mm512_mul_epi32(odd, odd));
        energy = _mm512_add_epi64(energy, pairs);
    }
    uint64_t maximum = (uint64_t)_mm512_reduce_max_epi32(peak);
    return (metrics){maximum * maximum, (uint64_t)_mm512_reduce_add_epi64(energy)};
}

#else
#error "Unknown kernel selection"
#endif

/* Each stage combines pairs of register blocks at one fixed stride. */
static inline void merge(vec *v, int n, int stride)
{
    for (int base = 0; base < n; base += 2 * stride) {
        for (int j = base; j < base + stride; ++j) {
            vec a = v[j], b = v[j + stride];
            v[j] = ADD(a, b);
            v[j + stride] = SUB(a, b);
        }
    }
}

static inline void transform(const int32_t *x, int32_t *restrict y, int d)
{
    vec v[64 / LANES];
    int n = d / LANES;
    for (int k = 0; k < n; ++k)
        v[k] = butterfly(load(x + k * LANES));
    if (n >= 2)
        merge(v, n, 1);
    if (n >= 4)
        merge(v, n, 2);
    if (n >= 8)
        merge(v, n, 4);
    for (int k = 0; k < n; ++k)
        store(y + k * LANES, v[k]);
}

void FWHT(const int32_t *x, int32_t *y, int d)
{
    if (d == 16)
        transform(x, y, 16);
    else if (d == 32)
        transform(x, y, 32);
    else
        transform(x, y, 64);
}

static inline void multiply(const int32_t *x, const int32_t *matrix, int32_t *restrict y, int d)
{
    vec sums[64 / LANES];
    for (int k = 0; k < d / LANES; ++k)
        sums[k] = SPLAT(0);
    for (int i = 0; i < d; ++i) {
        vec value = SPLAT(x[i]);
        for (int k = 0; k < d / LANES; ++k) {
            vec row = load(matrix + i * d + k * LANES);
            sums[k] = ADD(sums[k], MUL(value, row));
        }
    }
    for (int k = 0; k < d / LANES; ++k)
        store(y + k * LANES, sums[k]);
}

void APPLY(const int32_t *x, const int32_t *matrix, int32_t *y, int d)
{
    if (d == 16)
        multiply(x, matrix, y, 16);
    else if (d == 32)
        multiply(x, matrix, y, 32);
    else
        multiply(x, matrix, y, 64);
}
#endif
