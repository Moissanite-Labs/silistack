#include "spmv.h"
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <immintrin.h>
#define HAVE_DISPATCH 1
#define SIMD __attribute__((target("avx512f")))
#else
#define HAVE_DISPATCH 0
#endif

bool s24_avx512f(void)
{
#if HAVE_DISPATCH
    /* GCC's feature probe includes OS support for saving the ZMM state. */
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return false;
#endif
}

static bool shape(size_t m, size_t k)
{
    return k > 0 && k % 4 == 0 && k <= INT32_MAX &&
           m > 0 && m <= SIZE_MAX / sizeof(int16_t) / k;
}

bool s24_pack(size_t m, size_t k, const int16_t *dense,
              uint8_t *meta, int16_t *vals)
{
    if (!shape(m, k) || !dense || !meta || !vals)
        return false;
    for (size_t r = 0; r < m; ++r) {
        for (size_t g = 0; g < k / 4; ++g) {
            unsigned code = 0, count = 0;
            for (unsigned j = 0; j < 4; ++j) {
                int16_t v = dense[4*g + j];
                if (v != 0) {
                    if (count == 2)
                        return false;
                    vals[2*g + count] = v;
                    code |= j << (2 * count++);
                }
            }
            if (count != 2)
                return false;
            if (g % 2 == 0)
                meta[g/2] = (uint8_t)code;
            else
                meta[g/2] |= (uint8_t)(code << 4);
        }
        dense += k;
        vals += k / 2;
        meta += (k + 7) / 8;
    }
    return true;
}

static unsigned nibble(const uint8_t *meta, size_t g)
{
    return (meta[g/2] >> (4 * (g % 2))) & 15u;
}

bool s24_unpack(size_t m, size_t k, const uint8_t *meta,
                const int16_t *vals, int16_t *dense)
{
    if (!shape(m, k) || !dense || !meta || !vals)
        return false;
    for (size_t r = 0; r < m; ++r) {
        if (k % 8 != 0 && (meta[k/8] >> 4) != 0)
            return false;
        for (size_t g = 0; g < k / 4; ++g) {
            unsigned code = nibble(meta, g);
            unsigned i0 = code & 3u, i1 = code >> 2;
            if (i0 >= i1 || vals[2*g] == 0 || vals[2*g + 1] == 0)
                return false;
            memset(dense + 4*g, 0, 4 * sizeof(*dense));
            dense[4*g + i0] = vals[2*g];
            dense[4*g + i1] = vals[2*g + 1];
        }
        dense += k;
        vals += k / 2;
        meta += (k + 7) / 8;
    }
    return true;
}

/*
 * Every product has |p| <= 2^30. For every row (including intermediate
 * lanes and horizontal sums), sum |p| <= k * 2^30 < 2^61. Each SIMD
 * product is widened separately before any addition, since two products
 * from INT16_MIN operands could sum to 2^31.
 */
static int64_t pair_dot(unsigned code, const int16_t *v, const int16_t *x)
{
    return (int64_t)v[0] * x[code & 3u] + (int64_t)v[1] * x[code >> 2];
}

#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR __attribute__((noinline, optimize("no-tree-vectorize")))
#else
#define SCALAR
#endif

static SCALAR int64_t sparse_row(size_t k, const uint8_t *meta,
                                 const int16_t *vals, const int16_t *x)
{
    int64_t sum = 0;
    size_t g = 0;
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (; g + 2 <= k / 4; g += 2) {
        unsigned byte = meta[g/2];
        sum += pair_dot(byte & 15u, vals + 2*g, x + 4*g);
        sum += pair_dot(byte >> 4, vals + 2*g + 2, x + 4*g + 4);
    }
    if (g < k / 4)
        sum += pair_dot(nibble(meta, g), vals + 2*g, x + 4*g);
    return sum;
}

static SCALAR int64_t dense_row(size_t k, const int16_t *w, const int16_t *x)
{
    int64_t sum = 0;
#ifdef __clang__
#pragma clang loop vectorize(disable) interleave(disable)
#endif
    for (size_t i = 0; i < k; ++i)
        sum += (int64_t)w[i] * x[i];
    return sum;
}

#if HAVE_DISPATCH
static SIMD inline __m512i load16(const int16_t *p)
{
    return _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i_u *)p));
}

static SIMD inline __m512i dot16(__m512i sum, __m512i w, __m512i x)
{
    __m512i p = _mm512_mullo_epi32(w, x);
    __m512i even = _mm512_srai_epi64(_mm512_slli_epi64(p, 32), 32);
    __m512i odd = _mm512_srai_epi64(p, 32);
    return _mm512_add_epi64(sum, _mm512_add_epi64(even, odd));
}

static SIMD int64_t sparse_vector(size_t k, const uint8_t *meta,
                                  const int16_t *vals, const int16_t *x)
{
    /* One little-endian word holds the sixteen 2-bit indices for
     * 8 groups. Add group offsets to permute across 32 activations. */
    const __m512i shift = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i base = _mm512_setr_epi32(
        0, 0, 4, 4, 8, 8, 12, 12, 16, 16, 20, 20, 24, 24, 28, 28);
    __m512i sum = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 32 <= k; i += 32) {
        int32_t word;
        memcpy(&word, meta + i/8, sizeof(word));
        __m512i bits = _mm512_srlv_epi32(_mm512_set1_epi32(word), shift);
        __m512i idx = _mm512_or_si512(base, _mm512_and_si512(bits, _mm512_set1_epi32(3)));
        __m512i act = _mm512_permutex2var_epi32(load16(x + i), idx, load16(x + i + 16));
        sum = dot16(sum, load16(vals + i/2), act);
    }
    int64_t out = _mm512_reduce_add_epi64(sum);
    for (; i < k; i += 4)
        out += pair_dot(nibble(meta, i/4), vals + i/2, x + i);
    return out;
}

static SIMD int64_t dense_vector(size_t k, const int16_t *w, const int16_t *x)
{
    __m512i sum = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 16 <= k; i += 16)
        sum = dot16(sum, load16(w + i), load16(x + i));
    int64_t out = _mm512_reduce_add_epi64(sum);
    for (; i < k; ++i)
        out += (int64_t)w[i] * x[i];
    return out;
}
#endif

bool s24_spmv(size_t m, size_t k, const uint8_t *meta, const int16_t *vals,
              const int16_t *x, int64_t *y, bool scalar)
{
    if (!shape(m, k) || !meta || !vals || !x || !y)
        return false;
    int64_t (*row)(size_t, const uint8_t *, const int16_t *, const int16_t *) = sparse_row;
#if HAVE_DISPATCH
    if (!scalar && s24_avx512f())
        row = sparse_vector;
#else
    (void)scalar;
#endif
    for (size_t r = 0; r < m; ++r)
        y[r] = row(k, meta + r*((k+7)/8), vals + r*(k/2), x);
    return true;
}

bool s24_dense(size_t m, size_t k, const int16_t *dense,
               const int16_t *x, int64_t *y, bool scalar)
{
    if (!shape(m, k) || !dense || !x || !y)
        return false;
    int64_t (*row)(size_t, const int16_t *, const int16_t *) = dense_row;
#if HAVE_DISPATCH
    if (!scalar && s24_avx512f())
        row = dense_vector;
#else
    (void)scalar;
#endif
    for (size_t r = 0; r < m; ++r)
        y[r] = row(k, dense + r*k, x);
    return true;
}
