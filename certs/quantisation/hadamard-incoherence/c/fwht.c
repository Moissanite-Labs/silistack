#include "fwht.h"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HAVE_VECTOR_CODE 1
#define AVX __attribute__((target("avx512f")))
#else
#define HAVE_VECTOR_CODE 0
#endif

/* Keep the GCC benchmark baseline scalar even with -O3. */
#if defined(__GNUC__) && !defined(__clang__)
#define SCALAR __attribute__((optimize("no-tree-vectorize")))
#else
#define SCALAR
#endif

bool fwht_avx512(void)
{
#if HAVE_VECTOR_CODE
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return false;
#endif
}

/* Normalized symmetric Paley matrix. Nonzero squares modulo 11 are
 * 1,3,4,5,9. Index the core by i+j and use -1 for a zero sum. */
#define CHI(z) ((0x23au >> ((z) % 11)) & 1u ? 1 : -1)
#define CORE(i) {1, CHI(i), CHI(i+1), CHI(i+2), CHI(i+3), CHI(i+4), CHI(i+5), \
                 CHI(i+6), CHI(i+7), CHI(i+8), CHI(i+9), CHI(i+10)}
static const int paley[12][12] = {
    {1,1,1,1,1,1,1,1,1,1,1,1},
    CORE(0), CORE(1), CORE(2), CORE(3), CORE(4), CORE(5),
    CORE(6), CORE(7), CORE(8), CORE(9), CORE(10)
};
#undef CORE
#undef CHI

static SCALAR void scalar_paley(int32_t *v)
{
    for (size_t i = 0; i < 128; ++i) {
        int32_t col[12];
        for (size_t j = 0; j < 12; ++j)
            col[j] = v[128*j+i];
        for (size_t row = 0; row < 12; ++row) {
            int32_t sum = col[0];
            for (size_t j = 1; j < 12; ++j)
                sum += paley[row][j] * col[j];
            v[128*row+i] = sum;
        }
    }
}

/* Every intermediate combines distinct input entries with coefficients
 * +/-1, including partial sums of Paley columns. The input bound thus
 * proves all signed additions, subtractions and negations fit int32_t. */
static SCALAR bool scalar_fwht(int32_t *v, const int32_t *signs, size_t n,
                               size_t width, int32_t limit)
{
    for (size_t i = 0; i < n; ++i) {
        if (v[i] < -limit || v[i] > limit)
            return false;
        if (signs && signs[i] != 1 && signs[i] != -1)
            return false;
    }
    if (signs)
        for (size_t i = 0; i < n; ++i)
            v[i] *= signs[i];

    for (size_t h = 1; h < width; h *= 2) {
        for (size_t i = 0; i < n; i += 2*h) {
            for (size_t j = i; j < i+h; ++j) {
                int32_t a = v[j], b = v[j+h];
                v[j] = a + b;
                v[j+h] = a - b;
            }
        }
    }
    if (n == 1536)
        scalar_paley(v);
    return true;
}

#if HAVE_VECTOR_CODE
static AVX void vector_paley(int32_t *v)
{
    for (size_t i = 0; i < 128; i += 16) {
        __m512i col[12];
        for (size_t j = 0; j < 12; ++j)
            col[j] = _mm512_loadu_si512(v+128*j+i);
        for (size_t row = 0; row < 12; ++row) {
            __m512i sum = col[0];
            for (size_t j = 1; j < 12; ++j) {
                sum = paley[row][j] == 1 ? _mm512_add_epi32(sum, col[j])
                                         : _mm512_sub_epi32(sum, col[j]);
            }
            _mm512_storeu_si512(v+128*row+i, sum);
        }
    }
}

/* Swap partners within a register, add in the lower lane of each pair
 * and subtract the upper lane from its partner in the upper lane. */
static AVX inline __m512i pair(__m512i a, __m512i swapped, __mmask16 upper)
{
    return _mm512_mask_sub_epi32(_mm512_add_epi32(a, swapped), upper, swapped, a);
}

static AVX bool vector_fwht(int32_t *v, const int32_t *signs, size_t n,
                            size_t width, int32_t limit)
{
    /* The only short vectors are the entire transforms at n=2,4,8. */
    __mmask16 active = n < 16 ? (__mmask16)((1u << n) - 1u) : 0xffff;
    __mmask16 bad = 0;
    for (size_t i = 0; i < n; i += 16) {
        __m512i x = _mm512_maskz_loadu_epi32(active, v+i);
        /* Unsigned comparison also rejects the magnitude 2^31. */
        bad |= _mm512_cmpgt_epu32_mask(_mm512_abs_epi32(x), _mm512_set1_epi32(limit));
        if (signs) {
            __m512i s = _mm512_maskz_loadu_epi32(active, signs+i);
            bad |= active & _mm512_cmpneq_epi32_mask(_mm512_abs_epi32(s), _mm512_set1_epi32(1));
        }
    }
    if (bad)
        return false;

    for (size_t i = 0; i < n; i += 16) {
        __m512i x = _mm512_maskz_loadu_epi32(active, v+i);
        if (signs)
            x = _mm512_mullo_epi32(x, _mm512_maskz_loadu_epi32(active, signs+i));
        x = pair(x, _mm512_shuffle_epi32(x, 0xb1), 0xaaaa);
        x = pair(x, _mm512_shuffle_epi32(x, 0x4e), 0xcccc);
        x = pair(x, _mm512_shuffle_i32x4(x, x, 0xb1), 0xf0f0);
        x = pair(x, _mm512_shuffle_i32x4(x, x, 0x4e), 0xff00);
        _mm512_mask_storeu_epi32(v+i, active, x);
    }

    for (size_t h = 16; h < width; h *= 2) {
        for (size_t i = 0; i < n; i += 2*h) {
            for (size_t j = i; j < i+h; j += 16) {
                __m512i a = _mm512_loadu_si512(v+j);
                __m512i b = _mm512_loadu_si512(v+j+h);
                _mm512_storeu_si512(v+j, _mm512_add_epi32(a, b));
                _mm512_storeu_si512(v+j+h, _mm512_sub_epi32(a, b));
            }
        }
    }
    if (n == 1536)
        vector_paley(v);
    return true;
}
#endif

bool fwht(int32_t *v, const int32_t *signs, size_t n, bool vector)
{
    if (!v || n < 2 || n > 8192 || (n != 1536 && (n & (n-1)) != 0))
        return false;
    if (signs && ((uintptr_t)v - (uintptr_t)signs < n * sizeof(*v) ||
                  (uintptr_t)signs - (uintptr_t)v < n * sizeof(*v)))
        return false;
    size_t width = n == 1536 ? 128 : n;
    int32_t limit = INT32_MAX / (int32_t)n;
    if (!vector)
        return scalar_fwht(v, signs, n, width, limit);
#if HAVE_VECTOR_CODE
    if (fwht_avx512())
        return vector_fwht(v, signs, n, width, limit);
#endif
    return false;
}
