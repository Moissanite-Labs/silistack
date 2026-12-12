#include "kernels.h"

#include <string.h>

static void merge_scalar(size_t n, int64_t *num, int64_t *z,
                         const int64_t *delta_num, const int64_t *delta_z)
{
    for (size_t i = 0; i < n; ++i) {
        num[i] += delta_num[i];
        z[i] += delta_z[i];
    }
}

/* Count pairs with k >= lo, k <= q < hi via T(hi-lo). The four corners
 * of a rectangle then cancel the excess queries and keys. */
static int64_t triangle(int64_t length)
{
    return length > 0 ? length * (length + 1) / 2 : 0;
}

static void mask_scalar(size_t n, int64_t *count,
                        const int64_t *q0, const int64_t *q1,
                        const int64_t *k0, const int64_t *k1)
{
    for (size_t i = 0; i < n; ++i) {
        int64_t from_lo = triangle(q1[i] - k0[i]) - triangle(q0[i] - k0[i]);
        int64_t from_hi = triangle(q1[i] - k1[i]) - triangle(q0[i] - k1[i]);
        count[i] = from_lo - from_hi;
    }
}

static void work_scalar(size_t n, int64_t *contig2, int64_t *zigzag2, int64_t *striped2,
                        const int64_t *p, const int64_t *rank, const int64_t *b)
{
    for (size_t i = 0; i < n; ++i) {
        int64_t first = 2 * rank[i] + 1;
        int64_t last = 2 * (2 * p[i] - 1 - rank[i]) + 1;
        int64_t half = b[i] / 2;
        contig2[i] = first * b[i] * b[i];
        zigzag2[i] = first * half * half + last * half * half;
        striped2[i] = (2 * (rank[i] + 1) + (b[i] - 1) * p[i]) * b[i];
    }
}

static void margin_scalar(size_t n, int64_t *out, const int64_t *b, const int64_t *d,
                          const int64_t *dkv, const int64_t *bytes,
                          const int64_t *bw, const int64_t *rate)
{
    for (size_t i = 0; i < n; ++i) {
        out[i] = 2 * b[i] * d[i] * bw[i] - dkv[i] * bytes[i] * rate[i];
    }
}

static const Kernels scalar = {
    "scalar", merge_scalar, mask_scalar, work_scalar, margin_scalar
};

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define RING_SIMD
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))

/* mul_epu32 multiplies the low 32 bits in each 64-bit lane to a full
 * 64-bit product. Triangle arguments are <= 2^30. For rank work, multiply
 * by one block length first, keeping each intermediate factor <= 2*p*b.
 * The only wider input factors are the two rates, split below. */

static inline AVX2 __m256i load4(const int64_t *a)
{
    return _mm256_loadu_si256((const __m256i_u *)a);
}

static inline AVX2 void store4(int64_t *a, __m256i v)
{
    _mm256_storeu_si256((__m256i_u *)a, v);
}

static AVX2 void merge4(size_t n, int64_t *num, int64_t *z,
                        const int64_t *delta_num, const int64_t *delta_z)
{
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        store4(num + i, _mm256_add_epi64(load4(num + i), load4(delta_num + i)));
        store4(z + i, _mm256_add_epi64(load4(z + i), load4(delta_z + i)));
    }
    if (i < n)
        merge_scalar(n - i, num + i, z + i, delta_num + i, delta_z + i);
}

static inline AVX2 __m256i triangle4(__m256i length)
{
    __m256i positive = _mm256_cmpgt_epi64(length, _mm256_setzero_si256());
    __m256i x = _mm256_and_si256(positive, length);
    __m256i next = _mm256_add_epi64(x, _mm256_set1_epi64x(1));
    return _mm256_srli_epi64(_mm256_mul_epu32(x, next), 1);
}

static AVX2 void mask4(size_t n, int64_t *count,
                       const int64_t *q0, const int64_t *q1,
                       const int64_t *k0, const int64_t *k1)
{
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        __m256i a = load4(q0 + i), b = load4(q1 + i);
        __m256i c = load4(k0 + i), d = load4(k1 + i);
        __m256i lo = _mm256_sub_epi64(triangle4(_mm256_sub_epi64(b, c)),
                                      triangle4(_mm256_sub_epi64(a, c)));
        __m256i hi = _mm256_sub_epi64(triangle4(_mm256_sub_epi64(b, d)),
                                      triangle4(_mm256_sub_epi64(a, d)));
        store4(count + i, _mm256_sub_epi64(lo, hi));
    }
    if (i < n)
        mask_scalar(n - i, count + i, q0 + i, q1 + i, k0 + i, k1 + i);
}

static AVX2 void work4(size_t n, int64_t *contig2, int64_t *zigzag2, int64_t *striped2,
                       const int64_t *p, const int64_t *rank, const int64_t *b)
{
    const __m256i one = _mm256_set1_epi64x(1);
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        __m256i width = load4(b + i), ranks = load4(p + i);
        __m256i first = _mm256_add_epi64(_mm256_slli_epi64(load4(rank + i), 1), one);
        __m256i last = _mm256_sub_epi64(_mm256_slli_epi64(ranks, 2), first);
        __m256i half = _mm256_srli_epi64(width, 1);
        __m256i both = _mm256_add_epi64(_mm256_mul_epu32(first, half),
                                        _mm256_mul_epu32(last, half));
        __m256i stride = _mm256_mul_epu32(_mm256_sub_epi64(width, one), ranks);
        __m256i ends = _mm256_add_epi64(_mm256_add_epi64(first, one), stride);
        store4(contig2 + i, _mm256_mul_epu32(_mm256_mul_epu32(first, width), width));
        store4(zigzag2 + i, _mm256_mul_epu32(both, half));
        store4(striped2 + i, _mm256_mul_epu32(ends, width));
    }
    if (i < n)
        work_scalar(n - i, contig2 + i, zigzag2 + i, striped2 + i, p + i, rank + i, b + i);
}

static inline AVX2 __m256i scale4(__m256i factor, __m256i rate)
{
    __m256i hi = _mm256_mul_epu32(factor, _mm256_srli_epi64(rate, 32));
    return _mm256_add_epi64(_mm256_mul_epu32(factor, rate), _mm256_slli_epi64(hi, 32));
}

static AVX2 void margin4(size_t n, int64_t *out, const int64_t *b, const int64_t *d,
                         const int64_t *dkv, const int64_t *bytes,
                         const int64_t *bw, const int64_t *rate)
{
    size_t i = 0;
    for (; n - i >= 4; i += 4) {
        __m256i lhs = _mm256_slli_epi64(_mm256_mul_epu32(load4(b + i), load4(d + i)), 1);
        __m256i rhs = _mm256_mul_epu32(load4(dkv + i), load4(bytes + i));
        store4(out + i, _mm256_sub_epi64(scale4(lhs, load4(bw + i)),
                                         scale4(rhs, load4(rate + i))));
    }
    if (i < n)
        margin_scalar(n - i, out + i, b + i, d + i, dkv + i, bytes + i, bw + i, rate + i);
}

static const Kernels avx2 = {"avx2", merge4, mask4, work4, margin4};

static AVX512F void merge8(size_t n, int64_t *num, int64_t *z,
                           const int64_t *delta_num, const int64_t *delta_z)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i num8 = _mm512_add_epi64(_mm512_loadu_si512(num + i),
                                        _mm512_loadu_si512(delta_num + i));
        __m512i z8 = _mm512_add_epi64(_mm512_loadu_si512(z + i),
                                      _mm512_loadu_si512(delta_z + i));
        _mm512_storeu_si512(num + i, num8);
        _mm512_storeu_si512(z + i, z8);
    }
    if (i < n)
        merge_scalar(n - i, num + i, z + i, delta_num + i, delta_z + i);
}

static inline AVX512F __m512i triangle8(__m512i length)
{
    __m512i x = _mm512_max_epi64(_mm512_setzero_si512(), length);
    __m512i next = _mm512_add_epi64(x, _mm512_set1_epi64(1));
    return _mm512_srli_epi64(_mm512_mul_epu32(x, next), 1);
}

static AVX512F void mask8(size_t n, int64_t *count,
                          const int64_t *q0, const int64_t *q1,
                          const int64_t *k0, const int64_t *k1)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i a = _mm512_loadu_si512(q0 + i), b = _mm512_loadu_si512(q1 + i);
        __m512i c = _mm512_loadu_si512(k0 + i), d = _mm512_loadu_si512(k1 + i);
        __m512i lo = _mm512_sub_epi64(triangle8(_mm512_sub_epi64(b, c)),
                                      triangle8(_mm512_sub_epi64(a, c)));
        __m512i hi = _mm512_sub_epi64(triangle8(_mm512_sub_epi64(b, d)),
                                      triangle8(_mm512_sub_epi64(a, d)));
        _mm512_storeu_si512(count + i, _mm512_sub_epi64(lo, hi));
    }
    if (i < n)
        mask_scalar(n - i, count + i, q0 + i, q1 + i, k0 + i, k1 + i);
}

static AVX512F void work8(size_t n, int64_t *contig2, int64_t *zigzag2, int64_t *striped2,
                          const int64_t *p, const int64_t *rank, const int64_t *b)
{
    const __m512i one = _mm512_set1_epi64(1);
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i width = _mm512_loadu_si512(b + i), ranks = _mm512_loadu_si512(p + i);
        __m512i twice_r = _mm512_slli_epi64(_mm512_loadu_si512(rank + i), 1);
        __m512i first = _mm512_add_epi64(twice_r, one);
        __m512i last = _mm512_sub_epi64(_mm512_slli_epi64(ranks, 2), first);
        __m512i half = _mm512_srli_epi64(width, 1);
        __m512i both = _mm512_add_epi64(_mm512_mul_epu32(first, half),
                                        _mm512_mul_epu32(last, half));
        __m512i stride = _mm512_mul_epu32(_mm512_sub_epi64(width, one), ranks);
        __m512i ends = _mm512_add_epi64(_mm512_add_epi64(first, one), stride);
        __m512i area = _mm512_mul_epu32(_mm512_mul_epu32(first, width), width);
        _mm512_storeu_si512(contig2 + i, area);
        _mm512_storeu_si512(zigzag2 + i, _mm512_mul_epu32(both, half));
        _mm512_storeu_si512(striped2 + i, _mm512_mul_epu32(ends, width));
    }
    if (i < n)
        work_scalar(n - i, contig2 + i, zigzag2 + i, striped2 + i, p + i, rank + i, b + i);
}

static inline AVX512F __m512i scale8(__m512i factor, __m512i rate)
{
    __m512i hi = _mm512_mul_epu32(factor, _mm512_srli_epi64(rate, 32));
    return _mm512_add_epi64(_mm512_mul_epu32(factor, rate), _mm512_slli_epi64(hi, 32));
}

static AVX512F void margin8(size_t n, int64_t *out, const int64_t *b, const int64_t *d,
                            const int64_t *dkv, const int64_t *bytes,
                            const int64_t *bw, const int64_t *rate)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i bd = _mm512_mul_epu32(_mm512_loadu_si512(b + i), _mm512_loadu_si512(d + i));
        __m512i size = _mm512_mul_epu32(_mm512_loadu_si512(dkv + i),
                                        _mm512_loadu_si512(bytes + i));
        __m512i lhs = scale8(_mm512_slli_epi64(bd, 1), _mm512_loadu_si512(bw + i));
        __m512i rhs = scale8(size, _mm512_loadu_si512(rate + i));
        _mm512_storeu_si512(out + i, _mm512_sub_epi64(lhs, rhs));
    }
    if (i < n)
        margin_scalar(n - i, out + i, b + i, d + i, dkv + i, bytes + i, bw + i, rate + i);
}

static const Kernels avx512f = {"avx512f", merge8, mask8, work8, margin8};
#endif

const Kernels *select_kernels(const char *name)
{
    if (name == NULL)
        return NULL;
    int automatic = strcmp(name, "auto") == 0;
#ifdef RING_SIMD
    if ((automatic || strcmp(name, avx512f.name) == 0) && __builtin_cpu_supports("avx512f"))
        return &avx512f;
    if ((automatic || strcmp(name, avx2.name) == 0) && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    return automatic || strcmp(name, scalar.name) == 0 ? &scalar : NULL;
}
