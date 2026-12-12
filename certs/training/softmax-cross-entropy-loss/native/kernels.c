#include "kernels.h"

static int64_t maximum(const int64_t *z, size_t n)
{
    int64_t m = -RANGE;
    for (size_t i = 0; i < n; ++i)
        if (z[i] > m)
            m = z[i];
    return m;
}

static int64_t partition(const int64_t *z, size_t n, int64_t m)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += INT64_C(1) << (SCALE + z[i] - m);
    return sum;
}

/* target is relative to the start of this tile and may lie outside it. */
static void gradient(const int64_t *z, size_t n, int64_t m, int64_t sum,
                     int64_t target, int64_t *out)
{
    for (size_t i = 0; i < n; ++i) {
        int64_t weight = INT64_C(1) << (SCALE + z[i] - m);
        out[i] += weight - (target == (int64_t)i ? sum : 0);
    }
}

static int64_t masked(const int64_t *label, const int64_t *values, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i)
        if (label[i] != IGNORE)
            sum += values ? values[i] : 1;
    return sum;
}

static const struct kernels scalar = {
    "scalar", maximum, partition, gradient, masked
};

#if defined(__x86_64__)
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

AVX2 static inline __m256i load4(const int64_t *p)
{
    return _mm256_loadu_si256((const __m256i_u *)p);
}

AVX2 static inline int64_t sum4(__m256i v)
{
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
    return _mm_cvtsi128_si64(s) + _mm_extract_epi64(s, 1);
}

AVX2 static int64_t maximum4(const int64_t *z, size_t n)
{
    __m256i best = _mm256_set1_epi64x(-RANGE);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i v = load4(z + i);
        best = _mm256_blendv_epi8(best, v, _mm256_cmpgt_epi64(v, best));
    }
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i_u *)lanes, best);
    int64_t top = maximum(lanes, 4), tail = maximum(z + i, n - i);
    return top > tail ? top : tail;
}

AVX2 static inline __m256i weights4(const int64_t *z, int64_t m)
{
    __m256i shifts = _mm256_add_epi64(load4(z), _mm256_set1_epi64x(SCALE - m));
    return _mm256_sllv_epi64(_mm256_set1_epi64x(1), shifts);
}

AVX2 static int64_t partition4(const int64_t *z, size_t n, int64_t m)
{
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4)
        acc = _mm256_add_epi64(acc, weights4(z + i, m));
    return sum4(acc) + partition(z + i, n - i, m);
}

AVX2 static void gradient4(const int64_t *z, size_t n, int64_t m, int64_t sum,
                          int64_t target, int64_t *out)
{
    __m256i pos = _mm256_set_epi64x(3, 2, 1, 0);
    __m256i t = _mm256_set1_epi64x(target), s = _mm256_set1_epi64x(sum);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i ded = _mm256_and_si256(s, _mm256_cmpeq_epi64(pos, t));
        __m256i g = _mm256_sub_epi64(weights4(z + i, m), ded);
        _mm256_storeu_si256((__m256i_u *)(out + i), _mm256_add_epi64(load4(out + i), g));
        pos = _mm256_add_epi64(pos, _mm256_set1_epi64x(4));
    }
    gradient(z + i, n - i, m, sum, target - (int64_t)i, out + i);
}

AVX2 static int64_t masked4(const int64_t *label, const int64_t *values, size_t n)
{
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i skip = _mm256_cmpeq_epi64(load4(label + i), _mm256_set1_epi64x(IGNORE));
        __m256i v = values ? load4(values + i) : _mm256_set1_epi64x(1);
        acc = _mm256_add_epi64(acc, _mm256_andnot_si256(skip, v));
    }
    return sum4(acc) + masked(label + i, values ? values + i : NULL, n - i);
}

AVX512 static int64_t maximum8(const int64_t *z, size_t n)
{
    __m512i best = _mm512_set1_epi64(-RANGE);
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        best = _mm512_max_epi64(best, _mm512_loadu_si512(z + i));
    int64_t top = _mm512_reduce_max_epi64(best), tail = maximum(z + i, n - i);
    return top > tail ? top : tail;
}

AVX512 static inline __m512i weights8(const int64_t *z, int64_t m)
{
    __m512i shifts = _mm512_add_epi64(_mm512_loadu_si512(z), _mm512_set1_epi64(SCALE - m));
    return _mm512_sllv_epi64(_mm512_set1_epi64(1), shifts);
}

AVX512 static int64_t partition8(const int64_t *z, size_t n, int64_t m)
{
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm512_add_epi64(acc, weights8(z + i, m));
    return _mm512_reduce_add_epi64(acc) + partition(z + i, n - i, m);
}

AVX512 static void gradient8(const int64_t *z, size_t n, int64_t m, int64_t sum,
                            int64_t target, int64_t *out)
{
    __m512i pos = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
    __m512i t = _mm512_set1_epi64(target), s = _mm512_set1_epi64(sum);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __mmask8 hit = _mm512_cmpeq_epi64_mask(pos, t);
        __m512i w = weights8(z + i, m);
        __m512i g = _mm512_mask_sub_epi64(w, hit, w, s);
        _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(out + i), g));
        pos = _mm512_add_epi64(pos, _mm512_set1_epi64(8));
    }
    gradient(z + i, n - i, m, sum, target - (int64_t)i, out + i);
}

AVX512 static int64_t masked8(const int64_t *label, const int64_t *values, size_t n)
{
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __mmask8 live = _mm512_cmpneq_epi64_mask(_mm512_loadu_si512(label + i),
                                                  _mm512_set1_epi64(IGNORE));
        __m512i v = values ? _mm512_loadu_si512(values + i) : _mm512_set1_epi64(1);
        acc = _mm512_mask_add_epi64(acc, live, acc, v);
    }
    return _mm512_reduce_add_epi64(acc) + masked(label + i, values ? values + i : NULL, n - i);
}

static const struct kernels avx2 = {
    "avx2", maximum4, partition4, gradient4, masked4
};
static const struct kernels avx512 = {
    "avx512f", maximum8, partition8, gradient8, masked8
};
#endif

size_t available(const struct kernels *engines[MAX_ENGINES])
{
    size_t count = 0;
    engines[count++] = &scalar;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = &avx2;
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = &avx512;
#endif
    return count;
}
