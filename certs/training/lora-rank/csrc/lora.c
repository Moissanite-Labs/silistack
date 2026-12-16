#include "lora.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(LORA_NO_SIMD)
#include <immintrin.h>
#define SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#else
#define SIMD 0
#endif

static int matrix_fits(size_t m, size_t n, size_t bytes)
{
    return m && n && m <= INT32_MAX && n <= INT32_MAX &&
           m <= PTRDIFF_MAX / bytes / n;
}

static int valid_shape(size_t m, size_t n, size_t r)
{
    return matrix_fits(m, n, sizeof(int8_t)) &&
           matrix_fits(r, n, sizeof(int16_t)) &&
           matrix_fits(m, r, sizeof(int32_t)) &&
           m <= PTRDIFF_MAX / sizeof(int64_t) &&
           r <= PTRDIFF_MAX / sizeof(int64_t);
}

static int64_t abs_sum(size_t n, const int16_t *x)
{
    int64_t sum = 0;
    for (size_t j = 0; j < n; ++j)
        sum += x[j] < 0 ? -(int64_t)x[j] : x[j];
    return sum;
}

/* Divide down the limit to avoid overflow in the bound itself. Try the
 * full type ranges first to avoid scanning factors unnecessarily. A*x
 * independently fits since n * 2^30 < 2^61. */
static int in_range(size_t m, size_t n, size_t r, const int16_t *a,
                    const int32_t *b, int64_t sum)
{
    int64_t limit = INT64_MAX / (sum ? sum : 1);
    if (limit < 128)
        return 0;
    int64_t cap = (limit - 128) / (int64_t)r;
    if (cap >= (INT64_C(1) << 46))
        return 1;
    int64_t max_b = 0, max_a = 0;
    for (size_t i = 0; i < m * r; ++i) {
        int64_t mag = b[i] < 0 ? -(int64_t)b[i] : b[i];
        if (mag > max_b)
            max_b = mag;
    }
    if (max_b * 32768 <= cap)
        return 1;
    for (size_t i = 0; i < r * n; ++i) {
        int64_t mag = a[i] < 0 ? -(int64_t)a[i] : a[i];
        if (mag > max_a)
            max_a = mag;
    }
    return max_a * max_b <= cap;
}

static int64_t base_dot(size_t n, const int8_t *w, const int16_t *x)
{
    int64_t sum = 0;
    for (size_t j = 0; j < n; ++j)
        sum += (int64_t)w[j] * x[j];
    return sum;
}

static int64_t a_dot(size_t n, const int16_t *a, const int16_t *x)
{
    int64_t sum = 0;
    for (size_t j = 0; j < n; ++j)
        sum += (int64_t)a[j] * x[j];
    return sum;
}

static int64_t b_dot(size_t r, const int32_t *b, const int64_t *ax)
{
    int64_t sum = 0;
    for (size_t k = 0; k < r; ++k)
        sum += (int64_t)b[k] * ax[k];
    return sum;
}

static int dense_dot(size_t n, const int64_t *d, const int16_t *x,
                     int64_t limit, int64_t *out)
{
    int64_t sum = 0;
    for (size_t j = 0; j < n; ++j) {
        if (d[j] > limit || d[j] < -limit)
            return LORA_RANGE;
        sum += d[j] * x[j];
    }
    *out = sum;
    return LORA_OK;
}

#if SIMD
static AVX2 int64_t sum4(__m256i v)
{
    __m128i pair = _mm_add_epi64(_mm256_castsi256_si128(v),
                                 _mm256_extracti128_si256(v, 1));
    return _mm_cvtsi128_si64(pair) + _mm_extract_epi64(pair, 1);
}

static AVX2 __m256i widen8(__m256i v)
{
    return _mm256_add_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)),
                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
}

/* Split two's complement operands into unsigned halves. Only the low
 * 64 bits of lo*lo + ((lo*hi + hi*lo) << 32) are needed for a signed
 * product known to fit. Vector integer operations wrap by definition. */
static AVX2 __m256i mul4(__m256i u, __m256i v)
{
    __m256i cross = _mm256_add_epi64(_mm256_mul_epu32(u, _mm256_srli_epi64(v, 32)),
                                     _mm256_mul_epu32(v, _mm256_srli_epi64(u, 32)));
    return _mm256_add_epi64(_mm256_mul_epu32(u, v), _mm256_slli_epi64(cross, 32));
}

static AVX2 int64_t base_dot2(size_t n, const int8_t *w, const int16_t *x)
{
    size_t j = 0;
    __m256i sum = _mm256_setzero_si256();
    while (n - j >= 16) {
        /* Each lane receives at most 128 pairs of products up to 2^22. */
        size_t stop = j + (n - j < 2048 ? n - j : 2048);
        __m256i tile = _mm256_setzero_si256();
        for (; j + 16 <= stop; j += 16) {
            __m256i u = _mm256_cvtepi8_epi16(_mm_loadu_si128((const void *)(w + j)));
            __m256i v = _mm256_loadu_si256((const void *)(x + j));
            tile = _mm256_add_epi32(tile, _mm256_madd_epi16(u, v));
        }
        sum = _mm256_add_epi64(sum, widen8(tile));
    }
    return sum4(sum) + base_dot(n - j, w + j, x + j);
}

static AVX2 int64_t a_dot2(size_t n, const int16_t *a, const int16_t *x)
{
    size_t j = 0;
    __m256i sum = _mm256_setzero_si256();
    for (; j + 8 <= n; j += 8) {
        /* Pairwise 16-bit multiply-add can overflow for two minimum pairs. */
        __m256i u = _mm256_cvtepi16_epi32(_mm_loadu_si128((const void *)(a + j)));
        __m256i v = _mm256_cvtepi16_epi32(_mm_loadu_si128((const void *)(x + j)));
        sum = _mm256_add_epi64(sum, widen8(_mm256_mullo_epi32(u, v)));
    }
    return sum4(sum) + a_dot(n - j, a + j, x + j);
}

static AVX2 int64_t b_dot2(size_t r, const int32_t *b, const int64_t *ax)
{
    size_t k = 0;
    __m256i sum = _mm256_setzero_si256();
    for (; k + 4 <= r; k += 4) {
        __m256i u = _mm256_cvtepi32_epi64(_mm_loadu_si128((const void *)(b + k)));
        __m256i v = _mm256_loadu_si256((const void *)(ax + k));
        sum = _mm256_add_epi64(sum, mul4(u, v));
    }
    return sum4(sum) + b_dot(r - k, b + k, ax + k);
}

static AVX2 int dense_dot2(size_t n, const int64_t *d, const int16_t *x,
                           int64_t limit, int64_t *out)
{
    size_t j = 0;
    __m256i sum = _mm256_setzero_si256(), bad = _mm256_setzero_si256();
    __m256i hi = _mm256_set1_epi64x(limit), lo = _mm256_set1_epi64x(-limit);
    for (; j + 4 <= n; j += 4) {
        __m256i u = _mm256_loadu_si256((const void *)(d + j));
        __m256i v = _mm256_cvtepi16_epi64(_mm_loadl_epi64((const void *)(x + j)));
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_cmpgt_epi64(u, hi),
                                                  _mm256_cmpgt_epi64(lo, u)));
        sum = _mm256_add_epi64(sum, mul4(u, v));
    }
    /* Check before any signed scalar reduction. */
    if (!_mm256_testz_si256(bad, bad) || dense_dot(n - j, d + j, x + j, limit, out))
        return LORA_RANGE;
    *out += sum4(sum);
    return LORA_OK;
}

static AVX512 __m512i widen16(__m512i v)
{
    __m512i even = _mm512_srai_epi64(_mm512_slli_epi64(v, 32), 32);
    return _mm512_add_epi64(even, _mm512_srai_epi64(v, 32));
}

static AVX512 __m512i mul8(__m512i u, __m512i v)
{
    __m512i cross = _mm512_add_epi64(_mm512_mul_epu32(u, _mm512_srli_epi64(v, 32)),
                                     _mm512_mul_epu32(v, _mm512_srli_epi64(u, 32)));
    return _mm512_add_epi64(_mm512_mul_epu32(u, v), _mm512_slli_epi64(cross, 32));
}

static AVX512 int64_t base_dot512(size_t n, const int8_t *w, const int16_t *x)
{
    size_t j = 0;
    __m512i sum = _mm512_setzero_si512();
    while (n - j >= 16) {
        /* Each lane receives at most 256 products up to 2^22. */
        size_t stop = j + (n - j < 4096 ? n - j : 4096);
        __m512i tile = _mm512_setzero_si512();
        for (; j + 16 <= stop; j += 16) {
            __m512i u = _mm512_cvtepi8_epi32(_mm_loadu_si128((const void *)(w + j)));
            __m512i v = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const void *)(x + j)));
            tile = _mm512_add_epi32(tile, _mm512_mullo_epi32(u, v));
        }
        sum = _mm512_add_epi64(sum, widen16(tile));
    }
    return _mm512_reduce_add_epi64(sum) + base_dot(n - j, w + j, x + j);
}

static AVX512 int64_t a_dot512(size_t n, const int16_t *a, const int16_t *x)
{
    size_t j = 0;
    __m512i sum = _mm512_setzero_si512();
    for (; j + 16 <= n; j += 16) {
        __m512i u = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const void *)(a + j)));
        __m512i v = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const void *)(x + j)));
        sum = _mm512_add_epi64(sum, widen16(_mm512_mullo_epi32(u, v)));
    }
    return _mm512_reduce_add_epi64(sum) + a_dot(n - j, a + j, x + j);
}

static AVX512 int64_t b_dot512(size_t r, const int32_t *b, const int64_t *ax)
{
    size_t k = 0;
    __m512i sum = _mm512_setzero_si512();
    for (; k + 8 <= r; k += 8) {
        __m512i u = _mm512_cvtepi32_epi64(_mm256_loadu_si256((const void *)(b + k)));
        __m512i v = _mm512_loadu_si512(ax + k);
        sum = _mm512_add_epi64(sum, mul8(u, v));
    }
    return _mm512_reduce_add_epi64(sum) + b_dot(r - k, b + k, ax + k);
}

static AVX512 int dense_dot512(size_t n, const int64_t *d, const int16_t *x,
                               int64_t limit, int64_t *out)
{
    size_t j = 0;
    __m512i sum = _mm512_setzero_si512();
    __m512i hi = _mm512_set1_epi64(limit), lo = _mm512_set1_epi64(-limit);
    __mmask8 bad = 0;
    for (; j + 8 <= n; j += 8) {
        __m512i u = _mm512_loadu_si512(d + j);
        __m512i v = _mm512_cvtepi16_epi64(_mm_loadu_si128((const void *)(x + j)));
        bad |= _mm512_cmpgt_epi64_mask(u, hi) | _mm512_cmpgt_epi64_mask(lo, u);
        sum = _mm512_add_epi64(sum, mul8(u, v));
    }
    if (bad || dense_dot(n - j, d + j, x + j, limit, out))
        return LORA_RANGE;
    *out += _mm512_reduce_add_epi64(sum);
    return LORA_OK;
}
#endif

struct kernels {
    int64_t (*base)(size_t, const int8_t *, const int16_t *);
    int64_t (*a)(size_t, const int16_t *, const int16_t *);
    int64_t (*b)(size_t, const int32_t *, const int64_t *);
    int (*dense)(size_t, const int64_t *, const int16_t *, int64_t, int64_t *);
};

static const struct kernels *select_kernels(int isa)
{
    static const struct kernels scalar = {base_dot, a_dot, b_dot, dense_dot};
#if SIMD
    static const struct kernels avx2 = {base_dot2, a_dot2, b_dot2, dense_dot2};
    static const struct kernels avx512 = {base_dot512, a_dot512, b_dot512, dense_dot512};
    if ((isa == LORA_AUTO || isa == LORA_AVX512F) && __builtin_cpu_supports("avx512f"))
        return &avx512;
    if ((isa == LORA_AUTO || isa == LORA_AVX2) && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    return isa == LORA_AUTO || isa == LORA_SCALAR ? &scalar : NULL;
}

int lora_available(int isa)
{
    return select_kernels(isa) != NULL;
}

int lora_fused(int isa, size_t m, size_t n, size_t r, const int8_t *w,
               const int16_t *a, const int32_t *b, const int16_t *x,
               int64_t *y, int64_t *scratch)
{
    if (!valid_shape(m, n, r) || !w || !a || !b || !x || !y || !scratch)
        return LORA_INVALID;
    const struct kernels *ops = select_kernels(isa);
    if (!ops)
        return LORA_UNAVAILABLE;
    if (!in_range(m, n, r, a, b, abs_sum(n, x)))
        return LORA_RANGE;

    for (size_t k = 0; k < r; ++k)
        scratch[k] = ops->a(n, a + k * n, x);
    for (size_t i = 0; i < m; ++i)
        y[i] = ops->base(n, w + i * n, x) + ops->b(r, b + i * r, scratch);
    return LORA_OK;
}

int lora_dense(int isa, size_t m, size_t n, const int64_t *merged,
               const int16_t *x, int64_t *y)
{
    if (!matrix_fits(m, n, sizeof(int64_t)) || !merged || !x || !y)
        return LORA_INVALID;
    const struct kernels *ops = select_kernels(isa);
    if (!ops)
        return LORA_UNAVAILABLE;
    int64_t sum = abs_sum(n, x);
    if (!sum) {
        for (size_t i = 0; i < m; ++i)
            y[i] = 0;
        return LORA_OK;
    }
    int64_t limit = INT64_MAX / sum;
    for (size_t i = 0; i < m; ++i) {
        int status = ops->dense(n, merged + i * n, x, limit, y + i);
        if (status)
            return status;
    }
    return LORA_OK;
}

int lora_merge(size_t m, size_t n, size_t r, const int8_t *w,
               const int16_t *a, const int32_t *b, int64_t *merged)
{
    if (!valid_shape(m, n, r) || !matrix_fits(m, n, sizeof(int64_t)) ||
        !w || !a || !b || !merged)
        return LORA_INVALID;
    if (!in_range(m, n, r, a, b, 1))
        return LORA_RANGE;

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j)
            merged[i * n + j] = w[i * n + j];
        for (size_t k = 0; k < r; ++k)
            for (size_t j = 0; j < n; ++j)
                merged[i * n + j] += (int64_t)b[i * r + k] * a[k * n + j];
    }
    return LORA_OK;
}

int lora_verify(size_t m, size_t n, size_t r, const int8_t *w,
                const int16_t *a, const int32_t *b, const int16_t *x,
                const int64_t *expected)
{
    if (!valid_shape(m, n, r) || !w || !a || !b || !x || !expected)
        return LORA_INVALID;
    if (!in_range(m, n, r, a, b, abs_sum(n, x)))
        return LORA_RANGE;

    for (size_t i = 0; i < m; ++i) {
        int64_t sum = 0;
        for (size_t j = 0; j < n; ++j) {
            int64_t weight = w[i * n + j];
            for (size_t k = 0; k < r; ++k)
                weight += (int64_t)a[k * n + j] * b[i * r + k];
            sum += weight * x[j];
        }
        if (sum != expected[i])
            return LORA_MISMATCH;
    }
    return LORA_OK;
}
