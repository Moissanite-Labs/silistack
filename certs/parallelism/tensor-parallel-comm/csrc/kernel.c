#include "kernel.h"

#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(TP_SCALAR_ONLY)
#define TP_X86
#include <immintrin.h>
#endif

/* The left operand of each call is one row of the local activation.
   Stride selects a column interval of the first matrix without a copy. */
typedef void (*row_fn)(size_t k, size_t n, size_t stride, const int32_t *a,
                       const int32_t *b, int64_t *out);
typedef void (*wide_fn)(size_t k, size_t n, size_t stride, const int64_t *a,
                        const int32_t *b, int64_t *out);
typedef void (*add_fn)(int64_t *dst, const int64_t *src, size_t count);
struct backend {
    row_fn row;
    wide_fn wide;
    add_fn add;
};

static void scalar_row(size_t k, size_t n, size_t stride, const int32_t *a,
                       const int32_t *b, int64_t *out) {
    for (size_t j = 0; j < n; ++j) {
        int64_t sum = 0;
        for (size_t t = 0; t < k; ++t)
            sum += (int64_t)a[t] * b[t * stride + j];
        out[j] = sum;
    }
}

static void scalar_wide(size_t k, size_t n, size_t stride, const int64_t *a,
                        const int32_t *b, int64_t *out) {
    for (size_t j = 0; j < n; ++j) {
        int64_t sum = 0;
        for (size_t t = 0; t < k; ++t)
            sum += a[t] * b[t * stride + j];
        out[j] = sum;
    }
}

static void scalar_add(int64_t *dst, const int64_t *src, size_t count) {
    for (size_t j = 0; j < count; ++j)
        dst[j] += src[j];
}

#ifdef TP_X86
/* Write a = signed_low(a) + 2^32 * high modulo 2^64. If the low word
   is negative as a signed integer, carry one into the high word. Only
   the low 32 bits of high*b survive its shift. The proven range makes
   the final low 64 bits the exact signed product. */
static int64_t high_word(int64_t a) {
    return (int64_t)(((uint64_t)a + (UINT64_C(1) << 31)) >> 32);
}

__attribute__((target("avx2")))
static void avx2_row(size_t k, size_t n, size_t stride, const int32_t *a,
                     const int32_t *b, int64_t *out) {
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        __m256i sum = _mm256_setzero_si256();
        for (size_t t = 0; t < k; ++t) {
            __m128i four = _mm_loadu_si128((const __m128i *)(b + t * stride + j));
            __m256i v = _mm256_cvtepi32_epi64(four);
            __m256i product = _mm256_mul_epi32(_mm256_set1_epi32(a[t]), v);
            sum = _mm256_add_epi64(sum, product);
        }
        _mm256_storeu_si256((__m256i *)(out + j), sum);
    }
    scalar_row(k, n - j, stride, a, b + j, out + j);
}

__attribute__((target("avx2")))
static void avx2_wide(size_t k, size_t n, size_t stride, const int64_t *a,
                      const int32_t *b, int64_t *out) {
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        __m256i sum = _mm256_setzero_si256();
        for (size_t t = 0; t < k; ++t) {
            __m128i four = _mm_loadu_si128((const __m128i *)(b + t * stride + j));
            __m256i v = _mm256_cvtepi32_epi64(four);
            __m256i low = _mm256_mul_epi32(_mm256_set1_epi64x(a[t]), v);
            __m256i high = _mm256_set1_epi64x(high_word(a[t]));
            __m256i upper = _mm256_slli_epi64(_mm256_mul_epu32(high, v), 32);
            sum = _mm256_add_epi64(sum, _mm256_add_epi64(low, upper));
        }
        _mm256_storeu_si256((__m256i *)(out + j), sum);
    }
    scalar_wide(k, n - j, stride, a, b + j, out + j);
}

__attribute__((target("avx2")))
static void avx2_add(int64_t *dst, const int64_t *src, size_t count) {
    size_t j = 0;
    for (; j + 4 <= count; j += 4) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(dst + j));
        __m256i b = _mm256_loadu_si256((const __m256i *)(src + j));
        _mm256_storeu_si256((__m256i *)(dst + j), _mm256_add_epi64(a, b));
    }
    scalar_add(dst + j, src + j, count - j);
}

__attribute__((target("avx512f")))
static void avx512_row(size_t k, size_t n, size_t stride, const int32_t *a,
                       const int32_t *b, int64_t *out) {
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        __m512i sum = _mm512_setzero_si512();
        for (size_t t = 0; t < k; ++t) {
            __m256i eight = _mm256_loadu_si256((const __m256i *)(b + t * stride + j));
            __m512i v = _mm512_cvtepi32_epi64(eight);
            __m512i product = _mm512_mul_epi32(_mm512_set1_epi32(a[t]), v);
            sum = _mm512_add_epi64(sum, product);
        }
        _mm512_storeu_si512(out + j, sum);
    }
    scalar_row(k, n - j, stride, a, b + j, out + j);
}

__attribute__((target("avx512f")))
static void avx512_wide(size_t k, size_t n, size_t stride, const int64_t *a,
                        const int32_t *b, int64_t *out) {
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        __m512i sum = _mm512_setzero_si512();
        for (size_t t = 0; t < k; ++t) {
            __m256i eight = _mm256_loadu_si256((const __m256i *)(b + t * stride + j));
            __m512i v = _mm512_cvtepi32_epi64(eight);
            __m512i low = _mm512_mul_epi32(_mm512_set1_epi64(a[t]), v);
            __m512i high = _mm512_set1_epi64(high_word(a[t]));
            __m512i upper = _mm512_slli_epi64(_mm512_mul_epu32(high, v), 32);
            sum = _mm512_add_epi64(sum, _mm512_add_epi64(low, upper));
        }
        _mm512_storeu_si512(out + j, sum);
    }
    scalar_wide(k, n - j, stride, a, b + j, out + j);
}

__attribute__((target("avx512f")))
static void avx512_add(int64_t *dst, const int64_t *src, size_t count) {
    size_t j = 0;
    for (; j + 8 <= count; j += 8) {
        __m512i a = _mm512_loadu_si512(dst + j);
        __m512i b = _mm512_loadu_si512(src + j);
        _mm512_storeu_si512(dst + j, _mm512_add_epi64(a, b));
    }
    scalar_add(dst + j, src + j, count - j);
}
#endif

static const struct backend *select_backend(int isa) {
    static const struct backend scalar = {scalar_row, scalar_wide, scalar_add};
#ifdef TP_X86
    static const struct backend avx2 = {avx2_row, avx2_wide, avx2_add};
    static const struct backend avx512 = {avx512_row, avx512_wide, avx512_add};
    if ((isa == TP_AUTO || isa == TP_AVX512F) && __builtin_cpu_supports("avx512f"))
        return &avx512;
    if ((isa == TP_AUTO || isa == TP_AVX2) && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    if (isa == TP_AUTO || isa == TP_SCALAR)
        return &scalar;
    return NULL;
}

int tp_supported(int isa) {
    return select_backend(isa) != NULL;
}

static int fits(size_t rows, size_t cols, size_t bytes) {
    return rows <= PTRDIFF_MAX / bytes / cols;
}

static void tree(add_fn add, size_t p, size_t len, int64_t *v) {
    size_t step = 1;
    for (; step < p; step *= 2) {
        for (size_t r = 0; r + step < p; r += 2 * step)
            add(v + r * len, v + (r + step) * len, len);
    }
    for (step /= 2; step > 0; step /= 2) {
        for (size_t r = 0; r + step < p; r += 2 * step)
            memcpy(v + (r + step) * len, v + r * len, len * sizeof(*v));
    }
}

static void ring(add_fn add, size_t p, size_t len, int64_t *v) {
    size_t width = len / p, extra = len % p;
    /* Chunk c begins at rank c. During each round the chunks are distinct,
       so an incoming update never overwrites an outgoing slice. */
    for (size_t step = 0; step < 2 * (p - 1); ++step) {
        size_t start = 0;
        for (size_t c = 0; c < p && start < len; ++c) {
            size_t count = width + (c < extra);
            size_t from = (c + step) % p, to = (from + 1) % p;
            int64_t *src = v + from * len + start;
            int64_t *dst = v + to * len + start;
            if (step < p - 1)
                add(dst, src, count);
            else
                memcpy(dst, src, count * sizeof(*v));
            start += count;
        }
    }
}

static void allreduce(add_fn add, int schedule, size_t p, size_t len, int64_t *v) {
    if (schedule == TP_RING) {
        ring(add, p, len, v);
    } else if (schedule == TP_TREE) {
        tree(add, p, len, v);
    } else {
        for (size_t r = 1; r < p; ++r)
            add(v, v + r * len, len);
        for (size_t r = 1; r < p; ++r)
            memcpy(v + r * len, v, len * sizeof(*v));
    }
}

int tp_reduce(int isa, int schedule, int p, int length, int64_t *values) {
    if (!values || p <= 0 || length <= 0 || schedule < TP_FLAT || schedule > TP_RING ||
        !fits(p, length, sizeof(*values)))
        return TP_INVALID;
    const struct backend *backend = select_backend(isa);
    if (!backend)
        return TP_UNSUPPORTED;
    /* Bound all subset sums before changing any lane, even for INT64_MIN. */
    for (int j = 0; j < length; ++j) {
        uint64_t budget = INT64_MAX;
        for (int r = 0; r < p; ++r) {
            int64_t x = values[(size_t)r * length + j];
            uint64_t magnitude = x < 0 ? 0 - (uint64_t)x : (uint64_t)x;
            if (magnitude > budget)
                return TP_RANGE;
            budget -= magnitude;
        }
    }
    allreduce(backend->add, schedule, p, length, values);
    return TP_OK;
}

static uint64_t max_magnitude(const int32_t *v, size_t len) {
    uint64_t peak = 0;
    for (size_t i = 0; i < len; ++i) {
        int64_t x = v[i];
        uint64_t magnitude = (uint64_t)(x < 0 ? -x : x);
        if (magnitude > peak)
            peak = magnitude;
    }
    return peak;
}

static int validate(int p, int m, int k, int h, int n, const int32_t *x,
                    const int32_t *w1, const int32_t *w2, const int64_t *out,
                    int *narrow) {
    if (!x || !w1 || !w2 || !out || p <= 0 || m <= 0 || k <= 0 || h < p || n <= 0 ||
        !fits(m, k, sizeof(*x)) || !fits(k, h, sizeof(*w1)) ||
        !fits(h, n, sizeof(*w2)) || !fits(m, h, sizeof(int64_t)) ||
        !fits(m, n, sizeof(*out)) || !fits(p, (size_t)m * n, sizeof(*out)))
        return TP_INVALID;
    /* The first product fits in 62 bits. Use division before multiplying
       by any other factor. The bounds cover all subsets of summands. */
    uint64_t first = max_magnitude(x, (size_t)m * k) * max_magnitude(w1, (size_t)k * h);
    if (first > (uint64_t)INT64_MAX / k)
        return TP_RANGE;
    uint64_t activation = first * k;
    uint64_t peak = max_magnitude(w2, (size_t)h * n);
    if (peak && activation > (uint64_t)INT64_MAX / h / peak)
        return TP_RANGE;
    if (narrow)
        *narrow = activation <= INT32_MAX;
    return TP_OK;
}

int tp_project(int isa, int schedule, int p, int m, int k, int h, int n,
               const int *widths, const int32_t *x, const int32_t *w1,
               const int32_t *w2, int64_t *out) {
    if (!widths || schedule < TP_FLAT || schedule > TP_RING)
        return TP_INVALID;
    const struct backend *backend = select_backend(isa);
    if (!backend)
        return TP_UNSUPPORTED;
    int narrow;
    int status = validate(p, m, k, h, n, x, w1, w2, out, &narrow);
    if (status != TP_OK)
        return status;
    int total = 0, widest = 0;
    for (int r = 0; r < p; ++r) {
        if (widths[r] <= 0 || widths[r] > h - total)
            return TP_INVALID;
        total += widths[r];
        if (widths[r] > widest)
            widest = widths[r];
    }
    if (total != h)
        return TP_INVALID;
    int64_t *tmp = malloc((size_t)widest * sizeof(*tmp));
    int32_t *hidden = narrow ? malloc((size_t)widest * sizeof(*hidden)) : NULL;
    if (!tmp || (narrow && !hidden)) {
        free(tmp);
        free(hidden);
        return TP_ALLOC;
    }
    size_t offset = 0;
    for (int r = 0; r < p; ++r) {
        int width = widths[r];
        for (int i = 0; i < m; ++i) {
            backend->row(k, width, h, x + (size_t)i * k, w1 + offset, tmp);
            int64_t *row = out + ((size_t)r * m + i) * n;
            if (narrow) {
                /* The global bound certifies that narrowing is lossless. */
                for (int j = 0; j < width; ++j)
                    hidden[j] = (int32_t)tmp[j];
                backend->row(width, n, n, hidden, w2 + offset * n, row);
            } else {
                backend->wide(width, n, n, tmp, w2 + offset * n, row);
            }
        }
        offset += width;
    }
    free(tmp);
    free(hidden);
    allreduce(backend->add, schedule, p, (size_t)m * n, out);
    return TP_OK;
}

int tp_verify(int p, int m, int k, int h, int n, const int32_t *x,
              const int32_t *w1, const int32_t *w2, const int64_t *out) {
    int status = validate(p, m, k, h, n, x, w1, w2, out, NULL);
    if (status != TP_OK)
        return status;
    /* Keep the hidden scalar wide and accumulate a dense output row directly. */
    int64_t *row = malloc((size_t)n * sizeof(*row));
    if (!row)
        return TP_ALLOC;
    for (int i = 0; i < m; ++i) {
        memset(row, 0, (size_t)n * sizeof(*row));
        for (int q = 0; q < h; ++q) {
            int64_t activation = 0;
            for (int t = 0; t < k; ++t)
                activation += (int64_t)x[(size_t)i * k + t] * w1[(size_t)t * h + q];
            for (int j = 0; j < n; ++j)
                row[j] += activation * w2[(size_t)q * n + j];
        }
        for (int r = 0; r < p; ++r) {
            if (memcmp(out + ((size_t)r * m + i) * n, row, (size_t)n * sizeof(*row))) {
                free(row);
                return TP_MISMATCH;
            }
        }
    }
    free(row);
    return TP_OK;
}
