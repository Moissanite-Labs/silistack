#include "norm.h"

#if !defined(NS_PORTABLE) && (defined(__i386__) || defined(__x86_64__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define NS_SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#else
#define NS_SIMD 0
#endif

/*
 * For d <= 2^15 and |x|, |w| <= 2^15, the absolute dot product
 * is <= 2^45. A difference has magnitude <= 2^16, so d*sum(z^2)
 * and sum(z)^2 are both <= 2^62. All reductions are exact in int64_t.
 */
static int valid_size(size_t n)
{
    return n > 0 && n <= NS_LIMIT;
}

static int in_range(int64_t x)
{
    return x >= -NS_LIMIT && x <= NS_LIMIT;
}

typedef struct {
    int64_t sum, square, shifted_square;
} moments;

typedef struct {
    int (*valid)(const int32_t *, size_t);
    moments (*stats)(const int32_t *, size_t);
    int64_t (*dot)(const int32_t *, const int32_t *, size_t);
} kernels;

static int valid_scalar(const int32_t *x, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        if (!in_range(x[i]))
            return 0;
    return 1;
}

/* The scalar remainder must retain the origin of the complete row. */
static inline moments finish_stats(moments m, const int32_t *x, size_t i, size_t n)
{
    for (; i < n; ++i) {
        int64_t v = x[i];
        int64_t z = v - x[0];
        m.sum += v;
        m.square += v * v;
        m.shifted_square += z * z;
    }
    return m;
}

static moments stats_scalar(const int32_t *x, size_t n)
{
    return finish_stats((moments){0}, x, 0, n);
}

static int64_t dot_scalar(const int32_t *x, const int32_t *w, size_t n)
{
    int64_t total = 0;
    for (size_t i = 0; i < n; ++i)
        total += (int64_t)x[i] * w[i];
    return total;
}

static const kernels scalar = {valid_scalar, stats_scalar, dot_scalar};

#if NS_SIMD
/* Widen both even and odd signed products. Narrow multiplication would
 * lose the upper bit of (32768 - (-32768))^2 before accumulation. */
AVX2 static inline __m256i pairs256(__m256i x, __m256i w)
{
    __m256i even = _mm256_mul_epi32(x, w);
    __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(x, 32),
                                  _mm256_srli_epi64(w, 32));
    return _mm256_add_epi64(even, odd);
}

AVX2 static inline int64_t sum256(__m256i x)
{
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i *)lanes, x);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

AVX2 static int valid256(const int32_t *x, size_t n)
{
    const __m256i lo = _mm256_set1_epi32(-NS_LIMIT);
    const __m256i hi = _mm256_set1_epi32(NS_LIMIT);
    __m256i bad = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i outside = _mm256_or_si256(_mm256_cmpgt_epi32(v, hi),
                                         _mm256_cmpgt_epi32(lo, v));
        bad = _mm256_or_si256(bad, outside);
    }
    return _mm256_testz_si256(bad, bad) && valid_scalar(x + i, n - i);
}

AVX2 static moments stats256(const int32_t *x, size_t n)
{
    __m256i origin = _mm256_set1_epi32(x[0]);
    __m256i sum = _mm256_setzero_si256();
    __m256i sq = sum, shift = sum;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i z = _mm256_sub_epi32(v, origin);
        sum = _mm256_add_epi32(sum, v);
        sq = _mm256_add_epi64(sq, pairs256(v, v));
        shift = _mm256_add_epi64(shift, pairs256(z, z));
    }
    int32_t lanes[8];
    _mm256_storeu_si256((__m256i *)lanes, sum);
    moments m = {0, sum256(sq), sum256(shift)};
    for (size_t j = 0; j < 8; ++j)
        m.sum += lanes[j];
    return finish_stats(m, x, i, n);
}

AVX2 static int64_t dot256(const int32_t *x, const int32_t *w, size_t n)
{
    __m256i total = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i u = _mm256_loadu_si256((const __m256i *)(w + i));
        total = _mm256_add_epi64(total, pairs256(v, u));
    }
    return sum256(total) + dot_scalar(x + i, w + i, n - i);
}

AVX512 static inline __m512i pairs512(__m512i x, __m512i w)
{
    __m512i even = _mm512_mul_epi32(x, w);
    __m512i odd = _mm512_mul_epi32(_mm512_srli_epi64(x, 32),
                                  _mm512_srli_epi64(w, 32));
    return _mm512_add_epi64(even, odd);
}

AVX512 static int valid512(const int32_t *x, size_t n)
{
    const __m512i lo = _mm512_set1_epi32(-NS_LIMIT);
    const __m512i hi = _mm512_set1_epi32(NS_LIMIT);
    __mmask16 bad = 0;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(x + i);
        bad |= _mm512_cmpgt_epi32_mask(v, hi) | _mm512_cmpgt_epi32_mask(lo, v);
    }
    return !bad && valid_scalar(x + i, n - i);
}

AVX512 static moments stats512(const int32_t *x, size_t n)
{
    __m512i origin = _mm512_set1_epi32(x[0]);
    __m512i sum = _mm512_setzero_si512();
    __m512i sq = sum, shift = sum;
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(x + i);
        __m512i z = _mm512_sub_epi32(v, origin);
        sum = _mm512_add_epi32(sum, v);
        sq = _mm512_add_epi64(sq, pairs512(v, v));
        shift = _mm512_add_epi64(shift, pairs512(z, z));
    }
    moments m = {_mm512_reduce_add_epi32(sum), _mm512_reduce_add_epi64(sq),
                 _mm512_reduce_add_epi64(shift)};
    return finish_stats(m, x, i, n);
}

AVX512 static int64_t dot512(const int32_t *x, const int32_t *w, size_t n)
{
    __m512i total = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(x + i);
        __m512i u = _mm512_loadu_si512(w + i);
        total = _mm512_add_epi64(total, pairs512(v, u));
    }
    return _mm512_reduce_add_epi64(total) + dot_scalar(x + i, w + i, n - i);
}

static const kernels avx2 = {valid256, stats256, dot256};
static const kernels avx512 = {valid512, stats512, dot512};
#endif

static const kernels *select_kernels(int isa)
{
#if NS_SIMD
    if ((isa == NS_AVX512F || isa == NS_AUTO) &&
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2"))
        return &avx512;
    if ((isa == NS_AVX2 || isa == NS_AUTO) && __builtin_cpu_supports("avx2"))
        return &avx2;
#endif
    return (isa == NS_SCALAR || isa == NS_AUTO) ? &scalar : NULL;
}

int ns_supported(int isa)
{
    return select_kernels(isa) != NULL;
}

int ns_stats(int isa, const int32_t *x, size_t batch, size_t dim, int64_t *out)
{
    const kernels *k = select_kernels(isa);
    if (!k)
        return NS_UNSUPPORTED;
    if (!x || !out)
        return NS_INVALID;
    if (!valid_size(batch) || !valid_size(dim) || batch * dim > SIZE_MAX / sizeof *x)
        return NS_RANGE;
    if (!k->valid(x, batch * dim))
        return NS_RANGE;
    for (size_t b = 0; b < batch; ++b) {
        moments m = k->stats(x, dim);
        int64_t zsum = m.sum - (int64_t)dim * x[0];
        out[0] = m.sum;
        out[1] = m.square;
        out[2] = zsum;
        out[3] = m.shifted_square;
        out[4] = (int64_t)dim * m.shifted_square - zsum * zsum;
        x += dim;
        out += NS_FIELDS;
    }
    return NS_OK;
}

static uint64_t gcd(uint64_t a, uint64_t b)
{
    while (b) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

int ns_rms(int isa, const int32_t *x, size_t dim,
           uint32_t eps_num, uint32_t eps_den, uint32_t rms_num, uint32_t rms_den)
{
    if (!eps_den || !rms_num || !rms_den)
        return NS_INVALID;
    if (eps_num > NS_EPS_LIMIT || eps_den > NS_EPS_LIMIT)
        return NS_RANGE;
    int64_t stats[NS_FIELDS];
    int result = ns_stats(isa, x, 1, dim, stats);
    if (result != NS_OK)
        return result;

    /* Compare reduced fractions. Cross multiplication can exceed 64 bits.
     * The radicand numerator is below 2^62. A reduced uint32_t component
     * can always be squared exactly as uint64_t. */
    uint64_t num = (uint64_t)stats[1] * eps_den + (uint64_t)dim * eps_num;
    uint64_t den = (uint64_t)dim * eps_den;
    uint64_t a = gcd(num, den);
    uint64_t b = gcd(rms_num, rms_den);
    uint64_t p = rms_num / b, q = rms_den / b;
    return num / a == p * p && den / a == q * q ? NS_OK : NS_MISMATCH;
}

int ns_prepare(const int32_t *x, const int32_t *w, const int32_t *gamma,
               const int32_t *s, size_t batch, size_t dim, size_t outputs,
               int32_t *xm, int32_t *wm)
{
    if (!x || !w || !gamma || !s || !xm || !wm)
        return NS_INVALID;
    if (!valid_size(batch) || !valid_size(dim) || !valid_size(outputs) ||
        batch * dim > SIZE_MAX / sizeof *x || outputs * dim > SIZE_MAX / sizeof *w)
        return NS_RANGE;
    for (size_t j = 0; j < dim; ++j) {
        if (s[j] <= 0)
            return NS_INVALID;
        if (!in_range(s[j]) || !in_range(gamma[j]))
            return NS_RANGE;
    }
    for (size_t b = 0; b < batch; ++b) {
        for (size_t j = 0; j < dim; ++j) {
            size_t i = b * dim + j;
            if (!in_range(x[i]))
                return NS_RANGE;
            if (x[i] % s[j])
                return NS_INEXACT;
            xm[i] = x[i] / s[j];
        }
    }
    for (size_t o = 0; o < outputs; ++o) {
        for (size_t j = 0; j < dim; ++j) {
            size_t i = o * dim + j;
            if (!in_range(w[i]))
                return NS_RANGE;
            int64_t v = (int64_t)w[i] * gamma[j] * s[j];
            if (!in_range(v))
                return NS_RANGE;
            wm[i] = (int32_t)v;
        }
    }
    return NS_OK;
}

int ns_project(int isa, const int32_t *x, const int32_t *w,
               size_t batch, size_t dim, size_t outputs, int64_t *out)
{
    const kernels *k = select_kernels(isa);
    if (!k)
        return NS_UNSUPPORTED;
    if (!x || !w || !out)
        return NS_INVALID;
    if (!valid_size(batch) || !valid_size(dim) || !valid_size(outputs) ||
        batch * dim > SIZE_MAX / sizeof *x || outputs * dim > SIZE_MAX / sizeof *w ||
        batch * outputs > SIZE_MAX / sizeof *out)
        return NS_RANGE;
    if (!k->valid(x, batch * dim) || !k->valid(w, outputs * dim))
        return NS_RANGE;
    for (size_t b = 0; b < batch; ++b)
        for (size_t o = 0; o < outputs; ++o)
            out[b * outputs + o] = k->dot(x + b * dim, w + o * dim, dim);
    return NS_OK;
}
