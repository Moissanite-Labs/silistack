#include "kernels.h"

#include <stdlib.h>

#if !defined(CERT_SCALAR_ONLY) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HAVE_TARGETS 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#endif

enum {
    FRAC = 10, SCALE = 1 << FRAC,
    CUBIC_SHIFT = 2 * FRAC + 1, LINEAR = 3 * SCALE * SCALE,
    DIM = 256, LION_LIMIT = 1 << 20
};

/* Bounds in the checked entry points ensure that |z| + half fits in int64_t
 * and the rounded magnitude fits in int32_t. No signed right shifts in C. */
static int32_t rounded(int64_t z, int shift) {
    int64_t magnitude = z < 0 ? -z : z;
    int32_t value = (int32_t)((magnitude + (INT64_C(1) << (shift - 1))) >> shift);
    return z < 0 ? -value : value;
}

static int fits(const int32_t *x, size_t n, int32_t bound) {
    for (size_t i = 0; i < n; ++i)
        if (x[i] < -bound || x[i] > bound) return 0;
    return 1;
}

static void spectral(const int32_t *x, int32_t *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        int64_t s = x[i];
        out[i] = rounded(s * (LINEAR - s * s), CUBIC_SHIFT);
    }
}

static int64_t dot(const int32_t *a, const int32_t *b, size_t n) {
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) sum += (int64_t)a[i] * b[i];
    return sum;
}

static void lion(const int32_t *w, const int32_t *m, const int32_t *g,
                 int32_t eta, int32_t b1, int32_t b2,
                 int32_t *new_w, int32_t *new_m, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        int32_t direction = b1 * m[i] + (SCALE - b1) * g[i];
        new_w[i] = w[i] - eta * ((direction > 0) - (direction < 0));
        new_m[i] = rounded(b2 * m[i] + (SCALE - b2) * g[i], FRAC);
    }
}

#ifdef HAVE_TARGETS

AVX2 static int fits8(const int32_t *x, size_t n, int32_t bound) {
    __m256i hi = _mm256_set1_epi32(bound), lo = _mm256_set1_epi32(-bound);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)(x + i));
        __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi32(v, hi), _mm256_cmpgt_epi32(lo, v));
        if (!_mm256_testz_si256(bad, bad)) return 0;
    }
    return fits(x + i, n - i, bound);
}

/* For a signed product z, floor((z + half - [z<0])/2^k) implements
 * ties away from zero. Only the low 32 bits of the quotient are used,
 * so a logical 64-bit shift suffices even for negative products. */
AVX2 static __m256i cubic4(__m256i x, __m256i factor) {
    __m256i z = _mm256_mul_epi32(x, factor);
    __m256i bias = _mm256_set1_epi64x(SCALE * SCALE);
    bias = _mm256_sub_epi64(bias, _mm256_srli_epi64(z, 63));
    return _mm256_srli_epi64(_mm256_add_epi64(z, bias), CUBIC_SHIFT);
}

AVX2 static void spectral8(const int32_t *x, int32_t *out, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)(x + i));
        __m256i f = _mm256_sub_epi32(_mm256_set1_epi32(LINEAR), _mm256_mullo_epi32(v, v));
        __m256i even = cubic4(v, f);
        __m256i odd = cubic4(_mm256_srli_epi64(v, 32), _mm256_srli_epi64(f, 32));
        __m256i y = _mm256_blend_epi32(even, _mm256_slli_epi64(odd, 32), 0xaa);
        _mm256_storeu_si256((__m256i_u *)(out + i), y);
    }
    spectral(x + i, out + i, n - i);
}

AVX2 static int64_t dot8(const int32_t *a, const int32_t *b, size_t n) {
    size_t i = 0;
    __m256i sum = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)(a + i));
        __m256i w = _mm256_loadu_si256((const __m256i_u *)(b + i));
        __m256i even = _mm256_mul_epi32(v, w);
        __m256i odd = _mm256_mul_epi32(_mm256_srli_epi64(v, 32), _mm256_srli_epi64(w, 32));
        sum = _mm256_add_epi64(sum, _mm256_add_epi64(even, odd));
    }
    int64_t parts[4];
    _mm256_storeu_si256((__m256i_u *)parts, sum);
    return parts[0] + parts[1] + parts[2] + parts[3] + dot(a + i, b + i, n - i);
}

AVX2 static void lion8(const int32_t *w, const int32_t *m, const int32_t *g,
                       int32_t eta, int32_t b1, int32_t b2,
                       int32_t *new_w, int32_t *new_m, size_t n) {
    size_t i = 0;
    __m256i half = _mm256_set1_epi32(SCALE / 2);
    for (; i + 8 <= n; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i_u *)(m + i));
        __m256i b = _mm256_loadu_si256((const __m256i_u *)(g + i));
        __m256i p = _mm256_loadu_si256((const __m256i_u *)(w + i));
        __m256i d = _mm256_add_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(b1)),
                                     _mm256_mullo_epi32(b, _mm256_set1_epi32(SCALE - b1)));
        __m256i z = _mm256_add_epi32(_mm256_mullo_epi32(a, _mm256_set1_epi32(b2)),
                                     _mm256_mullo_epi32(b, _mm256_set1_epi32(SCALE - b2)));
        __m256i bias = _mm256_add_epi32(half, _mm256_srai_epi32(z, 31));
        __m256i moment = _mm256_srai_epi32(_mm256_add_epi32(z, bias), FRAC);
        __m256i step = _mm256_sign_epi32(_mm256_set1_epi32(eta), d);
        _mm256_storeu_si256((__m256i_u *)(new_w + i), _mm256_sub_epi32(p, step));
        _mm256_storeu_si256((__m256i_u *)(new_m + i), moment);
    }
    lion(w + i, m + i, g + i, eta, b1, b2, new_w + i, new_m + i, n - i);
}

AVX512 static int fits16(const int32_t *x, size_t n, int32_t bound) {
    __m512i hi = _mm512_set1_epi32(bound), lo = _mm512_set1_epi32(-bound);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(x + i);
        if (_mm512_cmpgt_epi32_mask(v, hi) | _mm512_cmpgt_epi32_mask(lo, v)) return 0;
    }
    return fits(x + i, n - i, bound);
}

AVX512 static __m512i cubic8(__m512i x, __m512i factor) {
    __m512i z = _mm512_mul_epi32(x, factor);
    __m512i bias = _mm512_set1_epi64(SCALE * SCALE);
    bias = _mm512_sub_epi64(bias, _mm512_srli_epi64(z, 63));
    return _mm512_srli_epi64(_mm512_add_epi64(z, bias), CUBIC_SHIFT);
}

AVX512 static void spectral16(const int32_t *x, int32_t *out, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(x + i);
        __m512i f = _mm512_sub_epi32(_mm512_set1_epi32(LINEAR), _mm512_mullo_epi32(v, v));
        __m512i even = cubic8(v, f);
        __m512i odd = cubic8(_mm512_srli_epi64(v, 32), _mm512_srli_epi64(f, 32));
        _mm512_storeu_si512(out + i, _mm512_mask_blend_epi32(0xaaaa, even, _mm512_slli_epi64(odd, 32)));
    }
    spectral(x + i, out + i, n - i);
}

AVX512 static int64_t dot16(const int32_t *a, const int32_t *b, size_t n) {
    size_t i = 0;
    __m512i sum = _mm512_setzero_si512();
    for (; i + 16 <= n; i += 16) {
        __m512i v = _mm512_loadu_si512(a + i);
        __m512i w = _mm512_loadu_si512(b + i);
        __m512i even = _mm512_mul_epi32(v, w);
        __m512i odd = _mm512_mul_epi32(_mm512_srli_epi64(v, 32), _mm512_srli_epi64(w, 32));
        sum = _mm512_add_epi64(sum, _mm512_add_epi64(even, odd));
    }
    return _mm512_reduce_add_epi64(sum) + dot(a + i, b + i, n - i);
}

AVX512 static void lion16(const int32_t *w, const int32_t *m, const int32_t *g,
                          int32_t eta, int32_t b1, int32_t b2,
                          int32_t *new_w, int32_t *new_m, size_t n) {
    size_t i = 0;
    __m512i half = _mm512_set1_epi32(SCALE / 2), zero = _mm512_setzero_si512();
    for (; i + 16 <= n; i += 16) {
        __m512i a = _mm512_loadu_si512(m + i);
        __m512i b = _mm512_loadu_si512(g + i);
        __m512i p = _mm512_loadu_si512(w + i);
        __m512i d = _mm512_add_epi32(_mm512_mullo_epi32(a, _mm512_set1_epi32(b1)),
                                     _mm512_mullo_epi32(b, _mm512_set1_epi32(SCALE - b1)));
        __m512i z = _mm512_add_epi32(_mm512_mullo_epi32(a, _mm512_set1_epi32(b2)),
                                     _mm512_mullo_epi32(b, _mm512_set1_epi32(SCALE - b2)));
        __m512i bias = _mm512_add_epi32(half, _mm512_srai_epi32(z, 31));
        __m512i moment = _mm512_srai_epi32(_mm512_add_epi32(z, bias), FRAC);
        __m512i step = _mm512_set1_epi32(eta);
        p = _mm512_mask_sub_epi32(p, _mm512_cmpgt_epi32_mask(d, zero), p, step);
        p = _mm512_mask_add_epi32(p, _mm512_cmplt_epi32_mask(d, zero), p, step);
        _mm512_storeu_si512(new_w + i, p);
        _mm512_storeu_si512(new_m + i, moment);
    }
    lion(w + i, m + i, g + i, eta, b1, b2, new_w + i, new_m + i, n - i);
}
#endif

struct ops {
    int (*fits)(const int32_t *, size_t, int32_t);
    void (*spectral)(const int32_t *, int32_t *, size_t);
    int64_t (*dot)(const int32_t *, const int32_t *, size_t);
    void (*lion)(const int32_t *, const int32_t *, const int32_t *, int32_t,
                 int32_t, int32_t, int32_t *, int32_t *, size_t);
};

static const struct ops *resolve(int isa) {
    static const struct ops scalar = {fits, spectral, dot, lion};
#ifdef HAVE_TARGETS
    static const struct ops wide = {fits8, spectral8, dot8, lion8};
    static const struct ops widest = {fits16, spectral16, dot16, lion16};
    if ((isa == CERT_AVX512F || isa == CERT_AUTO) && __builtin_cpu_supports("avx512f"))
        return &widest;
    if ((isa == CERT_AVX2 || isa == CERT_AUTO) && __builtin_cpu_supports("avx2"))
        return &wide;
#endif
    return isa == CERT_SCALAR || isa == CERT_AUTO ? &scalar : NULL;
}

int cert_supported(int isa) {
    return resolve(isa) != NULL;
}

int cert_spectral(int isa, size_t n, const int32_t *x, int32_t *out) {
    const struct ops *op = resolve(isa);
    if (!op) return CERT_UNSUPPORTED;
    if (!x || !out || !n || n > SIZE_MAX / sizeof(*x)) return CERT_INVALID;
    /* x^2 <= 2^30, |x * (3 S^2 - x^2)| <= 2^45. */
    if (!op->fits(x, n, 32 * SCALE)) return CERT_RANGE;
    op->spectral(x, out, n);
    return CERT_OK;
}

int cert_matrix(int isa, size_t rows, size_t cols, const int32_t *x, int32_t *out) {
    const struct ops *op = resolve(isa);
    if (!op) return CERT_UNSUPPORTED;
    if (!x || !out || !rows || rows > DIM || !cols || cols > DIM) return CERT_INVALID;
    /* Gram entries <= 256 * 2048^2 = 2^30. Cubic entries <= 2^49.
     * After division by 2^21, the result fits in signed 32 bits. */
    if (!op->fits(x, rows * cols, 2 * SCALE)) return CERT_RANGE;
    int32_t *xt = malloc(rows * cols * sizeof(*xt));
    if (!xt) return CERT_NOMEM;
    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j) xt[j * rows + i] = x[i * cols + j];

    /* Use the smaller Gram matrix. For tall inputs compute p(X^T)^T. */
    int tall = rows > cols;
    const int32_t *a = tall ? xt : x;
    const int32_t *at = tall ? x : xt;
    size_t height = tall ? cols : rows, width = tall ? rows : cols;
    int32_t gram[DIM];
    for (size_t i = 0; i < height; ++i) {
        for (size_t k = 0; k < height; ++k)
            gram[k] = (int32_t)op->dot(a + i * width, a + k * width, width);
        for (size_t j = 0; j < width; ++j) {
            size_t index = tall ? j * cols + i : i * cols + j;
            int64_t z = (int64_t)LINEAR * x[index] - op->dot(gram, at + j * height, height);
            out[index] = rounded(z, CUBIC_SHIFT);
        }
    }
    free(xt);
    return CERT_OK;
}

int cert_lion(int isa, size_t n, const int32_t *w, const int32_t *m, const int32_t *g,
              int32_t eta, int32_t b1, int32_t b2, int32_t *new_w, int32_t *new_m) {
    const struct ops *op = resolve(isa);
    if (!op) return CERT_UNSUPPORTED;
    if (!n || n > SIZE_MAX / sizeof(*w) || !w || !m || !g || !new_w || !new_m)
        return CERT_INVALID;
    /* Each unrounded convex combination is bounded by 2^20 * S = 2^30. */
    if (eta < 0 || eta > LION_LIMIT || b1 < 0 || b1 > SCALE || b2 < 0 || b2 > SCALE ||
        !op->fits(w, n, LION_LIMIT) || !op->fits(m, n, LION_LIMIT) || !op->fits(g, n, LION_LIMIT))
        return CERT_RANGE;
    op->lion(w, m, g, eta, b1, b2, new_w, new_m, n);
    return CERT_OK;
}
