#include "blocks.h"

#include <stdbool.h>

#if !defined(OM_SCALAR_ONLY) && (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#define OM_X86 1
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define OM_X86 0
#endif

unsigned om_available(void)
{
    unsigned paths = OM_SCALAR;
#if OM_X86
    if (__builtin_cpu_supports("avx2"))
        paths |= OM_AVX2;
    if (__builtin_cpu_supports("avx512f"))
        paths |= OM_AVX512F;
#endif
    return paths;
}

static unsigned select_path(unsigned isa)
{
    unsigned paths = om_available();
    if (isa == OM_AUTO) {
        if (paths & OM_AVX512F)
            return OM_AVX512F;
        return paths & OM_AVX2 ? OM_AVX2 : OM_SCALAR;
    }
    if (isa != OM_SCALAR && isa != OM_AVX2 && isa != OM_AVX512F)
        return 0;
    return paths & isa;
}

static bool bounded(size_t n, const int32_t *a, const int32_t *b)
{
    for (size_t i = 0; i < n; i++) {
        if (a[i] < -OM_ONE || a[i] > OM_ONE || b[i] < -OM_ONE || b[i] > OM_ONE)
            return false;
    }
    return true;
}

/* With |c|, |s| <= 2^30 and |x|, |y| <= 2^31, even the largest
 * unrounded component fits in [-2^62, 2^62]. Adding 2^62 lets us
 * divide unsigned for floor rounding, then remove 2^32 from the result.
 * Use half minus one on negatives to round exact ties downward. */
static int32_t quantize(int64_t z, bool fuse)
{
    const int32_t hi = fuse ? OM_ONE : INT32_MAX;
    const int32_t lo = fuse ? -OM_ONE : INT32_MIN;
    const uint64_t biased = (uint64_t)z + (UINT64_C(1) << 62) + OM_ONE / 2 - (z < 0);
    int64_t q = (int64_t)(biased / OM_ONE) - (INT64_C(1) << 32);
    q = q > hi ? hi : q;
    q = q < lo ? lo : q;
    return (int32_t)q;
}

static void scalar(size_t n, const int32_t *c, const int32_t *s,
                   const int32_t *x, const int32_t *y,
                   int32_t *restrict u, int32_t *restrict v, bool fuse)
{
    for (size_t i = 0; i < n; i++) {
        int64_t a = c[i], b = s[i];
        u[i] = quantize(a * x[i] - b * y[i], fuse);
        v[i] = quantize(b * x[i] + a * y[i], fuse);
    }
}

#if OM_X86
static AVX2 bool bounded256(size_t n, const int32_t *a, const int32_t *b)
{
    const __m256i one = _mm256_set1_epi32(OM_ONE);
    __m256i peak = one;
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i *)(b + i));
        /* Unsigned maxima also reject the magnitude 2^31. */
        __m256i m = _mm256_max_epu32(_mm256_abs_epi32(x), _mm256_abs_epi32(y));
        peak = _mm256_max_epu32(peak, m);
    }
    return _mm256_movemask_epi8(_mm256_cmpeq_epi32(peak, one)) == -1 &&
           bounded(n - i, a + i, b + i);
}

/* A floor shift needs bias half-1 on negatives to round ties down.
 * Clamp in the wide representation. Only the low 32 bits of each
 * shifted lane are kept, so logical shift works for either sign. */
static AVX2 __m256i quantize256(__m256i z, bool fuse)
{
    const __m256i half = _mm256_set1_epi64x(OM_ONE / 2);
    const int64_t low = fuse ? -OM_ONE : INT32_MIN;
    const int64_t high = fuse ? OM_ONE : INT32_MAX;
    const __m256i lo = _mm256_set1_epi64x(low * OM_ONE);
    const __m256i hi = _mm256_set1_epi64x((high + 1) * OM_ONE - 1);
    __m256i sign = _mm256_cmpgt_epi64(_mm256_setzero_si256(), z);
    z = _mm256_add_epi64(_mm256_add_epi64(z, half), sign);
    z = _mm256_blendv_epi8(z, lo, _mm256_cmpgt_epi64(lo, z));
    z = _mm256_blendv_epi8(z, hi, _mm256_cmpgt_epi64(z, hi));
    return _mm256_srli_epi64(z, 30);
}

static AVX2 void store256(int32_t *out, __m256i even, __m256i odd, bool fuse)
{
    __m256i a = quantize256(even, fuse);
    __m256i b = _mm256_slli_epi64(quantize256(odd, fuse), 32);
    _mm256_storeu_si256((__m256i *)out, _mm256_blend_epi32(a, b, 0xaa));
}

static AVX2 void kernel256(size_t n, const int32_t *c, const int32_t *s,
                           const int32_t *x, const int32_t *y, int32_t *u, int32_t *v,
                           bool fuse)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(c + i));
        __m256i b = _mm256_loadu_si256((const __m256i *)(s + i));
        __m256i p = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i q = _mm256_loadu_si256((const __m256i *)(y + i));
        /* Widening multiplication reads only the even words. */
        __m256i re = _mm256_sub_epi64(_mm256_mul_epi32(a, p), _mm256_mul_epi32(b, q));
        __m256i im = _mm256_add_epi64(_mm256_mul_epi32(b, p), _mm256_mul_epi32(a, q));
        a = _mm256_srli_epi64(a, 32);
        b = _mm256_srli_epi64(b, 32);
        p = _mm256_srli_epi64(p, 32);
        q = _mm256_srli_epi64(q, 32);
        __m256i odd_re = _mm256_sub_epi64(_mm256_mul_epi32(a, p), _mm256_mul_epi32(b, q));
        __m256i odd_im = _mm256_add_epi64(_mm256_mul_epi32(b, p), _mm256_mul_epi32(a, q));
        store256(u + i, re, odd_re, fuse);
        store256(v + i, im, odd_im, fuse);
    }
    scalar(n - i, c + i, s + i, x + i, y + i, u + i, v + i, fuse);
}

static AVX512F bool bounded512(size_t n, const int32_t *a, const int32_t *b)
{
    const __m512i one = _mm512_set1_epi32(OM_ONE);
    __m512i peak = one;
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i x = _mm512_loadu_si512(a + i);
        __m512i y = _mm512_loadu_si512(b + i);
        __m512i m = _mm512_max_epu32(_mm512_abs_epi32(x), _mm512_abs_epi32(y));
        peak = _mm512_max_epu32(peak, m);
    }
    return !_mm512_cmpgt_epu32_mask(peak, one) && bounded(n - i, a + i, b + i);
}

static AVX512F __m512i widen512(const int32_t *p)
{
    return _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)p));
}

static AVX512F void store512(int32_t *out, __m512i z, bool fuse)
{
    __m512i sign = _mm512_srai_epi64(z, 63);
    z = _mm512_add_epi64(z, _mm512_add_epi64(_mm512_set1_epi64(OM_ONE / 2), sign));
    z = _mm512_srai_epi64(z, 30);
    if (fuse) {
        z = _mm512_min_epi64(z, _mm512_set1_epi64(OM_ONE));
        z = _mm512_max_epi64(z, _mm512_set1_epi64(-OM_ONE));
    }
    _mm512_mask_cvtsepi64_storeu_epi32(out, 0xff, z);
}

static AVX512F void kernel512(size_t n, const int32_t *c, const int32_t *s,
                              const int32_t *x, const int32_t *y, int32_t *u, int32_t *v,
                              bool fuse)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m512i a = widen512(c + i), b = widen512(s + i);
        __m512i p = widen512(x + i), q = widen512(y + i);
        __m512i re = _mm512_sub_epi64(_mm512_mul_epi32(a, p), _mm512_mul_epi32(b, q));
        __m512i im = _mm512_add_epi64(_mm512_mul_epi32(b, p), _mm512_mul_epi32(a, q));
        store512(u + i, re, fuse);
        store512(v + i, im, fuse);
    }
    scalar(n - i, c + i, s + i, x + i, y + i, u + i, v + i, fuse);
}
#endif

static int run(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
               const int32_t *x, const int32_t *y, int32_t *u, int32_t *v, bool fuse)
{
    unsigned path = select_path(isa);
    if (!path)
        return OM_UNAVAILABLE;
    if (!n)
        return OM_OK;
    if (n > SIZE_MAX / sizeof(int32_t) || !c || !s || !x || !y || !u || !v)
        return OM_INVALID;

#if OM_X86
    if (path == OM_AVX512F) {
        if (!bounded512(n, c, s) || (fuse && !bounded512(n, x, y)))
            return OM_INVALID;
        kernel512(n, c, s, x, y, u, v, fuse);
        return OM_OK;
    }
    if (path == OM_AVX2) {
        if (!bounded256(n, c, s) || (fuse && !bounded256(n, x, y)))
            return OM_INVALID;
        kernel256(n, c, s, x, y, u, v, fuse);
        return OM_OK;
    }
#endif
    if (!bounded(n, c, s) || (fuse && !bounded(n, x, y)))
        return OM_INVALID;
    scalar(n, c, s, x, y, u, v, fuse);
    return OM_OK;
}

int om_apply(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
             const int32_t *x, const int32_t *y, int32_t *u, int32_t *v)
{
    return run(isa, n, c, s, x, y, u, v, false);
}

int om_fuse(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
            const int32_t *x, const int32_t *y, int32_t *u, int32_t *v)
{
    return run(isa, n, c, s, x, y, u, v, true);
}

/* Independent replay uses signed quotient and remainder instead of biasing. */
static bool matches(int32_t claimed, int64_t numerator, bool fuse)
{
    int64_t q = numerator / OM_ONE, r = numerator % OM_ONE;
    if (2 * r >= OM_ONE)
        q++;
    if (2 * r <= -OM_ONE)
        q--;
    if (fuse && q > OM_ONE)
        return claimed == OM_ONE;
    if (fuse && q < -OM_ONE)
        return claimed == -OM_ONE;
    if (q >= INT32_MAX)
        return claimed == INT32_MAX;
    if (q <= INT32_MIN)
        return claimed == INT32_MIN;
    return claimed == q;
}

static int verify(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
                  const int32_t *x, const int32_t *y, const int32_t *u, const int32_t *v,
                  bool fuse)
{
    if (!select_path(isa))
        return OM_UNAVAILABLE;
    if (n > SIZE_MAX / sizeof(int32_t) || (n && (!c || !s || !x || !y || !u || !v)))
        return OM_INVALID;

    int status = OM_OK;
    for (size_t i = 0; i < n; i++) {
        int64_t p = x[i], q = y[i];
        if (c[i] < -OM_ONE || c[i] > OM_ONE || s[i] < -OM_ONE || s[i] > OM_ONE)
            return OM_INVALID;
        if (fuse && (p < -OM_ONE || p > OM_ONE || q < -OM_ONE || q > OM_ONE))
            return OM_INVALID;
        if (!matches(u[i], p * c[i] - q * s[i], fuse) ||
            !matches(v[i], q * c[i] + p * s[i], fuse))
            status = OM_MISMATCH;
    }
    return status;
}

int om_verify(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
              const int32_t *x, const int32_t *y, const int32_t *u, const int32_t *v)
{
    return verify(isa, n, c, s, x, y, u, v, false);
}

int om_verify_fuse(unsigned isa, size_t n, const int32_t *c, const int32_t *s,
                   const int32_t *x, const int32_t *y, const int32_t *u, const int32_t *v)
{
    return verify(isa, n, c, s, x, y, u, v, true);
}
