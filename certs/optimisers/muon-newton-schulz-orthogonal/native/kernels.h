#ifndef POLAR_KERNELS_H
#define POLAR_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Each column is contiguous. Kernels operate on [first, end).
 * Signed coordinate x/d has |x| <= 250 and 1 <= d <= 100.
 * The spectrum (u,v,w)/q has entries in [0,10^9] before division,
 * with 1 <= q <= 10^9. Only the verifier constructs these batches.
 */
/* Pad the column stride to a cache line. The logical row count is odd
 * so each vector backend must still handle a scalar tail. */
enum { CAPACITY = 50103, STRIDE = (CAPACITY + 7) / 8 * 8 };
typedef struct {
    int64_t x[STRIDE], d[STRIDE];
    int64_t u[STRIDE], v[STRIDE], w[STRIDE], q[STRIDE];
} Batch;

enum { CUBIC, QUINTIC, ERROR3, SUM2, MAX2, SAFE, SIGN_LOSS, ESCAPE, FIELDS };
typedef struct {
    int64_t col[FIELDS][STRIDE];
} Result;

typedef void (*Kernel)(const Batch *, Result *, size_t, size_t);
typedef struct {
    const char *name;
    Kernel maps, bounds;
} Engine;

/* The output denominators are 2d^3, 8d^5 and 2d^3, respectively.
 * The absolute sum of all quintic terms is below 5 * 10^12.
 * Compute the error independently of the cubic numerator. */
static void maps_scalar(const Batch *in, Result *out, size_t first, size_t end)
{
    for (size_t i = first; i < end; ++i) {
        int64_t x = in->x[i], d = in->d[i], xx = x*x, dd = d*d;
        out->col[CUBIC][i] = x * (3*dd - xx);
        out->col[QUINTIC][i] = x * (15*dd*dd + xx*(3*xx - 10*dd));
        out->col[ERROR3][i] = (d-x) * (d-x) * (2*d+x);
    }
}

/* Sum <= 3 * 10^18 and the largest threshold <= 5 * 10^18. */
static void bounds_scalar(const Batch *in, Result *out, size_t first, size_t end)
{
    for (size_t i = first; i < end; ++i) {
        int64_t u = in->u[i], v = in->v[i], w = in->w[i], q = in->q[i];
        int64_t uu = u*u, vv = v*v, ww = w*w;
        int64_t sum = uu + vv + ww;
        int64_t peak = uu > vv ? uu : vv;
        if (ww > peak)
            peak = ww;
        out->col[SUM2][i] = sum;
        out->col[MAX2][i] = peak;
        out->col[SAFE][i] = sum > 0 && sum >= peak;
        out->col[SIGN_LOSS][i] = peak >= 3*q*q;
        out->col[ESCAPE][i] = peak > 5*q*q;
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <immintrin.h>
#define VECTOR_KERNELS 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))

/*
 * mul_epi32 takes the low signed 32 bits of each 64-bit lane and
 * produces an exact 64-bit product. Split the quintic as
 *     x(3x^2 - 10d^2) * x^2 + (15xd) * d^3.
 * Every multiplicand fits in 32 signed bits. In particular the first
 * factor is bounded by 250(3*250^2 + 10*100^2) < 72 * 10^6.
 * Spectral products use only the original inputs. Thresholds use
 * 64-bit shifts and additions, so no 64-by-64 SIMD multiply is needed.
 */
AVX2 static inline __m256i load4(const int64_t *p)
{
    return _mm256_loadu_si256((const void *)p);
}

AVX2 static inline void store4(int64_t *p, __m256i x)
{
    _mm256_storeu_si256((void *)p, x);
}

AVX2 static void maps4(const Batch *in, Result *out, size_t i, size_t end)
{
    const __m256i three = _mm256_set1_epi64x(3);
    const __m256i ten = _mm256_set1_epi64x(10);
    const __m256i fifteen = _mm256_set1_epi64x(15);
    for (; i + 4 <= end; i += 4) {
        __m256i x = load4(in->x+i), d = load4(in->d+i);
        __m256i xx = _mm256_mul_epi32(x, x), dd = _mm256_mul_epi32(d, d);
        __m256i k = _mm256_sub_epi64(_mm256_mul_epi32(three, dd), xx);
        __m256i gap = _mm256_sub_epi64(d, x);
        __m256i h = _mm256_add_epi64(_mm256_add_epi64(d, d), x);
        store4(out->col[CUBIC]+i, _mm256_mul_epi32(x, k));
        store4(out->col[ERROR3]+i, _mm256_mul_epi32(_mm256_mul_epi32(gap, gap), h));

        __m256i a = _mm256_sub_epi64(_mm256_mul_epi32(three, xx), _mm256_mul_epi32(ten, dd));
        __m256i b = _mm256_mul_epi32(fifteen, _mm256_mul_epi32(x, d));
        __m256i hi = _mm256_mul_epi32(_mm256_mul_epi32(x, a), xx);
        __m256i lo = _mm256_mul_epi32(b, _mm256_mul_epi32(dd, d));
        store4(out->col[QUINTIC]+i, _mm256_add_epi64(hi, lo));
    }
    maps_scalar(in, out, i, end);
}

AVX2 static inline __m256i max4(__m256i a, __m256i b)
{
    return _mm256_blendv_epi8(a, b, _mm256_cmpgt_epi64(b, a));
}

AVX2 static void bounds4(const Batch *in, Result *out, size_t i, size_t end)
{
    const __m256i one = _mm256_set1_epi64x(1), zero = _mm256_setzero_si256();
    for (; i + 4 <= end; i += 4) {
        __m256i u = load4(in->u+i), v = load4(in->v+i);
        __m256i w = load4(in->w+i), q = load4(in->q+i);
        __m256i uu = _mm256_mul_epi32(u, u), vv = _mm256_mul_epi32(v, v);
        __m256i ww = _mm256_mul_epi32(w, w), qq = _mm256_mul_epi32(q, q);
        __m256i peak = max4(max4(uu, vv), ww);
        __m256i sum = _mm256_add_epi64(_mm256_add_epi64(uu, vv), ww);
        __m256i three = _mm256_add_epi64(qq, _mm256_slli_epi64(qq, 1));
        __m256i five = _mm256_add_epi64(qq, _mm256_slli_epi64(qq, 2));
        __m256i bad = _mm256_or_si256(_mm256_cmpgt_epi64(peak, sum),
                                     _mm256_cmpeq_epi64(sum, zero));
        store4(out->col[SUM2]+i, sum);
        store4(out->col[MAX2]+i, peak);
        store4(out->col[SAFE]+i, _mm256_andnot_si256(bad, one));
        store4(out->col[SIGN_LOSS]+i, _mm256_andnot_si256(_mm256_cmpgt_epi64(three, peak), one));
        store4(out->col[ESCAPE]+i, _mm256_and_si256(_mm256_cmpgt_epi64(peak, five), one));
    }
    bounds_scalar(in, out, i, end);
}

AVX512F static void maps8(const Batch *in, Result *out, size_t i, size_t end)
{
    const __m512i three = _mm512_set1_epi64(3);
    const __m512i ten = _mm512_set1_epi64(10);
    const __m512i fifteen = _mm512_set1_epi64(15);
    for (; i + 8 <= end; i += 8) {
        __m512i x = _mm512_loadu_si512(in->x+i), d = _mm512_loadu_si512(in->d+i);
        __m512i xx = _mm512_mul_epi32(x, x), dd = _mm512_mul_epi32(d, d);
        __m512i k = _mm512_sub_epi64(_mm512_mul_epi32(three, dd), xx);
        __m512i gap = _mm512_sub_epi64(d, x);
        __m512i h = _mm512_add_epi64(_mm512_add_epi64(d, d), x);
        _mm512_storeu_si512(out->col[CUBIC]+i, _mm512_mul_epi32(x, k));
        _mm512_storeu_si512(out->col[ERROR3]+i, _mm512_mul_epi32(_mm512_mul_epi32(gap, gap), h));

        __m512i a = _mm512_sub_epi64(_mm512_mul_epi32(three, xx), _mm512_mul_epi32(ten, dd));
        __m512i b = _mm512_mul_epi32(fifteen, _mm512_mul_epi32(x, d));
        __m512i hi = _mm512_mul_epi32(_mm512_mul_epi32(x, a), xx);
        __m512i lo = _mm512_mul_epi32(b, _mm512_mul_epi32(dd, d));
        _mm512_storeu_si512(out->col[QUINTIC]+i, _mm512_add_epi64(hi, lo));
    }
    maps_scalar(in, out, i, end);
}

AVX512F static void bounds8(const Batch *in, Result *out, size_t i, size_t end)
{
    const __m512i one = _mm512_set1_epi64(1), zero = _mm512_setzero_si512();
    for (; i + 8 <= end; i += 8) {
        __m512i u = _mm512_loadu_si512(in->u+i), v = _mm512_loadu_si512(in->v+i);
        __m512i w = _mm512_loadu_si512(in->w+i), q = _mm512_loadu_si512(in->q+i);
        __m512i uu = _mm512_mul_epi32(u, u), vv = _mm512_mul_epi32(v, v);
        __m512i ww = _mm512_mul_epi32(w, w), qq = _mm512_mul_epi32(q, q);
        __m512i peak = _mm512_max_epi64(_mm512_max_epi64(uu, vv), ww);
        __m512i sum = _mm512_add_epi64(_mm512_add_epi64(uu, vv), ww);
        __m512i three = _mm512_add_epi64(qq, _mm512_slli_epi64(qq, 1));
        __m512i five = _mm512_add_epi64(qq, _mm512_slli_epi64(qq, 2));
        __mmask8 safe = _mm512_cmpge_epi64_mask(sum, peak) & _mm512_cmpgt_epi64_mask(sum, zero);
        __mmask8 loss = _mm512_cmpge_epi64_mask(peak, three);
        __mmask8 escape = _mm512_cmpgt_epi64_mask(peak, five);
        _mm512_storeu_si512(out->col[SUM2]+i, sum);
        _mm512_storeu_si512(out->col[MAX2]+i, peak);
        _mm512_storeu_si512(out->col[SAFE]+i, _mm512_maskz_mov_epi64(safe, one));
        _mm512_storeu_si512(out->col[SIGN_LOSS]+i, _mm512_maskz_mov_epi64(loss, one));
        _mm512_storeu_si512(out->col[ESCAPE]+i, _mm512_maskz_mov_epi64(escape, one));
    }
    bounds_scalar(in, out, i, end);
}
#endif

/* Order supported paths from the scalar fallback to the default dispatch. */
static size_t detect(Engine engines[3])
{
    size_t count = 0;
    engines[count++] = (Engine){"scalar", maps_scalar, bounds_scalar};
#ifdef VECTOR_KERNELS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (Engine){"AVX2", maps4, bounds4};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (Engine){"AVX-512F", maps8, bounds8};
#endif
    return count;
}

#endif
