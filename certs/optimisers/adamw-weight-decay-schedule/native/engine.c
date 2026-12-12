#include "engine.h"

static void update_lane(const Batch *x, Result *y, size_t i)
{
    y->m[i] = 3 * x->m[i] + x->g[i];
    y->v[i] = 7 * x->v[i] + x->g[i] * x->g[i];
    int64_t prev = 8 * x->h[i];
    y->h[i] = y->v[i] > prev ? y->v[i] : prev;
    y->w[i] = 31 * x->w[i] - 4 * x->p[i];
}

static uint16_t stalled(uint16_t u, int16_t d)
{
    int a = u & 32767;
    int inward = (u >> 15) == (d < 0);
    int midpoint = (a >= 256 && a % 128 == 0 && inward) ? 1 : 2;
    int step = d < 0 ? -d : d;
    return step < midpoint || (step == midpoint && a % 2 == 0);
}

static void update(const Batch *x, Result *y, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        update_lane(x, y, i);
}

static void classify(const Batch *x, Result *y, size_t n)
{
    int64_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += x->g[i] * x->g[i];
        y->stuck[i] = stalled(x->u[i], x->d[i]);
    }
    y->norm2 = sum;
    for (size_t i = 0; i < n; ++i)
        y->clip[i] = sum > x->tau[i] * x->tau[i];
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

static inline AVX2 __m256i load4(const int64_t *p)
{
    return _mm256_loadu_si256((const __m256i *)p);
}

static inline AVX2 void store4(int64_t *p, __m256i a)
{
    _mm256_storeu_si256((__m256i *)p, a);
}

/* Squaring g or tau uses the signed low 32 bits of each 64-bit lane.
   No such narrowing is valid for the second moments. */
static AVX2 void update256(const Batch *x, Result *y, size_t n)
{
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i g = load4(x->g + i), m = load4(x->m + i);
        __m256i v = load4(x->v + i), w = load4(x->w + i);
        __m256i h8 = _mm256_slli_epi64(load4(x->h + i), 3);
        __m256i p4 = _mm256_slli_epi64(load4(x->p + i), 2);
        __m256i m3 = _mm256_add_epi64(m, _mm256_slli_epi64(m, 1));
        __m256i v7 = _mm256_sub_epi64(_mm256_slli_epi64(v, 3), v);
        __m256i w31 = _mm256_sub_epi64(_mm256_slli_epi64(w, 5), w);
        __m256i next = _mm256_add_epi64(v7, _mm256_mul_epi32(g, g));
        __m256i take = _mm256_cmpgt_epi64(next, h8);
        store4(y->m + i, _mm256_add_epi64(m3, g));
        store4(y->v + i, next);
        store4(y->h + i, _mm256_blendv_epi8(h8, next, take));
        store4(y->w + i, _mm256_sub_epi64(w31, p4));
    }
    for (; i < n; ++i)
        update_lane(x, y, i);
}

static AVX2 void classify256(const Batch *x, Result *y, size_t n)
{
    size_t i = 0;
    __m256i sums = _mm256_setzero_si256();
    for (; i + 4 <= n; i += 4) {
        __m256i g = load4(x->g + i);
        sums = _mm256_add_epi64(sums, _mm256_mul_epi32(g, g));
    }
    int64_t parts[4];
    store4(parts, sums);
    int64_t sum = parts[0] + parts[1] + parts[2] + parts[3];
    for (; i < n; ++i)
        sum += x->g[i] * x->g[i];
    y->norm2 = sum;

    __m256i total = _mm256_set1_epi64x(sum);
    for (i = 0; i + 4 <= n; i += 4) {
        __m256i tau = load4(x->tau + i);
        __m256i gt = _mm256_cmpgt_epi64(total, _mm256_mul_epi32(tau, tau));
        store4(y->clip + i, _mm256_srli_epi64(gt, 63));
    }
    for (; i < n; ++i)
        y->clip[i] = sum > x->tau[i] * x->tau[i];

    __m256i one = _mm256_set1_epi32(1), two = _mm256_set1_epi32(2);
    for (i = 0; i + 8 <= n; i += 8) {
        __m128i bits = _mm_loadu_si128((const __m128i *)(x->u + i));
        __m128i step = _mm_loadu_si128((const __m128i *)(x->d + i));
        __m256i u = _mm256_cvtepu16_epi32(bits), d = _mm256_cvtepi16_epi32(step);
        __m256i a = _mm256_and_si256(u, _mm256_set1_epi32(32767));
        __m256i frac = _mm256_and_si256(a, _mm256_set1_epi32(127));
        __m256i normal = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(255));
        __m256i edge = _mm256_cmpeq_epi32(frac, _mm256_setzero_si256());
        __m256i inward = _mm256_cmpeq_epi32(_mm256_srli_epi32(u, 15),
                                             _mm256_srli_epi32(d, 31));
        __m256i narrow = _mm256_and_si256(_mm256_and_si256(edge, normal), inward);
        /* The largest stalled step is 2 - narrow_bit - parity_bit. */
        __m256i limit = _mm256_sub_epi32(_mm256_add_epi32(two, narrow),
                                         _mm256_and_si256(a, one));
        __m256i moved = _mm256_cmpgt_epi32(_mm256_abs_epi32(d), limit);
        __m256i stay = _mm256_andnot_si256(moved, one);
        __m128i out = _mm_packs_epi32(_mm256_castsi256_si128(stay),
                                      _mm256_extracti128_si256(stay, 1));
        _mm_storeu_si128((__m128i *)(y->stuck + i), out);
    }
    for (; i < n; ++i)
        y->stuck[i] = stalled(x->u[i], x->d[i]);
}

static AVX512 void update512(const Batch *x, Result *y, size_t n)
{
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i g = _mm512_loadu_si512(x->g + i);
        __m512i m = _mm512_loadu_si512(x->m + i);
        __m512i v = _mm512_loadu_si512(x->v + i);
        __m512i w = _mm512_loadu_si512(x->w + i);
        __m512i h8 = _mm512_slli_epi64(_mm512_loadu_si512(x->h + i), 3);
        __m512i p4 = _mm512_slli_epi64(_mm512_loadu_si512(x->p + i), 2);
        __m512i m3 = _mm512_add_epi64(m, _mm512_slli_epi64(m, 1));
        __m512i v7 = _mm512_sub_epi64(_mm512_slli_epi64(v, 3), v);
        __m512i w31 = _mm512_sub_epi64(_mm512_slli_epi64(w, 5), w);
        __m512i next = _mm512_add_epi64(v7, _mm512_mul_epi32(g, g));
        _mm512_storeu_si512(y->m + i, _mm512_add_epi64(m3, g));
        _mm512_storeu_si512(y->v + i, next);
        _mm512_storeu_si512(y->h + i, _mm512_max_epi64(h8, next));
        _mm512_storeu_si512(y->w + i, _mm512_sub_epi64(w31, p4));
    }
    for (; i < n; ++i)
        update_lane(x, y, i);
}

static AVX512 void classify512(const Batch *x, Result *y, size_t n)
{
    size_t i = 0;
    __m512i sums = _mm512_setzero_si512();
    for (; i + 8 <= n; i += 8) {
        __m512i g = _mm512_loadu_si512(x->g + i);
        sums = _mm512_add_epi64(sums, _mm512_mul_epi32(g, g));
    }
    int64_t sum = _mm512_reduce_add_epi64(sums);
    for (; i < n; ++i)
        sum += x->g[i] * x->g[i];
    y->norm2 = sum;

    __m512i total = _mm512_set1_epi64(sum);
    for (i = 0; i + 8 <= n; i += 8) {
        __m512i tau = _mm512_loadu_si512(x->tau + i);
        __mmask8 gt = _mm512_cmpgt_epi64_mask(total, _mm512_mul_epi32(tau, tau));
        _mm512_storeu_si512(y->clip + i, _mm512_maskz_set1_epi64(gt, 1));
    }
    for (; i < n; ++i)
        y->clip[i] = sum > x->tau[i] * x->tau[i];

    __m512i one = _mm512_set1_epi32(1), two = _mm512_set1_epi32(2);
    for (i = 0; i + 16 <= n; i += 16) {
        __m256i bits = _mm256_loadu_si256((const __m256i *)(x->u + i));
        __m256i step = _mm256_loadu_si256((const __m256i *)(x->d + i));
        __m512i u = _mm512_cvtepu16_epi32(bits), d = _mm512_cvtepi16_epi32(step);
        __m512i a = _mm512_and_si512(u, _mm512_set1_epi32(32767));
        __m512i frac = _mm512_and_si512(a, _mm512_set1_epi32(127));
        __mmask16 normal = _mm512_cmpgt_epi32_mask(a, _mm512_set1_epi32(255));
        __mmask16 edge = _mm512_cmpeq_epi32_mask(frac, _mm512_setzero_si512());
        __mmask16 inward = _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(u, 15),
                                                   _mm512_srli_epi32(d, 31));
        __m512i mid = _mm512_mask_sub_epi32(two, normal & edge & inward, two, one);
        __m512i limit = _mm512_sub_epi32(mid, _mm512_and_si512(a, one));
        __mmask16 stay = _mm512_cmple_epi32_mask(_mm512_abs_epi32(d), limit);
        __m512i out = _mm512_maskz_set1_epi32(stay, 1);
        _mm256_storeu_si256((__m256i *)(y->stuck + i), _mm512_cvtepi32_epi16(out));
    }
    for (; i < n; ++i)
        y->stuck[i] = stalled(x->u[i], x->d[i]);
}
#endif

size_t dispatch(Engine engines[MAX_ENGINES])
{
    size_t count = 0;
    engines[count++] = (Engine){"scalar", update, classify};
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (Engine){"AVX2", update256, classify256};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (Engine){"AVX-512F", update512, classify512};
#endif
    return count;
}
