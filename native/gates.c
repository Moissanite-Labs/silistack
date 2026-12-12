#include "gates.h"

static int64_t gate_at(const struct inputs *p, enum kind k, size_t b, size_t j)
{
    int64_t g = 0, u = 0;
    for (size_t i = 0; i < p->d; ++i) {
        int64_t x = p->x[b * p->d + i];
        g += x * p->wg[i * p->h + j];
        u += x * p->wu[i * p->h + j];
    }
    if (k == REGLU && g < 0)
        g = 0;
    if (k == HARDSWISH)
        g *= g < -3 ? 0 : (g > 3 ? 6 : g + 3);
    return g * u;
}

static int64_t dot_tail(const int64_t *z, const int64_t *w, size_t j, size_t h)
{
    int64_t sum = 0;
    for (; j < h; ++j)
        sum += z[j] * w[j];
    return sum;
}

static void scalar(const struct inputs *p, enum kind k, struct results *r)
{
    for (size_t b = 0; b < p->b; ++b) {
        int64_t *z = r->z + b * p->h;
        for (size_t j = 0; j < p->h; ++j)
            z[j] = gate_at(p, k, b, j);
        for (size_t t = 0; t < p->o; ++t)
            r->y[b * p->o + t] = dot_tail(z, p->dt + t * p->h, 0, p->h);
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define USE_VECTOR 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))

/* Full low 64 bits of a*b. Each operand is lo + 2^32 hi, with unsigned limbs.
   The high-high term vanishes modulo 2^64. The true signed product fits. */
AVX2 static inline __m256i product4(__m256i a, __m256i b)
{
    __m256i cross = _mm256_add_epi64(
        _mm256_mul_epu32(_mm256_srli_epi64(a, 32), b),
        _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
    return _mm256_add_epi64(_mm256_mul_epu32(a, b), _mm256_slli_epi64(cross, 32));
}

AVX512F static inline __m512i product8(__m512i a, __m512i b)
{
    __m512i cross = _mm512_add_epi64(
        _mm512_mul_epu32(_mm512_srli_epi64(a, 32), b),
        _mm512_mul_epu32(a, _mm512_srli_epi64(b, 32)));
    return _mm512_add_epi64(_mm512_mul_epu32(a, b), _mm512_slli_epi64(cross, 32));
}

AVX2 static void avx2(const struct inputs *p, enum kind k, struct results *r)
{
    const __m256i zero = _mm256_setzero_si256();
    const __m256i three = _mm256_set1_epi64x(3), six = _mm256_set1_epi64x(6);
    size_t h4 = p->h / 4 * 4;
    for (size_t b = 0; b < p->b; ++b) {
        int64_t *z = r->z + b * p->h;
        for (size_t j = 0; j < h4; j += 4) {
            __m256i g = zero, u = zero;
            for (size_t i = 0; i < p->d; ++i) {
                __m256i x = _mm256_set1_epi64x(p->x[b * p->d + i]);
                size_t off = i * p->h + j;
                __m256i wg = _mm256_loadu_si256((const __m256i *)(p->wg + off));
                __m256i wu = _mm256_loadu_si256((const __m256i *)(p->wu + off));
                g = _mm256_add_epi64(g, _mm256_mul_epi32(x, wg));
                u = _mm256_add_epi64(u, _mm256_mul_epi32(x, wu));
            }
            if (k == REGLU)
                g = _mm256_and_si256(g, _mm256_cmpgt_epi64(g, zero));
            if (k == HARDSWISH) {
                __m256i f = _mm256_add_epi64(g, three);
                f = _mm256_and_si256(f, _mm256_cmpgt_epi64(f, zero));
                f = _mm256_blendv_epi8(f, six, _mm256_cmpgt_epi64(f, six));
                g = _mm256_mul_epi32(g, f);
            }
            _mm256_storeu_si256((__m256i *)(z + j), _mm256_mul_epi32(g, u));
        }
        for (size_t j = h4; j < p->h; ++j)
            z[j] = gate_at(p, k, b, j);
        for (size_t t = 0; t < p->o; ++t) {
            const int64_t *dt = p->dt + t * p->h;
            __m256i acc = zero;
            for (size_t j = 0; j < h4; j += 4) {
                __m256i a = _mm256_loadu_si256((const __m256i *)(z + j));
                __m256i w = _mm256_loadu_si256((const __m256i *)(dt + j));
                acc = _mm256_add_epi64(acc, product4(a, w));
            }
            int64_t lanes[4];
            _mm256_storeu_si256((__m256i *)lanes, acc);
            int64_t sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
            r->y[b * p->o + t] = sum + dot_tail(z, dt, h4, p->h);
        }
    }
}

AVX512F static void avx512f(const struct inputs *p, enum kind k, struct results *r)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i three = _mm512_set1_epi64(3), six = _mm512_set1_epi64(6);
    size_t h8 = p->h / 8 * 8;
    for (size_t b = 0; b < p->b; ++b) {
        int64_t *z = r->z + b * p->h;
        for (size_t j = 0; j < h8; j += 8) {
            __m512i g = zero, u = zero;
            for (size_t i = 0; i < p->d; ++i) {
                __m512i x = _mm512_set1_epi64(p->x[b * p->d + i]);
                size_t off = i * p->h + j;
                __m512i wg = _mm512_loadu_si512(p->wg + off);
                __m512i wu = _mm512_loadu_si512(p->wu + off);
                g = _mm512_add_epi64(g, _mm512_mul_epi32(x, wg));
                u = _mm512_add_epi64(u, _mm512_mul_epi32(x, wu));
            }
            if (k == REGLU)
                g = _mm512_max_epi64(g, zero);
            if (k == HARDSWISH) {
                __m512i f = _mm512_add_epi64(g, three);
                f = _mm512_min_epi64(six, _mm512_max_epi64(f, zero));
                g = _mm512_mul_epi32(g, f);
            }
            _mm512_storeu_si512(z + j, _mm512_mul_epi32(g, u));
        }
        for (size_t j = h8; j < p->h; ++j)
            z[j] = gate_at(p, k, b, j);
        for (size_t t = 0; t < p->o; ++t) {
            const int64_t *dt = p->dt + t * p->h;
            __m512i acc = zero;
            for (size_t j = 0; j < h8; j += 8) {
                __m512i a = _mm512_loadu_si512(z + j);
                __m512i w = _mm512_loadu_si512(dt + j);
                acc = _mm512_add_epi64(acc, product8(a, w));
            }
            int64_t sum = _mm512_reduce_add_epi64(acc);
            r->y[b * p->o + t] = sum + dot_tail(z, dt, h8, p->h);
        }
    }
}
#endif

size_t discover(struct engine engines[3])
{
    size_t n = 0;
    engines[n++] = (struct engine){"scalar", scalar};
#ifdef USE_VECTOR
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (struct engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (struct engine){"avx512f", avx512f};
#endif
    return n;
}
