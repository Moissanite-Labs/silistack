#include "kernels.h"

#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

/* Ceiling division preserves the inclusive test. Even the largest product
 * plus den - 1 is strictly below 2^64. */
static uint32_t cutoff(uint32_t peak, uint32_t num, uint32_t den)
{
    return (uint32_t)(((uint64_t)peak * num + den - 1) / den);
}

static size_t above(const uint32_t *w, size_t n, uint32_t limit)
{
    size_t i = 0;
    while (i < n && w[i] >= limit)
        ++i;
    return i;
}

static size_t scalar_min_p(const uint32_t *w, size_t n, uint32_t num, uint32_t den)
{
    return above(w, n, cutoff(w[0], num, den));
}

static uint32_t scalar_mass(const uint32_t *w, size_t n)
{
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i)
        sum += w[i];
    return sum;
}

static size_t scalar_nucleus(const uint32_t *w, size_t n, uint32_t target)
{
    uint32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += w[i];
        if (sum >= target)
            return i + 1;
    }
    return n;
}

/* For integer masses, prefix > draw iff prefix >= draw + 1. The draw
 * excludes the total, so this addition cannot wrap. */
static size_t scalar_sample(const uint32_t *w, size_t n, uint32_t draw)
{
    return scalar_nucleus(w, n, draw + 1) - 1;
}

const struct kernels scalar = {
    "scalar", scalar_nucleus, scalar_min_p, scalar_mass, scalar_sample
};

/* Every partial sum consists of disjoint non-negative terms, hence fits
 * in an unsigned lane. Fold using packed adds even for the final pair. */
AVX2 static inline uint32_t fold8(__m256i v)
{
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                              _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return (uint32_t)_mm_cvtsi128_si32(s);
}

AVX2 static inline __m256i load8(const uint32_t *w)
{
    return _mm256_loadu_si256((const __m256i_u *)w);
}

AVX2 static uint32_t mass8(const uint32_t *w, size_t n)
{
    __m256i s = _mm256_setzero_si256();
    size_t i = 0;
    for (; n - i >= 8; i += 8)
        s = _mm256_add_epi32(s, load8(w + i));
    return fold8(s) + scalar_mass(w + i, n - i);
}

AVX2 static size_t min_p8(const uint32_t *w, size_t n, uint32_t num, uint32_t den)
{
    uint32_t limit = cutoff(w[0], num, den);
    __m256i bound = _mm256_broadcastd_epi32(_mm_cvtsi64_si128(limit));
    size_t i = 0;
    for (; n - i >= 8; i += 8) {
        __m256i v = load8(w + i);
        __m256i ge = _mm256_cmpeq_epi32(_mm256_min_epu32(v, bound), bound);
        unsigned below = ~(unsigned)_mm256_movemask_epi8(ge);
        if (below)
            return i + (unsigned)__builtin_ctz(below) / 4;
    }
    return i + above(w + i, n - i, limit);
}

/* Discard a block only if its entire mass falls short. The residual
 * target stays positive. Narrow the crossing block to one vector before
 * resolving the exact boundary in index order. */
AVX2 static size_t nucleus8(const uint32_t *w, size_t n, uint32_t target)
{
    size_t i = 0;
    for (; n - i >= 64; i += 64) {
        uint32_t block = mass8(w + i, 64);
        if (block >= target)
            break;
        target -= block;
    }
    for (; n - i >= 8; i += 8) {
        uint32_t block = fold8(load8(w + i));
        if (block >= target)
            break;
        target -= block;
    }
    return i + scalar_nucleus(w + i, n - i, target);
}

AVX2 static size_t sample8(const uint32_t *w, size_t n, uint32_t draw)
{
    return nucleus8(w, n, draw + 1) - 1;
}

const struct kernels avx2 = {"AVX2", nucleus8, min_p8, mass8, sample8};

AVX512 static inline uint32_t fold16(__m512i v)
{
    return fold8(_mm256_add_epi32(_mm512_castsi512_si256(v),
                                  _mm512_extracti64x4_epi64(v, 1)));
}

AVX512 static uint32_t mass16(const uint32_t *w, size_t n)
{
    __m512i s = _mm512_setzero_si512();
    size_t i = 0;
    for (; n - i >= 16; i += 16)
        s = _mm512_add_epi32(s, _mm512_loadu_si512(w + i));
    return fold16(s) + scalar_mass(w + i, n - i);
}

AVX512 static size_t min_p16(const uint32_t *w, size_t n, uint32_t num, uint32_t den)
{
    uint32_t limit = cutoff(w[0], num, den);
    __m512i bound = _mm512_broadcastd_epi32(_mm_cvtsi64_si128(limit));
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i v = _mm512_loadu_si512(w + i);
        unsigned below = _mm512_cmplt_epu32_mask(v, bound);
        if (below)
            return i + (unsigned)__builtin_ctz(below);
    }
    return i + above(w + i, n - i, limit);
}

AVX512 static size_t nucleus16(const uint32_t *w, size_t n, uint32_t target)
{
    size_t i = 0;
    for (; n - i >= 128; i += 128) {
        uint32_t block = mass16(w + i, 128);
        if (block >= target)
            break;
        target -= block;
    }
    for (; n - i >= 16; i += 16) {
        uint32_t block = fold16(_mm512_loadu_si512(w + i));
        if (block >= target)
            break;
        target -= block;
    }
    return i + scalar_nucleus(w + i, n - i, target);
}

AVX512 static size_t sample16(const uint32_t *w, size_t n, uint32_t draw)
{
    return nucleus16(w, n, draw + 1) - 1;
}

const struct kernels avx512 = {"AVX-512F", nucleus16, min_p16, mass16, sample16};
