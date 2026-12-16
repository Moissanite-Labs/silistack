#include "kernels.h"

#include <immintrin.h>
#include <string.h>

typedef __m256i Vec;
enum { LANES = 8 };

static inline Vec load(const int32_t *p) { Vec v; memcpy(&v, p, sizeof(v)); return v; }
static inline void store(int32_t *p, Vec v) { memcpy(p, &v, sizeof(v)); }
static inline Vec splat(int32_t x) { return _mm256_set1_epi32(x); }
static inline Vec add(Vec a, Vec b) { return _mm256_add_epi32(a, b); }
static inline Vec mul(Vec a, Vec b) { return _mm256_mullo_epi32(a, b); }

static inline Vec unpack(const uint8_t *p)
{
    uint16_t word;
    memcpy(&word, p, sizeof(word));
    const Vec shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    return _mm256_and_si256(_mm256_srlv_epi32(splat(word), shifts), splat(3));
}

static inline int32_t reduce(Vec v)
{
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_add_epi32(h, _mm_srli_si128(h, 8));
    h = _mm_add_epi32(h, _mm_srli_si128(h, 4));
    return _mm_cvtsi128_si32(h);
}

#define KEY_KERNEL avx2_key
#define VALUE_KERNEL avx2_value
#include "simd.inc"
