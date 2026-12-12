#include "kernels.h"

#include <immintrin.h>
#include <string.h>

typedef __m512i Vec;
enum { LANES = 16 };

static inline Vec load(const int32_t *p) { return _mm512_loadu_si512(p); }
static inline void store(int32_t *p, Vec v) { _mm512_storeu_si512(p, v); }
static inline Vec splat(int32_t x) { return _mm512_set1_epi32(x); }
static inline Vec add(Vec a, Vec b) { return _mm512_add_epi32(a, b); }
static inline Vec mul(Vec a, Vec b) { return _mm512_mullo_epi32(a, b); }

static inline Vec unpack(const uint8_t *p)
{
    int32_t word;
    memcpy(&word, p, sizeof(word));
    const Vec shifts = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                        16, 18, 20, 22, 24, 26, 28, 30);
    return _mm512_and_si512(_mm512_srlv_epi32(splat(word), shifts), splat(3));
}

static inline int32_t reduce(Vec v) { return _mm512_reduce_add_epi32(v); }

#define KEY_KERNEL avx512f_key
#define VALUE_KERNEL avx512f_value
#include "simd.inc"
