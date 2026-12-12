#ifndef LANES_H
#define LANES_H

#include <immintrin.h>

/* All operations use signed 32-bit lanes unless explicitly widened. */
#if defined(__AVX512F__)
typedef __m512i vector;
enum { WIDTH = 16 };
#define load(p) _mm512_loadu_si512(p)
#define store(p, v) _mm512_storeu_si512(p, v)
#define broadcast _mm512_set1_epi32
#define add _mm512_add_epi32
#define subtract _mm512_sub_epi32
#define multiply _mm512_mullo_epi32
#define maximum _mm512_max_epi32
#define wide_multiply _mm512_mul_epi32
#define wide_add _mm512_add_epi64
#define odd(v) _mm512_srli_epi64(v, 32)
#define sum _mm512_reduce_add_epi32
#define wide_sum _mm512_reduce_add_epi64
#define largest _mm512_reduce_max_epi32

#elif defined(__AVX2__)
typedef __m256i vector;
enum { WIDTH = 8 };
#define load(p) _mm256_loadu_si256((const __m256i_u *)(p))
#define store(p, v) _mm256_storeu_si256((__m256i_u *)(p), (v))
#define broadcast _mm256_set1_epi32
#define add _mm256_add_epi32
#define subtract _mm256_sub_epi32
#define multiply _mm256_mullo_epi32
#define maximum _mm256_max_epi32
#define wide_multiply _mm256_mul_epi32
#define wide_add _mm256_add_epi64
#define odd(v) _mm256_srli_epi64(v, 32)
#define low(x) _mm256_castsi256_si128(x)
#define high(x) _mm256_extracti128_si256(x, 1)

static inline int32_t sum(vector v)
{
    __m128i a = _mm_add_epi32(low(v), high(v));
    a = _mm_add_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_srli_si128(a, 4)));
}

static inline int64_t wide_sum(vector v)
{
    __m128i a = _mm_add_epi64(low(v), high(v));
    return _mm_cvtsi128_si64(_mm_add_epi64(a, _mm_srli_si128(a, 8)));
}

static inline int32_t largest(vector v)
{
    __m128i a = _mm_max_epi32(low(v), high(v));
    a = _mm_max_epi32(a, _mm_srli_si128(a, 8));
    return _mm_cvtsi128_si32(_mm_max_epi32(a, _mm_srli_si128(a, 4)));
}
#else
#error Vector kernels require AVX2 or AVX-512F
#endif

/* The widening multiply takes only even lanes. Move odd lanes down as
 * 32-bit bit patterns so the second multiply also treats them as signed. */
static inline vector squares(vector v)
{
    vector shifted = odd(v);
    return wide_add(wide_multiply(v, v), wide_multiply(shifted, shifted));
}

#endif
