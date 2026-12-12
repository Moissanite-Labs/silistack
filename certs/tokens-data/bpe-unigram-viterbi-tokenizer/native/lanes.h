/* Only the vector width and predicate representation vary between builds. */
#ifndef LANES_H
#define LANES_H
#include <immintrin.h>
#include "engine.h"

#ifdef WIDE
enum { WIDTH = 16 };
typedef __m512i V;
typedef __mmask16 Pred;
#define KERNEL avx512
#define splat _mm512_set1_epi32
#define add _mm512_add_epi32
#define sub _mm512_sub_epi32
#define mul _mm512_mullo_epi32
#define both _mm512_and_si512
#define either _mm512_or_si512
#define different _mm512_xor_si512
#define without _mm512_andnot_si512
#define shl _mm512_slli_epi32
#define shr _mm512_srli_epi32
#define shift _mm512_sllv_epi32
#define eq _mm512_cmpeq_epi32_mask
#define gt _mm512_cmpgt_epi32_mask
static inline V pick(Pred p, V yes, V no) { return _mm512_mask_blend_epi32(p, no, yes); }
static inline Pred first(unsigned n) { return (Pred)((1u << n) - 1u); }
static inline V load(const uint32_t *p, Pred m) { return _mm512_maskz_loadu_epi32(m, p); }
static inline void save(uint32_t *p, Pred m, V x) { _mm512_mask_storeu_epi32(p, m, x); }
static inline V rounded_sum(V a, V b)
{
    return _mm512_cvtps_epi32(_mm512_add_ps(_mm512_cvtepi32_ps(a), _mm512_cvtepi32_ps(b)));
}
#else
enum { WIDTH = 8 };
typedef __m256i V;
typedef __m256i Pred;
#define KERNEL avx2
#define splat _mm256_set1_epi32
#define add _mm256_add_epi32
#define sub _mm256_sub_epi32
#define mul _mm256_mullo_epi32
#define both _mm256_and_si256
#define either _mm256_or_si256
#define different _mm256_xor_si256
#define without _mm256_andnot_si256
#define shl _mm256_slli_epi32
#define shr _mm256_srli_epi32
#define shift _mm256_sllv_epi32
#define eq _mm256_cmpeq_epi32
#define gt _mm256_cmpgt_epi32
static inline V pick(Pred p, V yes, V no) { return _mm256_blendv_epi8(no, yes, p); }
static inline Pred first(unsigned n)
{
    return gt(splat((int)n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}
static inline V load(const uint32_t *p, Pred m) { return _mm256_maskload_epi32((const int *)p, m); }
static inline void save(uint32_t *p, Pred m, V x) { _mm256_maskstore_epi32((int *)p, m, x); }
static inline V rounded_sum(V a, V b)
{
    return _mm256_cvtps_epi32(_mm256_add_ps(_mm256_cvtepi32_ps(a), _mm256_cvtepi32_ps(b)));
}
#endif
static inline V keep(Pred p, V v) { return pick(p, v, splat(0)); }
#endif
