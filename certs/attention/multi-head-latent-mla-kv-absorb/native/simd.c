#include "engine.h"

#if X86_SIMD
#include <immintrin.h>

/* Compile the packed implementation twice without raising the baseline ISA.
   Each operand is sign-extended in its own 64-bit lane. MUL reads the low
   signed 32 bits and returns the full 64-bit product, including in AVX-512F.
   The generator bounds every multiplicand, including partial sums. */
#define KERNEL __attribute__((target("avx2"))) void avx2
#define V __m256i
#define LANES 4
#define GET(ptr) _mm256_loadu_si256((const void *)(ptr))
#define PUT(ptr, v) _mm256_storeu_si256((void *)(ptr), (v))
#define SPLAT _mm256_set1_epi64x
#define MUL _mm256_mul_epi32
#include "packed.inc"
#undef KERNEL
#undef V
#undef LANES
#undef GET
#undef PUT
#undef SPLAT
#undef MUL

#define KERNEL __attribute__((target("avx512f"))) void avx512f
#define V __m512i
#define LANES 8
#define GET _mm512_loadu_si512
#define PUT _mm512_storeu_si512
#define SPLAT _mm512_set1_epi64
#define MUL _mm512_mul_epi32
#include "packed.inc"
#endif
