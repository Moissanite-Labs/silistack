#include "engine.h"

/* Means use SCALE = lcm(1..16). The caller checks the bounds in engine.h.
 * Every operand of a narrow multiply fits signed 32 bits. Worst magnitudes
 * include M*SCALE*LIMIT, 2*SCALE*LIMIT and N^2*LIMIT^2. Full products,
 * pair sums, bias, variance differences and dots stay below 2^45. */
_Static_assert(MAX_M * SCALE * LIMIT < INT32_MAX, "scaled means");
_Static_assert(MAX_N * MAX_N * LIMIT * LIMIT < INT32_MAX, "variance");
_Static_assert((int64_t)DIM * MAX_M * SCALE * LIMIT * MAX_N * LIMIT <
               (INT64_C(1) << 45), "dot product");

#define NAME scalar
#define STEP 1
#define TARGET
#define V int64_t
#define SET(x) ((int64_t)(x))
#define LOAD(p) (*(p))
#define STORE(p,x) (*(p) = (x))
#define ADD(x,y) ((x) + (y))
#define SUB(x,y) ((x) - (y))
#define MUL(x,y) ((x) * (y))
#define NEGATIVE(x) ((x) < 0)
#include "kernel.inc"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define X86_SIMD 1

#define NAME avx2
#define STEP 4
#define TARGET __attribute__((target("avx2")))
#define V __m256i
#define SET _mm256_set1_epi64x
#define LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define STORE(p,x) _mm256_storeu_si256((__m256i *)(p), (x))
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define NEGATIVE(x) _mm256_srli_epi64((x), 63)
#include "kernel.inc"

#define NAME avx512f
#define STEP 8
#define TARGET __attribute__((target("avx512f")))
#define V __m512i
#define SET _mm512_set1_epi64
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define NEGATIVE(x) _mm512_srli_epi64((x), 63)
#include "kernel.inc"
#endif

int available(Engine engines[3])
{
    int n = 0;
    engines[n++] = (Engine){"scalar", scalar};
#ifdef X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"AVX2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (Engine){"AVX-512F", avx512f};
#endif
    return n;
}
