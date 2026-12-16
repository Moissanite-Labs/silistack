#include "engine.h"

#include <stdio.h>

#define TARGET
#define EVALUATE evaluate_scalar
#define RUN scalar
#define LANES 1
#define WORD uint64_t
#define LOAD(ptr) (*(ptr))
#define STORE(ptr, x) (*(ptr) = (x))
#define ONE UINT64_C(1)
#define ADD(x, y) ((x) + (y))
#define SUB(x, y) ((x) - (y))
#define SHL(x, n) ((x) << (n))
#define MUL32(x, y) ((x) * (y))
#define WIDE_MUL(x, y) MUL32(x, y)
#define GT(x, y) ((uint64_t)((x) > (y)))
#include "formula.h"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

/* Multiply a 64-bit value by a 32-bit factor using two low-half
   products. This avoids requiring a packed 64-bit multiply extension. */
#define TARGET __attribute__((target("avx2")))
#define EVALUATE evaluate_avx2
#define RUN avx2
#define LANES 4
#define WORD __m256i
#define LOAD(ptr) _mm256_loadu_si256((const __m256i_u *)(ptr))
#define STORE(ptr, x) _mm256_storeu_si256((__m256i_u *)(ptr), (x))
#define ONE _mm256_set1_epi64x(1)
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define SHL _mm256_slli_epi64
#define MUL32 _mm256_mul_epu32
#define WIDE_MUL(x, y) ADD(MUL32(x, y), SHL(MUL32(_mm256_srli_epi64(x, 32), y), 32))
#define GT(x, y) _mm256_and_si256(_mm256_cmpgt_epi64(x, y), ONE)
#include "formula.h"

#define TARGET __attribute__((target("avx512f")))
#define EVALUATE evaluate_avx512f
#define RUN avx512f
#define LANES 8
#define WORD __m512i
#define LOAD(ptr) _mm512_loadu_si512(ptr)
#define STORE(ptr, x) _mm512_storeu_si512(ptr, x)
#define ONE _mm512_set1_epi64(1)
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define SHL _mm512_slli_epi64
#define MUL32 _mm512_mul_epu32
#define WIDE_MUL(x, y) ADD(MUL32(x, y), SHL(MUL32(_mm512_srli_epi64(x, 32), y), 32))
#define GT(x, y) _mm512_maskz_set1_epi64(_mm512_cmpgt_epi64_mask(x, y), 1)
#include "formula.h"
#endif

size_t available(struct backend list[3])
{
    size_t count = 0;
    list[count++] = (struct backend){"scalar", scalar};
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx2"))
        list[count++] = (struct backend){"AVX2", avx2};
    else
        puts("SKIP AVX2: unsupported");
    if (__builtin_cpu_supports("avx512f"))
        list[count++] = (struct backend){"AVX-512F", avx512f};
    else
        puts("SKIP AVX-512F: unsupported");
#else
    puts("SKIP AVX2 and AVX-512F: unsupported architecture");
#endif
    return count;
}
