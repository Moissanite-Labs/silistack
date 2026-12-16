#include "engine.h"

#define NE(a, b) INV(EQ(a, b))
#define FLAG(condition, bit) (bad = OR(bad, AND((condition), SET(bit))))

#define V int64_t
#define LANES 1
#define ATTR
#define RUN scalar_tail
#define SET(x) ((int64_t)(x))
#define LOAD(x) (x)
#define STORE(x, v) ((x) = (v))
#define ADD(a, b) ((a) + (b))
#define MUL(a, b) ((a) * (b))
#define AND(a, b) ((a) & (b))
#define OR(a, b) ((a) | (b))
#define INV(a) (~(a))
#define GT(a, b) (-SET((a) > (b)))
#define EQ(a, b) (-SET((a) == (b)))
#include "kernel.inc"

static void scalar(int n, const Batch *b, const Certificate *p,
                   Certificate *a, Row faults)
{
    scalar_tail(n, b, p, a, faults, 0);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

/* Both vector paths use only a 32x32 -> 64 unsigned multiplier.
   The right operand is nonnegative and fits 32 bits. Split the left
   operand into words, keeping the low 64 bits. All mathematical results
   fit signed int64_t, including for negative scores. */
__attribute__((target("avx2")))
static inline __m256i times4(__m256i x, __m256i y)
{
    __m256i hi = _mm256_mul_epu32(_mm256_srli_epi64(x, 32), y);
    return _mm256_add_epi64(_mm256_mul_epu32(x, y), _mm256_slli_epi64(hi, 32));
}

__attribute__((target("avx512f")))
static inline __m512i times8(__m512i x, __m512i y)
{
    __m512i hi = _mm512_mul_epu32(_mm512_srli_epi64(x, 32), y);
    return _mm512_add_epi64(_mm512_mul_epu32(x, y), _mm512_slli_epi64(hi, 32));
}

#undef V
#undef LANES
#undef ATTR
#undef RUN
#undef SET
#undef LOAD
#undef STORE
#undef ADD
#undef MUL
#undef AND
#undef OR
#undef INV
#undef GT
#undef EQ
#define V __m256i
#define LANES 4
#define ATTR __attribute__((target("avx2")))
#define RUN avx2
#define SET _mm256_set1_epi64x
#define LOAD(x) _mm256_loadu_si256((const __m256i_u *)&(x))
#define STORE(x, v) _mm256_storeu_si256((__m256i_u *)&(x), (v))
#define ADD _mm256_add_epi64
#define MUL times4
#define AND _mm256_and_si256
#define OR _mm256_or_si256
#define INV(a) _mm256_xor_si256((a), SET(-1))
#define GT _mm256_cmpgt_epi64
#define EQ _mm256_cmpeq_epi64
#include "kernel.inc"

#undef V
#undef LANES
#undef ATTR
#undef RUN
#undef SET
#undef LOAD
#undef STORE
#undef ADD
#undef MUL
#undef AND
#undef OR
#undef INV
#undef GT
#undef EQ
#define V __m512i
#define LANES 8
#define ATTR __attribute__((target("avx512f")))
#define RUN avx512f
#define SET _mm512_set1_epi64
#define LOAD(x) _mm512_loadu_si512(&(x))
#define STORE(x, v) _mm512_storeu_si512(&(x), (v))
#define ADD _mm512_add_epi64
#define MUL times8
#define AND _mm512_and_si512
#define OR _mm512_or_si512
#define INV(a) _mm512_xor_si512((a), SET(-1))
#define GT(a, b) _mm512_maskz_set1_epi64(_mm512_cmpgt_epi64_mask((a), (b)), -1)
#define EQ(a, b) _mm512_maskz_set1_epi64(_mm512_cmpeq_epi64_mask((a), (b)), -1)
#include "kernel.inc"
#endif

int available(Backend paths[3])
{
    int count = 0;
    paths[count++] = (Backend){"scalar", scalar};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        paths[count++] = (Backend){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        paths[count++] = (Backend){"avx512f", avx512f};
#endif
    return count;
}
