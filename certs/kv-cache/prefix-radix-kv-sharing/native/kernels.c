#include "engine.h"
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define X86_SIMD 1
#include <immintrin.h>
#endif

const Engine *engines[MAX_ENGINES];
int count;

#define MATCHER(name, type, vector_loop)                                       \
    static void name(const type *x, const type *y, const Pair *pairs,           \
                     size_t n, Match *output)                                  \
    {                                                                          \
        for (size_t j = 0; j < n; ++j) {                                       \
            Pair p = pairs[j];                                                 \
            size_t limit = p.nx < p.ny ? p.nx : p.ny;                          \
            const type *a = x + p.x, *b = y + p.y;                             \
            size_t i = 0;                                                      \
            vector_loop                                                        \
            while (i < limit && a[i] == b[i])                                  \
                ++i;                                                           \
            output[j] = (Match){i, i - i % p.block};                           \
        }                                                                      \
    }

MATCHER(scalar32, uint32_t, )
MATCHER(scalar64, uint64_t, )

#define Word int64_t
#define WIDTH 1
#define TARGET
#define EQ(a, b) (-(int64_t)((a) == (b)))
#define GT(a, b) (-(int64_t)((a) > (b)))
#define PREFILL scalar_kv
#define REPLAY scalar_lru
#include "batch.inc"
static const Engine scalar = {"scalar", scalar32, scalar64, scalar_kv, scalar_lru};

#ifdef X86_SIMD
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#define LOAD256(p) _mm256_loadu_si256((const void *)(p))
#define LOOP256(type, compare)                                                 \
    while (limit - i >= 32 / sizeof(type)) {                                   \
        __m256i eq = compare(LOAD256(a + i), LOAD256(b + i));                  \
        unsigned diff = ~(unsigned)_mm256_movemask_epi8(eq);                   \
        if (diff) {                                                            \
            i += (unsigned)__builtin_ctz(diff) / sizeof(type);                 \
            break;                                                             \
        }                                                                      \
        i += 32 / sizeof(type);                                                \
    }

AVX2 MATCHER(avx2_32, uint32_t, LOOP256(uint32_t, _mm256_cmpeq_epi32))
AVX2 MATCHER(avx2_64, uint64_t, LOOP256(uint64_t, _mm256_cmpeq_epi64))

#define LOOP512(type, compare)                                                 \
    while (limit - i >= 64 / sizeof(type)) {                                   \
        __m512i u = _mm512_loadu_si512(a + i);                                 \
        __m512i v = _mm512_loadu_si512(b + i);                                 \
        unsigned diff = compare(u, v);                                         \
        if (diff) {                                                            \
            i += (unsigned)__builtin_ctz(diff);                                \
            break;                                                             \
        }                                                                      \
        i += 64 / sizeof(type);                                                \
    }

AVX512 MATCHER(avx512_32, uint32_t, LOOP512(uint32_t, _mm512_cmpneq_epi32_mask))
AVX512 MATCHER(avx512_64, uint64_t, LOOP512(uint64_t, _mm512_cmpneq_epi64_mask))

/* Signed 64-bit vector operations use only adds, subtracts, compares and
   bitwise selects. No 64-bit multiply extension is required. */
typedef int64_t V4 __attribute__((vector_size(32)));
typedef int64_t V8 __attribute__((vector_size(64)));
#define Word V4
#define WIDTH 4
#define TARGET AVX2
#define EQ(a, b) ((a) == (b))
#define GT(a, b) ((a) > (b))
#define PREFILL avx2_kv
#define REPLAY avx2_lru
#include "batch.inc"
#define Word V8
#define WIDTH 8
#define TARGET AVX512
#define EQ(a, b) ((a) == (b))
#define GT(a, b) ((a) > (b))
#define PREFILL avx512_kv
#define REPLAY avx512_lru
#include "batch.inc"

static const Engine avx2 = {"avx2", avx2_32, avx2_64, avx2_kv, avx2_lru};
static const Engine avx512 = {"avx512f", avx512_32, avx512_64, avx512_kv, avx512_lru};
#endif

void dispatch(void)
{
    count = 0;
    engines[count++] = &scalar;
#ifdef X86_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = &avx2;
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = &avx512;
#endif
}
