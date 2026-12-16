#include "engine.h"

#include <stdlib.h>
#include <string.h>

/* R = 2^32. (p-2)p = -1 mod R since (p-1)^2 is divisible by R.
   For x,y < p, xy + ((xy(p-2)) mod R)p is divisible by R and < 2pR.
   One subtraction therefore suffices, even in the packed kernels. */
#define R_MOD_P 301989884u
#define R2_MOD_P 932051910u

static inline Word scalar_mul(Word x, Word y) {
    uint64_t t = (uint64_t)x * y;
    Word m = (Word)t * (PRIME - 2u);
    Word u = (Word)((t + (uint64_t)m * PRIME) >> 32);
    return u >= PRIME ? u - PRIME : u;
}

static inline Word scalar_add(Word x, Word y) {
    Word sum = x + y;
    return sum >= PRIME ? sum - PRIME : sum;
}

static inline Word scalar_sub(Word x, Word y) {
    return x >= y ? x - y : x + PRIME - y;
}

static Word power(Word x, size_t n) {
    Word y = 1;
    while (n) {
        if (n & 1) y = (uint64_t)y * x % PRIME;
        x = (uint64_t)x * x % PRIME;
        n >>= 1;
    }
    return y;
}

size_t ceil_pow2(size_t n) {
    size_t size = 1;
    while (size < n) {
        if (size > SIZE_MAX / 2) return 0;
        size *= 2;
    }
    return size;
}

void plan_free(Plan *plan) {
    free(plan->reverse);
    free(plan->roots[0]);
    free(plan->roots[1]);
    *plan = (Plan){0};
}

bool plan_init(Plan *plan, size_t n) {
    if (n == 0 || n > MAX_NTT || (n & (n - 1))) return false;
    plan->n = n;
    plan->reverse = calloc(n, sizeof(Word));
    plan->roots[0] = calloc(n, sizeof(Word));
    plan->roots[1] = calloc(n, sizeof(Word));
    if (!plan->reverse || !plan->roots[0] || !plan->roots[1]) {
        plan_free(plan);
        return false;
    }
    for (size_t i = 1; i < n; ++i) {
        plan->reverse[i] = (plan->reverse[i / 2] >> 1) + (i % 2) * (n / 2);
    }
    for (unsigned inv = 0; inv <= 1; ++inv) {
        for (size_t h = 1; h < n; h *= 2) {
            size_t exp = (PRIME - 1) / (2 * h);
            Word step = power(3, inv ? PRIME - 1 - exp : exp);
            Word *w = plan->roots[inv] + h;
            w[0] = R_MOD_P;
            for (size_t j = 1; j < h; ++j) w[j] = (uint64_t)w[j-1] * step % PRIME;
        }
    }
    plan->scale = scalar_mul(power((Word)n, PRIME - 2), R2_MOD_P);
    return true;
}

static Maps offset(Maps x, size_t k) {
    return (Maps){x.a + k, x.b + k};
}

enum Step { UP, DOWN, INCLUSIVE };

/* Instantiate the same butterfly and scan schedule on three word types. */
#define ATTR
#define WIDTH 1
#define V Word
#define OP(name) scalar_##name
#define LOAD(x) (*(x))
#define STORE(x,y) (*(x) = (y))
#define SPLAT(x) (x)
#include "kernels.inc"

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

#define ATTR __attribute__((target("avx2")))
#define WIDTH 8
#define V __m256i
#define OP(name) avx2_##name
#define LOAD(x) _mm256_loadu_si256((const V *)(x))
#define STORE(x,y) _mm256_storeu_si256((V *)(x), (y))
#define SPLAT(x) _mm256_set1_epi32((int)(x))
#define ADD32 _mm256_add_epi32
#define SUB32 _mm256_sub_epi32
#define MIN32 _mm256_min_epu32
#define ADD64 _mm256_add_epi64
#define MUL64 _mm256_mul_epu32
#define SHIFT _mm256_srli_epi64
#define MERGE _mm256_or_si256
#include "kernels.inc"

#define ATTR __attribute__((target("avx512f")))
#define WIDTH 16
#define V __m512i
#define OP(name) avx512_##name
#define LOAD(x) _mm512_loadu_si512(x)
#define STORE(x,y) _mm512_storeu_si512((x), (y))
#define SPLAT(x) _mm512_set1_epi32((int)(x))
#define ADD32 _mm512_add_epi32
#define SUB32 _mm512_sub_epi32
#define MIN32 _mm512_min_epu32
#define ADD64 _mm512_add_epi64
#define MUL64 _mm512_mul_epu32
#define SHIFT _mm512_srli_epi64
#define MERGE _mm512_or_si512
#include "kernels.inc"
#endif

size_t available(const Engine *list[3]) {
    size_t count = 0;
    list[count++] = &scalar_engine;
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) list[count++] = &avx2_engine;
    if (__builtin_cpu_supports("avx512f")) list[count++] = &avx512_engine;
#endif
    return count;
}

void convolve(const Engine *e, const Plan *plan, Word *x, Word *y) {
    e->ntt(plan, x, false);
    e->ntt(plan, y, false);
    e->product(x, y, plan->n);
    e->ntt(plan, x, true);
}
