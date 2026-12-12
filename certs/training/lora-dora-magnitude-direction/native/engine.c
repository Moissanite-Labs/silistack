#include "engine.h"

/* W and V are columns of the base matrix and its additive update.
   The two columns of B are the last two columns of the Hadamard matrix. */
static void scalar_range(const Batch *x, Results *y, size_t first, size_t n)
{
    static const int b[DIM][2] = {{1, 1}, {1, -1}, {-1, -1}, {-1, 1}};
    for (size_t j = first; j < n; ++j) {
        const int64_t c0 = x->c0[j], c = x->c[j], m = x->m[j], c2 = c * c;
        int64_t ww = 0, vv = 0, wv = 0, gg = 0, gv = 0;
        int64_t additive = 0, scaled = 0;
        for (size_t i = 0; i < DIM; ++i) {
            const int64_t w = x->w[i][j], v = x->v[i][j], g = x->g[i][j];
            const int64_t delta = b[i][0] * x->a[0][j] + b[i][1] * x->a[1][j];
            y->value[UPDATE + i][j] = w + delta - v;
            ww += w * w;
            vv += v * v;
            wv += w * v;
            gg += g * g;
            gv += g * v;
            additive += (v - w) * (v - w);
            scaled += (m * v - c * w) * (m * v - c * w);
        }
        y->value[NORM0][j] = ww - c0 * c0;
        y->value[NORM][j] = vv - c2;
        y->value[RADIAL][j] = gv;
        int64_t qv = 0, qq = 0;
        for (size_t i = 0; i < DIM; ++i) {
            const int64_t q = c2 * x->g[i][j] - gv * x->v[i][j];
            y->value[TANGENT + i][j] = q;
            qv += q * x->v[i][j];
            qq += q * q;
        }
        y->value[ORTHOGONAL][j] = qv;
        y->value[ENERGY][j] = c2 * c2 * gg - c2 * gv * gv - qq;
        const int64_t gap = c0 * c - wv;
        y->value[DIST_LORA][j] = additive;
        y->value[DIST_DORA][j] = scaled;
        y->value[LORA][j] = additive - (c - c0) * (c - c0) - 2 * gap;
        y->value[DORA][j] = scaled - c2 * (m - c0) * (m - c0) - 2 * m * c * gap;
    }
}

static void scalar(const Batch *x, Results *y, size_t n)
{
    scalar_range(x, y, 0, n);
}

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

#define VECTOR __m256i
#define LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define STORE(p, v) _mm256_storeu_si256((__m256i *)(p), (v))
#define ADD _mm256_add_epi64
#define SUB _mm256_sub_epi64
#define MUL _mm256_mul_epi32
#define ZERO _mm256_setzero_si256
#define KERNEL __attribute__((target("avx2"))) avx2
#include "vector.inc"
#undef VECTOR
#undef LOAD
#undef STORE
#undef ADD
#undef SUB
#undef MUL
#undef ZERO
#undef KERNEL

#define VECTOR __m512i
#define LOAD _mm512_loadu_si512
#define STORE _mm512_storeu_si512
#define ADD _mm512_add_epi64
#define SUB _mm512_sub_epi64
#define MUL _mm512_mul_epi32
#define ZERO _mm512_setzero_si512
#define KERNEL __attribute__((target("avx512f"))) avx512f
#include "vector.inc"
#endif

size_t available(Engine engines[MAX_ENGINES])
{
    size_t n = 0;
    engines[n++] = (Engine){"scalar", scalar};
#if defined(__x86_64__) || defined(__i386__)
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"AVX2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (Engine){"AVX-512F", avx512f};
#endif
    return n;
}
