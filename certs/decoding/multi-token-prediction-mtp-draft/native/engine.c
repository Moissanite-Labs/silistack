#include "engine.h"

/* Input limits: 0..16, HEAD > 0. The largest multiplicand is at most
 * 7*16^6 < 2^27. Signed low-dword products give exact 64-bit lanes without
 * extra ISA extensions. Even (7*16^6)*(16+6*32) is below 2^35. */
static void scalar_range(const Batch *in, Results *out, size_t first, size_t n)
{
    for (size_t i = first; i < n; ++i) {
        int64_t c = in->col[HEAD][i] + in->col[KV][i];
        int64_t h = 1, u = 1, hp = 1, up = 1, best = 0;
        for (int k = 0; k < K; ++k) {
            hp *= in->col[RATE + k][i];
            up *= in->col[ALPHA][i];
            int64_t margin = up * (D + k * c) - D * c * u;
            out->col[MARGIN + k][i] = margin;
            if (margin > 0)
                best = k + 1;
            h = D * h + hp;
            u = D * u + up;
        }
        out->col[HETERO][i] = h;
        out->col[UNIFORM][i] = u;
        out->col[OPTIMUM][i] = best;
        out->col[GAIN][i] = D * h - DEN * (D + K * c);

        int64_t overlap = 0, residual = 0;
        for (int x = 0; x < V; ++x) {
            int64_t p = in->col[P + x][i], q = in->col[Q + x][i];
            int64_t a = p < q ? p : q, e = p > q ? p - q : 0;
            out->col[ACCEPTED + x][i] = a;
            out->col[EXCESS + x][i] = e;
            overlap += a;
            residual += e;
        }
        out->col[OVERLAP][i] = overlap;
        out->col[RESIDUAL][i] = residual;
        int64_t f = in->col[FIRST][i];
        out->col[BIAS][i] = f * (D - f) * (in->col[AFTER_YES][i] - in->col[AFTER_NO][i]);
    }
}

static void scalar(const Batch *in, Results *out, size_t n)
{
    scalar_range(in, out, 0, n);
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define X86_DISPATCH

#define LOAD(j) _mm256_loadu_si256((const __m256i *)&in->col[j][i])
#define STORE(j, value) _mm256_storeu_si256((__m256i *)&out->col[j][i], value)

__attribute__((target("avx2")))
static void avx2(const Batch *in, Results *out, size_t n)
{
    size_t i = 0;
    const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi64x(1);
    for (; i + 4 <= n; i += 4) {
        __m256i c = _mm256_add_epi64(LOAD(HEAD), LOAD(KV));
        __m256i cost = _mm256_set1_epi64x(D), best = zero;
        __m256i h = one, u = one, hp = one, up = one;
        for (int k = 0; k < K; ++k) {
            hp = _mm256_mul_epi32(hp, LOAD(RATE + k));
            h = _mm256_add_epi64(_mm256_slli_epi64(h, 4), hp);
            up = _mm256_mul_epi32(up, LOAD(ALPHA));
            /* Compare both speeds by multiplying through their denominators. */
            __m256i prior = _mm256_slli_epi64(u, 4);
            u = _mm256_add_epi64(prior, up);
            __m256i next = _mm256_add_epi64(cost, c);
            __m256i diff = _mm256_sub_epi64(_mm256_mul_epi32(u, cost),
                                            _mm256_mul_epi32(prior, next));
            STORE(MARGIN + k, diff);
            best = _mm256_sub_epi64(best, _mm256_cmpgt_epi64(diff, zero));
            cost = next;
        }
        STORE(HETERO, h);
        STORE(UNIFORM, u);
        STORE(OPTIMUM, best);
        STORE(GAIN, _mm256_sub_epi64(_mm256_slli_epi64(h, 4), _mm256_slli_epi64(cost, 4 * K)));

        __m256i overlap = zero, residual = zero;
        for (int x = 0; x < V; ++x) {
            __m256i p = LOAD(P + x), q = LOAD(Q + x);
            __m256i mask = _mm256_cmpgt_epi64(p, q);
            __m256i a = _mm256_blendv_epi8(p, q, mask);
            __m256i e = _mm256_and_si256(mask, _mm256_sub_epi64(p, q));
            STORE(ACCEPTED + x, a);
            STORE(EXCESS + x, e);
            overlap = _mm256_add_epi64(overlap, a);
            residual = _mm256_add_epi64(residual, e);
        }
        STORE(OVERLAP, overlap);
        STORE(RESIDUAL, residual);
        __m256i f = LOAD(FIRST), b = LOAD(AFTER_YES), d = LOAD(AFTER_NO);
        __m256i joint = _mm256_mul_epi32(f, b);
        __m256i other = _mm256_mul_epi32(_mm256_sub_epi64(_mm256_set1_epi64x(D), f), d);
        __m256i product = _mm256_mul_epi32(f, _mm256_add_epi64(joint, other));
        STORE(BIAS, _mm256_sub_epi64(_mm256_slli_epi64(joint, 4), product));
    }
    scalar_range(in, out, i, n);
}
#undef LOAD
#undef STORE

#define LOAD(j) _mm512_loadu_si512(&in->col[j][i])
#define STORE(j, value) _mm512_storeu_si512(&out->col[j][i], value)

__attribute__((target("avx512f")))
static void avx512f(const Batch *in, Results *out, size_t n)
{
    size_t i = 0;
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi64(1);
    const __m512i den = _mm512_set1_epi64(D);
    for (; i + 8 <= n; i += 8) {
        __m512i c = _mm512_add_epi64(LOAD(HEAD), LOAD(KV));
        __m512i dc = _mm512_slli_epi64(c, 4), cost = den, best = zero;
        __m512i h = one, u = one, hp = one, up = one;
        for (int k = 0; k < K; ++k) {
            hp = _mm512_mul_epi32(hp, LOAD(RATE + k));
            up = _mm512_mul_epi32(up, LOAD(ALPHA));
            __m512i diff = _mm512_sub_epi64(_mm512_mul_epi32(up, cost),
                                            _mm512_mul_epi32(dc, u));
            STORE(MARGIN + k, diff);
            best = _mm512_mask_add_epi64(best, _mm512_cmpgt_epi64_mask(diff, zero), best, one);
            cost = _mm512_add_epi64(cost, c);
            h = _mm512_add_epi64(_mm512_slli_epi64(h, 4), hp);
            u = _mm512_add_epi64(_mm512_slli_epi64(u, 4), up);
        }
        STORE(HETERO, h);
        STORE(UNIFORM, u);
        STORE(OPTIMUM, best);
        STORE(GAIN, _mm512_sub_epi64(_mm512_slli_epi64(h, 4), _mm512_slli_epi64(cost, 4 * K)));

        __m512i overlap = zero, residual = zero;
        for (int x = 0; x < V; ++x) {
            __m512i p = LOAD(P + x), q = LOAD(Q + x);
            __m512i a = _mm512_min_epi64(p, q);
            __m512i e = _mm512_max_epi64(zero, _mm512_sub_epi64(p, q));
            STORE(ACCEPTED + x, a);
            STORE(EXCESS + x, e);
            overlap = _mm512_add_epi64(overlap, a);
            residual = _mm512_add_epi64(residual, e);
        }
        STORE(OVERLAP, overlap);
        STORE(RESIDUAL, residual);
        __m512i f = LOAD(FIRST);
        __m512i variance = _mm512_mul_epi32(f, _mm512_sub_epi64(den, f));
        __m512i spread = _mm512_sub_epi64(LOAD(AFTER_YES), LOAD(AFTER_NO));
        STORE(BIAS, _mm512_mul_epi32(variance, spread));
    }
    scalar_range(in, out, i, n);
}
#undef LOAD
#undef STORE
#endif

size_t detect(Engine engines[3])
{
    size_t n = 0;
    engines[n++] = (Engine){"scalar", scalar};
#ifdef X86_DISPATCH
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (Engine){"avx512f", avx512f};
#endif
    return n;
}
