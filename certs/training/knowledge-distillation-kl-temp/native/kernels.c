#include "batch.h"
#include <stdbool.h>

static void scalar_kl(const Inputs *in, Results *out)
{
    for (int i = 0; i < ROWS; ++i) {
        int64_t f = 0, r = 0;
        bool equal = true;
        for (int j = 0; j < K; ++j) {
            int64_t a = in->v[A + j][i], b = in->v[B + j][i];
            f += (DEN >> a) * (b - a);
            r += (DEN >> b) * (a - b);
            equal &= a == b;
        }
        out->v[FORWARD][i] = f;
        out->v[REVERSE][i] = r;
        out->v[DEFECT][i] = f > r ? f - r : r - f;
        out->v[GIBBS][i] = equal ? (f == 0 && r == 0) : (f > 0 && r > 0);
    }
}

static void scalar_logits(const Inputs *in, Results *out)
{
    for (int i = 0; i < ROWS; ++i) {
        int64_t t_sum = 0, s_sum = 0, raw = 0;
        for (int j = 0; j < K; ++j) {
            int64_t t = in->v[T + j][i], s = in->v[S + j][i];
            t_sum += t;
            s_sum += s;
            raw += (s - t) * (s - t);
        }
        int64_t gauge = (s_sum - t_sum) * (s_sum - t_sum);
        out->v[RAW][i] = K * raw;
        out->v[CENTER][i] = K * raw - gauge;
        out->v[GAUGE][i] = gauge;
        int64_t h[K], total = 0;
        for (int j = 0; j < K; ++j) {
            int64_t ct = K * in->v[T + j][i] - t_sum;
            int64_t cs = K * in->v[S + j][i] - s_sum;
            out->v[GRAD + j][i] = cs - ct;
            h[j] = cs * cs - ct * ct;
            total += h[j];
        }
        for (int j = 0; j < K; ++j)
            out->v[SECOND + j][i] = K * h[j] - total;
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))

_Static_assert(K == 8 && ROWS >= 8, "three-bit scaling and full final vector");

/* All multiplicands fit in signed 32 bits. Widen signed low halves to
   64-bit products and accumulate in 64 bits. No AVX-512DQ instructions.
   The final unaligned vector overlaps its predecessor by up to seven
   rows, so even the tail is independently recomputed by each SIMD path. */
static inline AVX2 __m256i load4(const int64_t *p)
{
    return _mm256_loadu_si256((const __m256i_u *)p);
}

static inline AVX2 void store4(int64_t *p, __m256i x)
{
    _mm256_storeu_si256((__m256i_u *)p, x);
}

static AVX2 void avx2_kl(const Inputs *in, Results *out)
{
    const __m256i zero = _mm256_setzero_si256(), den = _mm256_set1_epi64x(DEN);
    for (int base = 0; base < ROWS; base += 4) {
        int i = base + 4 <= ROWS ? base : ROWS - 4;
        __m256i f = zero, r = zero, diff = zero;
        for (int j = 0; j < K; ++j) {
            __m256i a = load4(&in->v[A + j][i]);
            __m256i b = load4(&in->v[B + j][i]);
            __m256i d = _mm256_sub_epi64(b, a);
            f = _mm256_add_epi64(f, _mm256_mul_epi32(_mm256_srlv_epi64(den, a), d));
            r = _mm256_sub_epi64(r, _mm256_mul_epi32(_mm256_srlv_epi64(den, b), d));
            diff = _mm256_or_si256(diff, d);
        }
        __m256i gap = _mm256_sub_epi64(f, r);
        __m256i sign = _mm256_cmpgt_epi64(zero, gap);
        __m256i abs_gap = _mm256_sub_epi64(_mm256_xor_si256(gap, sign), sign);
        __m256i equal = _mm256_cmpeq_epi64(diff, zero);
        __m256i vanish = _mm256_cmpeq_epi64(_mm256_or_si256(f, r), zero);
        __m256i positive = _mm256_and_si256(_mm256_cmpgt_epi64(f, zero),
                                            _mm256_cmpgt_epi64(r, zero));
        __m256i ok = _mm256_blendv_epi8(positive, vanish, equal);
        store4(&out->v[FORWARD][i], f);
        store4(&out->v[REVERSE][i], r);
        store4(&out->v[DEFECT][i], abs_gap);
        store4(&out->v[GIBBS][i], _mm256_srli_epi64(ok, 63));
    }
}

static AVX2 void avx2_logits(const Inputs *in, Results *out)
{
    const __m256i zero = _mm256_setzero_si256();
    for (int base = 0; base < ROWS; base += 4) {
        int i = base + 4 <= ROWS ? base : ROWS - 4;
        __m256i ts = zero, ss = zero, raw = zero;
        for (int j = 0; j < K; ++j) {
            __m256i t = load4(&in->v[T + j][i]);
            __m256i s = load4(&in->v[S + j][i]);
            ts = _mm256_add_epi64(ts, t);
            ss = _mm256_add_epi64(ss, s);
            __m256i d = _mm256_sub_epi64(s, t);
            raw = _mm256_add_epi64(raw, _mm256_mul_epi32(d, d));
        }
        __m256i sum = _mm256_sub_epi64(ss, ts);
        __m256i gauge = _mm256_mul_epi32(sum, sum);
        raw = _mm256_slli_epi64(raw, 3);
        store4(&out->v[RAW][i], raw);
        store4(&out->v[GAUGE][i], gauge);
        store4(&out->v[CENTER][i], _mm256_sub_epi64(raw, gauge));
        __m256i h[K], total = zero;
        for (int j = 0; j < K; ++j) {
            __m256i ct = _mm256_sub_epi64(_mm256_slli_epi64(load4(&in->v[T+j][i]), 3), ts);
            __m256i cs = _mm256_sub_epi64(_mm256_slli_epi64(load4(&in->v[S+j][i]), 3), ss);
            store4(&out->v[GRAD + j][i], _mm256_sub_epi64(cs, ct));
            h[j] = _mm256_sub_epi64(_mm256_mul_epi32(cs, cs), _mm256_mul_epi32(ct, ct));
            total = _mm256_add_epi64(total, h[j]);
        }
        for (int j = 0; j < K; ++j)
            store4(&out->v[SECOND + j][i], _mm256_sub_epi64(_mm256_slli_epi64(h[j], 3), total));
    }
}

static AVX512F void avx512_kl(const Inputs *in, Results *out)
{
    const __m512i zero = _mm512_setzero_si512(), den = _mm512_set1_epi64(DEN);
    for (int base = 0; base < ROWS; base += 8) {
        int i = base + 8 <= ROWS ? base : ROWS - 8;
        __m512i f = zero, r = zero;
        __mmask8 same = 0xff;
        for (int j = 0; j < K; ++j) {
            __m512i a = _mm512_loadu_si512(&in->v[A + j][i]);
            __m512i b = _mm512_loadu_si512(&in->v[B + j][i]);
            __m512i p = _mm512_srlv_epi64(den, a), q = _mm512_srlv_epi64(den, b);
            f = _mm512_add_epi64(f, _mm512_mul_epi32(p, _mm512_sub_epi64(b, a)));
            r = _mm512_add_epi64(r, _mm512_mul_epi32(q, _mm512_sub_epi64(a, b)));
            same &= _mm512_cmpeq_epi64_mask(a, b);
        }
        __mmask8 positive = _mm512_cmpgt_epi64_mask(_mm512_min_epi64(f, r), zero);
        __mmask8 vanish = _mm512_cmpeq_epi64_mask(_mm512_or_si512(f, r), zero);
        __mmask8 valid = (same & vanish) | (~same & positive);
        _mm512_storeu_si512(&out->v[FORWARD][i], f);
        _mm512_storeu_si512(&out->v[REVERSE][i], r);
        _mm512_storeu_si512(&out->v[DEFECT][i], _mm512_abs_epi64(_mm512_sub_epi64(f, r)));
        _mm512_storeu_si512(&out->v[GIBBS][i], _mm512_maskz_set1_epi64(valid, 1));
    }
}

static AVX512F void avx512_logits(const Inputs *in, Results *out)
{
    const __m512i zero = _mm512_setzero_si512();
    for (int base = 0; base < ROWS; base += 8) {
        int i = base + 8 <= ROWS ? base : ROWS - 8;
        __m512i sum = zero, both = zero, raw = zero;
        __m512i d[K], u[K];
        for (int j = 0; j < K; ++j) {
            __m512i t = _mm512_loadu_si512(&in->v[T + j][i]);
            __m512i s = _mm512_loadu_si512(&in->v[S + j][i]);
            d[j] = _mm512_sub_epi64(s, t);
            u[j] = _mm512_add_epi64(s, t);
            sum = _mm512_add_epi64(sum, d[j]);
            both = _mm512_add_epi64(both, u[j]);
            raw = _mm512_add_epi64(raw, _mm512_mul_epi32(d[j], d[j]));
        }
        _mm512_storeu_si512(&out->v[RAW][i], _mm512_slli_epi64(raw, 3));
        _mm512_storeu_si512(&out->v[GAUGE][i], _mm512_mul_epi32(sum, sum));
        __m512i h[K], total = zero, energy = zero;
        for (int j = 0; j < K; ++j) {
            __m512i grad = _mm512_sub_epi64(_mm512_slli_epi64(d[j], 3), sum);
            __m512i plus = _mm512_sub_epi64(_mm512_slli_epi64(u[j], 3), both);
            _mm512_storeu_si512(&out->v[GRAD + j][i], grad);
            h[j] = _mm512_mul_epi32(grad, plus);
            total = _mm512_add_epi64(total, h[j]);
            energy = _mm512_add_epi64(energy, _mm512_mul_epi32(grad, grad));
        }
        _mm512_storeu_si512(&out->v[CENTER][i], _mm512_srli_epi64(energy, 3));
        for (int j = 0; j < K; ++j) {
            __m512i coeff = _mm512_sub_epi64(_mm512_slli_epi64(h[j], 3), total);
            _mm512_storeu_si512(&out->v[SECOND + j][i], coeff);
        }
    }
}
#endif

int dispatch(Backend list[MAX_BACKENDS])
{
    int n = 0;
    list[n++] = (Backend){"scalar", scalar_kl, scalar_logits};
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        list[n++] = (Backend){"avx2", avx2_kl, avx2_logits};
    if (__builtin_cpu_supports("avx512f"))
        list[n++] = (Backend){"avx512f", avx512_kl, avx512_logits};
#endif
    return n;
}
