#include "rollout.h"
#include <immintrin.h>

static inline __m256i load8(const int32_t *src)
{
    return _mm256_loadu_si256((const __m256i_u *)src);
}

static inline void store8(int32_t *dst, __m256i v)
{
    _mm256_storeu_si256((__m256i_u *)dst, v);
}

void gae_avx2(size_t n, size_t steps, int32_t p, int32_t q,
              const int32_t *delta, int32_t *adv)
{
    const __m256i weight = _mm256_set1_epi32(p);
    int32_t power = 1;
    for (size_t t = steps; t-- > 0;) {
        const __m256i den = _mm256_set1_epi32(power);
        const size_t end = (t+1)*n;
        size_t i = t*n;
        for (; end-i >= 8; i += 8) {
            const __m256i next = t+1 == steps ? _mm256_setzero_si256() : load8(adv+i+n);
            const __m256i residual = _mm256_mullo_epi32(den, load8(delta+i));
            const __m256i carry = _mm256_mullo_epi32(weight, next);
            store8(adv+i, _mm256_add_epi32(residual, carry));
        }
        for (; i < end; ++i) {
            const int32_t next = t+1 == steps ? 0 : adv[i+n];
            adv[i] = power * delta[i] + p * next;
        }
        if (t)
            power *= q;
    }
}

void ppo_avx2(size_t count, int32_t scale, int32_t eps, int32_t cap,
              const int32_t *ratio, const int32_t *adv, int32_t *clip,
              int32_t *dual, int32_t *outside, int32_t *clipped, int32_t *active)
{
    const __m256i lo = _mm256_set1_epi32(scale - eps);
    const __m256i hi = _mm256_set1_epi32(scale + eps);
    const __m256i c = _mm256_set1_epi32(cap);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi32(1);
    size_t i = 0;
    for (; count-i >= 8; i += 8) {
        const __m256i a = load8(adv+i), r = load8(ratio+i);
        const __m256i pos = _mm256_cmpgt_epi32(a, zero);
        const __m256i neg = _mm256_cmpgt_epi32(zero, a);
        const __m256i limited = _mm256_min_epi32(hi, _mm256_max_epi32(lo, r));
        const __m256i raw = _mm256_mullo_epi32(a, r);
        const __m256i value = _mm256_min_epi32(raw, _mm256_mullo_epi32(a, limited));
        const __m256i floor = _mm256_max_epi32(value, _mm256_mullo_epi32(a, c));
        const __m256i out = _mm256_or_si256(_mm256_cmpgt_epi32(lo, r),
                                             _mm256_cmpgt_epi32(r, hi));
        const __m256i live = _mm256_or_si256(
            _mm256_and_si256(pos, _mm256_cmpgt_epi32(hi, r)),
            _mm256_and_si256(neg, _mm256_cmpgt_epi32(r, lo)));
        store8(clip+i, value);
        store8(dual+i, _mm256_blendv_epi8(value, floor, neg));
        store8(outside+i, _mm256_and_si256(one, out));
        store8(clipped+i, _mm256_and_si256(one, _mm256_cmpgt_epi32(raw, value)));
        store8(active+i, _mm256_and_si256(one, live));
    }
    if (i < count)
        ppo_scalar(count-i, scale, eps, cap, ratio+i, adv+i,
                   clip+i, dual+i, outside+i, clipped+i, active+i);
}
