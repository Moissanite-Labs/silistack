#include "rollout.h"
#include <immintrin.h>

/* A compile-time all-ones mask lets full blocks use ordinary loads and
 * stores. Only the partial final block of a row needs a run-time mask. */
static inline __mmask16 tail(size_t remaining)
{
    return (__mmask16)((1u << remaining) - 1u);
}

static inline void gae_block(__m512i den, __m512i weight, __mmask16 m,
                             const int32_t *delta, const int32_t *continuation,
                             int32_t *adv)
{
    const __m512i next = continuation ? _mm512_maskz_loadu_epi32(m, continuation)
                                      : _mm512_setzero_si512();
    const __m512i d = _mm512_maskz_loadu_epi32(m, delta);
    const __m512i residual = _mm512_mullo_epi32(den, d);
    const __m512i carry = _mm512_mullo_epi32(weight, next);
    _mm512_mask_storeu_epi32(adv, m, _mm512_add_epi32(residual, carry));
}

void gae_avx512(size_t n, size_t steps, int32_t p, int32_t q,
                const int32_t *delta, int32_t *adv)
{
    const __m512i weight = _mm512_set1_epi32(p);
    int32_t power = 1;
    for (size_t t = steps; t-- > 0;) {
        const __m512i den = _mm512_set1_epi32(power);
        const size_t end = (t+1)*n;
        size_t i = t*n;
        for (; end-i >= 16; i += 16)
            gae_block(den, weight, UINT16_MAX, delta+i,
                      t+1 == steps ? NULL : adv+i+n, adv+i);
        if (i < end)
            gae_block(den, weight, tail(end-i), delta+i,
                      t+1 == steps ? NULL : adv+i+n, adv+i);
        if (t)
            power *= q;
    }
}

static inline void ppo_block(__m512i lo, __m512i hi, __m512i c, __mmask16 m,
                             const int32_t *ratio, const int32_t *adv, int32_t *clip,
                             int32_t *dual, int32_t *outside, int32_t *clipped, int32_t *active)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i a = _mm512_maskz_loadu_epi32(m, adv);
    const __m512i r = _mm512_maskz_loadu_epi32(m, ratio);
    const __mmask16 pos = _mm512_cmpgt_epi32_mask(a, zero);
    const __mmask16 neg = _mm512_cmplt_epi32_mask(a, zero);
    const __mmask16 below = _mm512_cmplt_epi32_mask(r, lo);
    const __mmask16 above = _mm512_cmpgt_epi32_mask(r, hi);
    const __mmask16 reduced = (pos & above) | (neg & below);
    const __mmask16 live = (pos & _mm512_cmplt_epi32_mask(r, hi))
                         | (neg & _mm512_cmpgt_epi32_mask(r, lo));
    const __m512i edge = _mm512_mask_blend_epi32(pos, lo, hi);
    const __m512i selected = _mm512_mask_mov_epi32(r, reduced, edge);
    const __m512i value = _mm512_mullo_epi32(a, selected);
    const __m512i floor = _mm512_mask_max_epi32(value, neg, value, _mm512_mullo_epi32(a, c));
    _mm512_mask_storeu_epi32(clip, m, value);
    _mm512_mask_storeu_epi32(dual, m, floor);
    _mm512_mask_storeu_epi32(outside, m, _mm512_maskz_mov_epi32(below | above, one));
    _mm512_mask_storeu_epi32(clipped, m, _mm512_maskz_mov_epi32(reduced, one));
    _mm512_mask_storeu_epi32(active, m, _mm512_maskz_mov_epi32(live, one));
}

void ppo_avx512(size_t count, int32_t scale, int32_t eps, int32_t cap,
                const int32_t *ratio, const int32_t *adv, int32_t *clip,
                int32_t *dual, int32_t *outside, int32_t *clipped, int32_t *active)
{
    const __m512i lo = _mm512_set1_epi32(scale - eps);
    const __m512i hi = _mm512_set1_epi32(scale + eps);
    const __m512i c = _mm512_set1_epi32(cap);
    size_t i = 0;
    for (; count-i >= 16; i += 16)
        ppo_block(lo, hi, c, UINT16_MAX, ratio+i, adv+i, clip+i,
                  dual+i, outside+i, clipped+i, active+i);
    if (i < count)
        ppo_block(lo, hi, c, tail(count-i), ratio+i, adv+i, clip+i,
                  dual+i, outside+i, clipped+i, active+i);
}
