#include "internal.h"
#include <immintrin.h>

int decode_avx512(Rans *r, size_t rounds, uint32_t *out)
{
    if (!valid_input(r, rounds))
        return 0;
    uint32_t packed[256];
    const uint32_t *table = compact_slots(r, packed);
    const __m512i mask = _mm512_set1_epi32((1 << r->m) - 1);
    const __m512i digit_max = _mm512_set1_epi32((1 << r->bits) - 1);
    const __m512i symbol_mask = _mm512_set1_epi32(65535);
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i end = _mm512_loadu_si512(r->end);
    const __m128i m = _mm_cvtsi32_si128((int)r->m);
    const __m128i bits = _mm_cvtsi32_si128((int)r->bits);
    __m512i x = _mm512_loadu_si512(r->x);
    __m512i pos = _mm512_loadu_si512(r->pos);
    for (size_t row = 0; row < rounds; ++row) {
        const __m512i j = _mm512_and_si512(x, mask);
        const __m512i slot = _mm512_i32gather_epi32(j, table, 4);
        __m512i rem, f;
        if (r->m <= 8) {
            rem = _mm512_and_si512(_mm512_srli_epi32(slot, 16), _mm512_set1_epi32(255));
            f = _mm512_add_epi32(_mm512_srli_epi32(slot, 24), one);
        } else {
            rem = _mm512_i32gather_epi32(j, r->residues, 4);
            f = _mm512_add_epi32(_mm512_srli_epi32(slot, 16), one);
        }
        _mm512_storeu_si512(out + row * LANES, _mm512_and_si512(slot, symbol_mask));
        x = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srl_epi32(x, m)), rem);

        /* A lane must pass the bound check before its address is loaded. */
        __mmask16 need = _mm512_cmplt_epu32_mask(x, _mm512_set1_epi32(LOWER));
        while (need) {
            if (need & _mm512_cmpeq_epi32_mask(pos, end))
                return 0;
            const __m512i d = _mm512_mask_i32gather_epi32(
                _mm512_setzero_si512(), need, pos, r->digits, 4);
            if (_mm512_cmpgt_epu32_mask(d, digit_max))
                return 0;
            x = _mm512_or_si512(_mm512_mask_sll_epi32(x, need, x, bits), d);
            pos = _mm512_mask_add_epi32(pos, need, pos, one);
            need = _mm512_cmplt_epu32_mask(x, _mm512_set1_epi32(LOWER));
        }
    }
    _mm512_storeu_si512(r->x, x);
    _mm512_storeu_si512(r->pos, pos);
    return 1;
}

/* Restoring division. The partial remainder is < f before each bit,
 * so the trial remainder fits 17 bits. The shifted dividend accumulates
 * quotient bits from the right. */
void encode_avx512(unsigned m, const uint32_t *x, const uint32_t *f,
                   const uint32_t *c, uint32_t *out)
{
    __m512i q = _mm512_loadu_si512(x);
    __m512i rem = _mm512_setzero_si512();
    const __m512i divisor = _mm512_loadu_si512(f);
    const __m512i one = _mm512_set1_epi32(1);
    for (unsigned bit = 0; bit < 32; ++bit) {
        rem = _mm512_or_si512(_mm512_slli_epi32(rem, 1), _mm512_srli_epi32(q, 31));
        q = _mm512_slli_epi32(q, 1);
        const __mmask16 take = _mm512_cmpge_epu32_mask(rem, divisor);
        rem = _mm512_mask_sub_epi32(rem, take, rem, divisor);
        q = _mm512_mask_or_epi32(q, take, q, one);
    }
    const __m512i base = _mm512_sll_epi32(q, _mm_cvtsi32_si128((int)m));
    _mm512_storeu_si512(out, _mm512_add_epi32(base, _mm512_add_epi32(_mm512_loadu_si512(c), rem)));
}
