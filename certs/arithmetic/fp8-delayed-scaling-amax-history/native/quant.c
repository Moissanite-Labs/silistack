#include "quant.h"

#include <immintrin.h>

/* The magnitude field of binary32 orders non-negative numbers
 * monotonically and puts NaNs above infinity. */
enum { FRACTION = 0x007fffff, HIDDEN = 0x00800000, INF32 = 0x7f800000 };

void quant_scalar(const uint32_t *input, uint32_t *output, size_t n,
                  unsigned fmt, unsigned sat)
{
    const unsigned width = fmt ? 2 : 3;
    const unsigned emin = fmt ? 113 : 121;  /* -14 or -6, biased by 127 */
    const uint32_t cap = fmt ? 0x7b : 0x7e;
    const uint32_t limit = fmt ? 0x47600000 : 0x43e00000;
    const uint32_t half_step = (emin - width - 1) << 23;

    for (size_t i = 0; i < n; ++i) {
        uint32_t mag = input[i] & 0x7fffffffu;
        uint32_t sign = (input[i] >> 24) & 0x80;
        if (mag > INF32) {
            output[i] = sign | 0x7f;
            continue;
        }
        if (mag <= half_step) {
            output[i] = sign | (mag ? FLUSHED : 0);
            continue;
        }

        unsigned exponent = mag >> 23;
        unsigned shift = 23 - width;
        uint32_t prefix = 0;
        if (exponent < emin)
            shift += emin - exponent;
        else
            prefix = (exponent - emin) << width;

        /* Include the leading bit in the quotient. An ordinary carry
         * then handles both binade changes and the first normal code. */
        uint32_t sig = HIDDEN | (mag & FRACTION);
        uint32_t q = sig >> shift;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem = sig & (2 * half - 1);
        q += rem > half || (rem == half && (q & 1));
        q += prefix;
        if (q > cap)
            q = (cap + !sat) | RNE_OVERFLOW;
        output[i] = sign | q | (mag > limit ? ABOVE_MAX : 0);
    }
}

/* For normals, subtracting the bias difference makes the high bits
 * of the binary32 magnitude equal the truncated FP8 code. For smaller
 * numbers, restore the leading bit and shift further by the exponent
 * deficit. A signed maximum selects the right numerator in each lane.
 *
 * To round at bit d, add 2^(d-1)-1 plus the low retained bit before
 * shifting. Variable shifts of 32 or more yield zero, including for
 * binary32 subnormals whose implicit bit is immaterial here. */
__attribute__((target("avx2")))
void quant_avx2(const uint32_t *input, uint32_t *output, size_t n,
                unsigned fmt, unsigned sat)
{
    const int bits = fmt ? 21 : 20;
    const int emin = fmt ? 113 : 121;
    const __m256i bias = _mm256_set1_epi32((emin - 1) << 23);
    const __m256i cap = _mm256_set1_epi32(fmt ? 0x7b : 0x7e);
    const __m256i limit = _mm256_set1_epi32(fmt ? 0x47600000 : 0x43e00000);
    const __m256i overflow = _mm256_add_epi32(cap, _mm256_set1_epi32(RNE_OVERFLOW + !sat));
    const __m256i zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi32(1);

    while (n >= 8) {
        __m256i x = _mm256_loadu_si256((const __m256i_u *)input);
        __m256i mag = _mm256_and_si256(x, _mm256_set1_epi32(0x7fffffff));
        __m256i sign = _mm256_and_si256(_mm256_srli_epi32(x, 24), _mm256_set1_epi32(128));
        __m256i sig = _mm256_or_si256(_mm256_and_si256(mag, _mm256_set1_epi32(FRACTION)),
                                      _mm256_set1_epi32(HIDDEN));
        __m256i num = _mm256_max_epi32(_mm256_sub_epi32(mag, bias), sig);
        __m256i d = _mm256_sub_epi32(_mm256_set1_epi32(emin + bits), _mm256_srli_epi32(mag, 23));
        d = _mm256_max_epi32(d, _mm256_set1_epi32(bits));
        __m256i odd = _mm256_and_si256(_mm256_srlv_epi32(num, d), one);
        __m256i half = _mm256_sllv_epi32(one, _mm256_sub_epi32(d, one));
        __m256i adj = _mm256_add_epi32(_mm256_sub_epi32(half, one), odd);
        __m256i q = _mm256_srlv_epi32(_mm256_add_epi32(num, adj), d);

        __m256i tiny = _mm256_andnot_si256(_mm256_cmpeq_epi32(mag, zero),
                                            _mm256_cmpeq_epi32(q, zero));
        __m256i above = _mm256_cmpgt_epi32(mag, limit);
        __m256i nan = _mm256_cmpgt_epi32(mag, _mm256_set1_epi32(INF32));
        q = _mm256_blendv_epi8(q, overflow, _mm256_cmpgt_epi32(q, cap));
        q = _mm256_or_si256(q, _mm256_and_si256(above, _mm256_set1_epi32(ABOVE_MAX)));
        q = _mm256_or_si256(q, _mm256_and_si256(tiny, _mm256_set1_epi32(FLUSHED)));
        q = _mm256_blendv_epi8(q, _mm256_set1_epi32(0x7f), nan);
        _mm256_storeu_si256((__m256i_u *)output, _mm256_or_si256(sign, q));
        input += 8;
        output += 8;
        n -= 8;
    }
    if (n)
        quant_scalar(input, output, n, fmt, sat);
}

__attribute__((target("avx512f")))
void quant_avx512(const uint32_t *input, uint32_t *output, size_t n,
                  unsigned fmt, unsigned sat)
{
    const int bits = fmt ? 21 : 20;
    const int emin = fmt ? 113 : 121;
    const __m512i bias = _mm512_set1_epi32((emin - 1) << 23);
    const __m512i cap = _mm512_set1_epi32(fmt ? 0x7b : 0x7e);
    const __m512i limit = _mm512_set1_epi32(fmt ? 0x47600000 : 0x43e00000);
    const __m512i overflow = _mm512_add_epi32(cap, _mm512_set1_epi32(RNE_OVERFLOW + !sat));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i one = _mm512_set1_epi32(1);

    while (n >= 16) {
        __m512i x = _mm512_loadu_si512(input);
        __m512i mag = _mm512_and_si512(x, _mm512_set1_epi32(0x7fffffff));
        __m512i sign = _mm512_and_si512(_mm512_srli_epi32(x, 24), _mm512_set1_epi32(128));
        __m512i sig = _mm512_or_si512(_mm512_and_si512(mag, _mm512_set1_epi32(FRACTION)),
                                      _mm512_set1_epi32(HIDDEN));
        __m512i num = _mm512_max_epi32(_mm512_sub_epi32(mag, bias), sig);
        __m512i d = _mm512_sub_epi32(_mm512_set1_epi32(emin + bits), _mm512_srli_epi32(mag, 23));
        d = _mm512_max_epi32(d, _mm512_set1_epi32(bits));
        __m512i odd = _mm512_and_si512(_mm512_srlv_epi32(num, d), one);
        __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(d, one));
        __m512i adj = _mm512_add_epi32(_mm512_sub_epi32(half, one), odd);
        __m512i q = _mm512_srlv_epi32(_mm512_add_epi32(num, adj), d);

        __mmask16 tiny = _mm512_mask_cmpeq_epi32_mask(_mm512_cmpneq_epi32_mask(mag, zero),
                                                       q, zero);
        __mmask16 above = _mm512_cmpgt_epi32_mask(mag, limit);
        __mmask16 nan = _mm512_cmpgt_epi32_mask(mag, _mm512_set1_epi32(INF32));
        q = _mm512_mask_mov_epi32(q, _mm512_cmpgt_epi32_mask(q, cap), overflow);
        q = _mm512_mask_add_epi32(q, above, q, _mm512_set1_epi32(ABOVE_MAX));
        q = _mm512_mask_mov_epi32(q, tiny, _mm512_set1_epi32(FLUSHED));
        q = _mm512_mask_mov_epi32(q, nan, _mm512_set1_epi32(0x7f));
        _mm512_storeu_si512(output, _mm512_or_si512(sign, q));
        input += 16;
        output += 16;
        n -= 16;
    }
    if (n)
        quant_scalar(input, output, n, fmt, sat);
}
