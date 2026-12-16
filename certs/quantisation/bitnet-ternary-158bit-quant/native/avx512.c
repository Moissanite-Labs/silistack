#include "simd.h"

static inline __m512i load_codes(const uint8_t *p)
{
    return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i_u *)p));
}

static inline bool invalid(__m512i code)
{
    return _mm512_cmpgt_epi32_mask(code, _mm512_set1_epi32(242)) != 0;
}

bool avx512_unpack(const uint8_t *packed, size_t k, int8_t *trits)
{
    if (!valid_row(packed, k, trits))
        return false;
    const __m512i one = _mm512_set1_epi32(1);
    while (k >= 80) {
        __m512i code = load_codes(packed);
        if (invalid(code))
            return false;
        __m512i fields = _mm512_i32gather_epi32(code, signs, 4);
        for (size_t j = 0; j < 80; j += 16) {
            __m512i v = _mm512_permutexvar_epi32(_mm512_loadu_si512(lanes + j), fields);
            v = _mm512_srlv_epi32(v, _mm512_loadu_si512(shifts + j));
            __m512i w = _mm512_sub_epi32(_mm512_and_si512(v, one),
                                         _mm512_and_si512(_mm512_srli_epi32(v, 1), one));
            _mm_storeu_si128((__m128i_u *)(trits + j), _mm512_cvtepi32_epi8(w));
        }
        k -= 80;
        trits += 80;
        packed += 16;
    }
    return k == 0 || scalar_unpack(packed, k, trits);
}

static inline bool dot_block(const uint8_t *codes, size_t count,
                             const int32_t *planes, int32_t *sum)
{
    __m512i acc = _mm512_setzero_si512();
    for (size_t i = 0; i < count; i += 16) {
        __m512i code = load_codes(codes + i);
        if (invalid(code))
            return false;
        __m512i fields = _mm512_i32gather_epi32(code, signs, 4);
        for (int t = 0; t < 5; ++t) {
            __mmask16 pos = _mm512_test_epi32_mask(fields, _mm512_set1_epi32(1 << (2 * t)));
            __mmask16 neg = _mm512_test_epi32_mask(fields, _mm512_set1_epi32(2 << (2 * t)));
            __m512i x = _mm512_loadu_si512(planes + DOT_BLOCK * t + i);
            acc = _mm512_mask_add_epi32(acc, pos, acc, x);
            acc = _mm512_mask_sub_epi32(acc, neg, acc, x);
        }
    }
    *sum += _mm512_reduce_add_epi32(acc);
    return true;
}

bool avx512_gemv(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out)
{
    return dot_rows(packed, rows, k, x, out, 16, dot_block);
}

static inline bool lookup_block(const uint8_t *codes, size_t count,
                                const int32_t *table, const int32_t *fifth, int32_t *sum)
{
    const __m512i offsets = _mm512_setr_epi32(0, 81, 162, 243, 324, 405, 486, 567,
                                             648, 729, 810, 891, 972, 1053, 1134, 1215);
    const __m512i radix = _mm512_set1_epi32(81);
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m512i code = load_codes(codes + i);
        if (invalid(code))
            return false;
        __mmask16 neg = _mm512_cmplt_epi32_mask(code, radix);
        __mmask16 pos = _mm512_cmpgt_epi32_mask(code, _mm512_set1_epi32(161));
        __m512i low = _mm512_mask_sub_epi32(code, (__mmask16)~neg, code, radix);
        low = _mm512_mask_sub_epi32(low, pos, low, radix);
        __m512i index = _mm512_add_epi32(offsets, low);
        __m512i lookup = _mm512_i32gather_epi32(index, table + 81 * i, 4);
        __m512i last = _mm512_loadu_si512(fifth + i);
        acc = _mm512_add_epi32(acc, lookup);
        acc = _mm512_mask_add_epi32(acc, pos, acc, last);
        acc = _mm512_mask_sub_epi32(acc, neg, acc, last);
    }
    *sum += _mm512_reduce_add_epi32(acc);
    return lut_sum(codes + i, count - i, table + 81 * i, fifth + i, sum);
}

bool avx512_lut4(const uint8_t *packed, size_t rows, size_t k,
                 const int8_t *x, int32_t *out)
{
    return lookup_rows(packed, rows, k, x, out, lookup_block);
}
