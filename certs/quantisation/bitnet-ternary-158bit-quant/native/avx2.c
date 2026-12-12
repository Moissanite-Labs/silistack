#include "simd.h"

static inline __m256i load_codes(const uint8_t *p)
{
    return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i_u *)p));
}

static inline bool invalid(__m256i code)
{
    __m256i bad = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(242));
    return _mm256_movemask_epi8(bad) != 0;
}

static inline __m256i load_words(const int32_t *p)
{
    return _mm256_loadu_si256((const __m256i_u *)p);
}

bool avx2_unpack(const uint8_t *packed, size_t k, int8_t *trits)
{
    if (!valid_row(packed, k, trits))
        return false;
    const __m256i one = _mm256_set1_epi32(1);
    while (k >= 40) {
        __m256i code = load_codes(packed);
        if (invalid(code))
            return false;
        __m256i fields = _mm256_i32gather_epi32(signs, code, 4);
        for (size_t j = 0; j < 40; j += 8) {
            __m256i v = _mm256_permutevar8x32_epi32(fields, load_words(lanes + j));
            v = _mm256_srlv_epi32(v, load_words(shifts + j));
            __m256i w = _mm256_sub_epi32(_mm256_and_si256(v, one),
                                         _mm256_and_si256(_mm256_srli_epi32(v, 1), one));
            __m128i narrow = _mm_packs_epi32(_mm256_castsi256_si128(w),
                                              _mm256_extracti128_si256(w, 1));
            _mm_storel_epi64((__m128i_u *)(trits + j), _mm_packs_epi16(narrow, narrow));
        }
        k -= 40;
        trits += 40;
        packed += 8;
    }
    return k == 0 || scalar_unpack(packed, k, trits);
}

static inline bool dot_block(const uint8_t *codes, size_t count,
                             const int32_t *planes, int32_t *sum)
{
    __m256i acc = _mm256_setzero_si256();
    for (size_t i = 0; i < count; i += 8) {
        __m256i code = load_codes(codes + i);
        if (invalid(code))
            return false;
        __m256i fields = _mm256_i32gather_epi32(signs, code, 4);
        for (int t = 0; t < 5; ++t) {
            /* Sign-extend the field to -2, 0 or 1. Only its sign matters. */
            __m256i sign = _mm256_srai_epi32(_mm256_slli_epi32(fields, 30 - 2 * t), 30);
            __m256i x = load_words(planes + DOT_BLOCK * t + i);
            acc = _mm256_add_epi32(acc, _mm256_sign_epi32(x, sign));
        }
    }
    int32_t partial[8];
    _mm256_storeu_si256((__m256i_u *)partial, acc);
    for (size_t i = 0; i < 8; ++i)
        *sum += partial[i];
    return true;
}

bool avx2_gemv(const uint8_t *packed, size_t rows, size_t k,
               const int8_t *x, int32_t *out)
{
    return dot_rows(packed, rows, k, x, out, 8, dot_block);
}

static inline bool lookup_block(const uint8_t *codes, size_t count,
                                const int32_t *table, const int32_t *fifth, int32_t *sum)
{
    const __m256i offsets = _mm256_setr_epi32(0, 81, 162, 243, 324, 405, 486, 567);
    const __m256i radix = _mm256_set1_epi32(81);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256i code = load_codes(codes + i);
        if (invalid(code))
            return false;
        __m256i neg = _mm256_cmpgt_epi32(radix, code);
        __m256i pos = _mm256_cmpgt_epi32(code, _mm256_set1_epi32(161));
        __m256i low = _mm256_sub_epi32(code, _mm256_andnot_si256(neg, radix));
        low = _mm256_sub_epi32(low, _mm256_and_si256(pos, radix));
        __m256i index = _mm256_add_epi32(offsets, low);
        __m256i lookup = _mm256_i32gather_epi32(table + 81 * i, index, 4);
        __m256i last = _mm256_sign_epi32(load_words(fifth + i), _mm256_sub_epi32(neg, pos));
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(lookup, last));
    }
    int32_t partial[8];
    _mm256_storeu_si256((__m256i_u *)partial, acc);
    for (size_t j = 0; j < 8; ++j)
        *sum += partial[j];
    return lut_sum(codes + i, count - i, table + 81 * i, fifth + i, sum);
}

bool avx2_lut4(const uint8_t *packed, size_t rows, size_t k,
               const int8_t *x, int32_t *out)
{
    return lookup_rows(packed, rows, k, x, out, lookup_block);
}
