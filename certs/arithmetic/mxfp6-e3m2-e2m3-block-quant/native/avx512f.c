#include <immintrin.h>
#include "common.h"

static void pack(const uint8_t codes[32], uint8_t data[24])
{
    /* Form sixteen 12-bit pairs, then eight 24-bit words in even lanes. */
    __m512i x = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i_u *)codes));
    __m512i pairs = _mm512_or_si512(_mm512_and_si512(x, _mm512_set1_epi32(63)),
        _mm512_and_si512(_mm512_srli_epi32(x, 2), _mm512_set1_epi32(0xfc0)));
    __m512i words = _mm512_or_si512(pairs, _mm512_srli_epi64(pairs, 20));
    /* Four words span three consecutive 32-bit output lanes. */
    __m512i lo = _mm512_permutexvar_epi32(
        _mm512_setr_epi32(0,2,4,8,10,12,0,0,0,0,0,0,0,0,0,0), words);
    __m512i hi = _mm512_permutexvar_epi32(
        _mm512_setr_epi32(2,4,6,10,12,14,0,0,0,0,0,0,0,0,0,0), words);
    __m512i bytes = _mm512_or_si512(
        _mm512_srlv_epi32(lo, _mm512_setr_epi32(0,8,16,0,8,16,0,0,0,0,0,0,0,0,0,0)),
        _mm512_sllv_epi32(hi, _mm512_setr_epi32(24,16,8,24,16,8,0,0,0,0,0,0,0,0,0,0)));
    _mm512_mask_storeu_epi32(data, 0x003f, bytes);
}

static inline __m512i expand(__m128i words)
{
    __m512i repeated = _mm512_permutexvar_epi32(
        _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3), _mm512_zextsi128_si512(words));
    __m512i shifts = _mm512_setr_epi32(0,6,12,18,0,6,12,18,0,6,12,18,0,6,12,18);
    return _mm512_and_si512(_mm512_srlv_epi32(repeated, shifts), _mm512_set1_epi32(63));
}

typedef struct { __m512i lo, hi; } lanes;

static inline lanes read_codes(const uint8_t data[24])
{
    __m128i lo = _mm_loadu_si128((const __m128i_u *)data);
    __m128i hi = _mm_loadu_si128((const __m128i_u *)(data+8));
    lanes v = {
        expand(_mm_shuffle_epi8(lo, _mm_setr_epi8(0,1,2,-1,3,4,5,-1,6,7,8,-1,9,10,11,-1))),
        expand(_mm_shuffle_epi8(hi, _mm_setr_epi8(4,5,6,-1,7,8,9,-1,10,11,12,-1,13,14,15,-1)))
    };
    return v;
}

static void unpack(const uint8_t data[24], uint8_t codes[32])
{
    lanes v = read_codes(data);
    _mm_storeu_si128((__m128i_u *)codes, _mm512_cvtepi32_epi8(v.lo));
    _mm_storeu_si128((__m128i_u *)(codes+16), _mm512_cvtepi32_epi8(v.hi));
}

static inline __m512i values(const int32_t *lut, __m512i codes)
{
    /* The two-table permutation uses just the low five bits. */
    __m512i a = _mm512_permutex2var_epi32(_mm512_loadu_si512(lut), codes,
                                          _mm512_loadu_si512(lut+16));
    __mmask16 negative = _mm512_test_epi32_mask(codes, _mm512_set1_epi32(32));
    return _mm512_mask_sub_epi32(a, negative, _mm512_setzero_si512(), a);
}

static void decode(mx_format f, const uint8_t codes[32], int32_t units[32])
{
    for (int i = 0; i < 32; i += 16) {
        __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i_u *)(codes+i)));
        _mm512_storeu_si512(units+i, values(mx_values(f), x));
    }
}

static void quantise(mx_format f, const int32_t x[32], uint8_t codes[32])
{
    const int m = f == MX_E3M2 ? 2 : 3;
    const __m512i one = _mm512_set1_epi32(1);
    for (int i = 0; i < 32; i += 16) {
        __m512i raw = _mm512_loadu_si512(x+i);
        __m512i sign = _mm512_and_si512(_mm512_srli_epi32(raw, 26), _mm512_set1_epi32(32));
        __m512i a = _mm512_min_epu32(_mm512_abs_epi32(raw),
                                     _mm512_set1_epi32(f == MX_E3M2 ? 114688 : 30720));
        __m512i j = _mm512_setzero_si512();
        for (int t = f == MX_E3M2 ? 2048 : 8192; t <= (f == MX_E3M2 ? 65536 : 16384); t *= 2) {
            __mmask16 next = _mm512_cmpge_epi32_mask(a, _mm512_set1_epi32(t));
            j = _mm512_mask_add_epi32(j, next, j, one);
        }
        /* Add half a step less one, restoring that unit for odd lower codes. */
        __m512i shift = _mm512_add_epi32(j, _mm512_set1_epi32(m + 6));
        __m512i half = _mm512_sllv_epi32(one, _mm512_sub_epi32(shift, one));
        __m512i odd = _mm512_and_si512(_mm512_srlv_epi32(a, shift), one);
        __m512i bias = _mm512_add_epi32(_mm512_sub_epi32(half, one), odd);
        __m512i rounded = _mm512_srlv_epi32(_mm512_add_epi32(a, bias), shift);
        __m512i offset = _mm512_sllv_epi32(j, _mm512_set1_epi32(m));
        __m512i c = _mm512_or_si512(sign, _mm512_add_epi32(rounded, offset));
        _mm_storeu_si128((__m128i_u *)(codes+i), _mm512_cvtepi32_epi8(c));
    }
}

static void encode(mx_format f, const int32_t x[32], int k, mx_block *out)
{
    int32_t y[32];
    uint8_t codes[32];
    out->scale = mx_prepare(f, x, k, y);
    quantise(f, y, codes);
    pack(codes, out->data);
}

static bool dot(mx_format f, const mx_block *a, const mx_block *b, mx_product *out)
{
    if (!mx_exponent(f, a, b, out))
        return false;
    const int32_t *lut = mx_values(f);
    lanes x = read_codes(a->data);
    lanes y = read_codes(b->data);
    __m512i lo = _mm512_mullo_epi32(values(lut, x.lo), values(lut, y.lo));
    __m512i hi = _mm512_mullo_epi32(values(lut, x.hi), values(lut, y.hi));
    out->coefficient = _mm512_reduce_add_epi32(_mm512_add_epi32(lo, hi));
    return true;
}

const mx_kernel mx_avx512f = {"AVX-512F", pack, unpack, decode, quantise, encode, dot};
