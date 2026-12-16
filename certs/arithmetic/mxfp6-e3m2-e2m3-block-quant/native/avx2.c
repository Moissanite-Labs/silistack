#include <immintrin.h>
#include "common.h"

static void pack(const uint8_t codes[32], uint8_t data[24])
{
    __m256i x = _mm256_loadu_si256((const __m256i_u *)codes);
    __m256i pairs = _mm256_maddubs_epi16(x, _mm256_set1_epi16(0x4001));
    __m256i words = _mm256_madd_epi16(pairs, _mm256_set1_epi32(0x10000001));
    const __m128i keep = _mm_setr_epi8(0,1,2, 4,5,6, 8,9,10, 12,13,14, -1,-1,-1,-1);
    __m256i bytes = _mm256_shuffle_epi8(words, _mm256_broadcastsi128_si256(keep));
    bytes = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0,1,2,4,5,6,0,0));
    _mm_storeu_si128((__m128i_u *)data, _mm256_castsi256_si128(bytes));
    _mm_storel_epi64((__m128i_u *)(data + 16), _mm256_extracti128_si256(bytes, 1));
}

static inline __m256i expand(const uint8_t data[24])
{
    /* Two overlapping reads stay within the payload. Each adjacent pair
       of codes occupies the low or high twelve bits of a two-byte window. */
    __m128i lo = _mm_loadu_si128((const __m128i_u *)data);
    __m128i hi = _mm_loadu_si128((const __m128i_u *)(data + 8));
    __m256i bytes = _mm256_set_m128i(hi, lo);
    __m256i windows = _mm256_shuffle_epi8(bytes, _mm256_setr_epi8(
        0,1,1,2, 3,4,4,5, 6,7,7,8,  9,10,10,11,
        4,5,5,6, 7,8,8,9, 10,11,11,12, 13,14,14,15));
    __m256i pairs = _mm256_blend_epi16(windows, _mm256_srli_epi16(windows, 4), 0xaa);
    return _mm256_or_si256(_mm256_and_si256(pairs, _mm256_set1_epi16(63)),
        _mm256_and_si256(_mm256_slli_epi16(pairs, 2), _mm256_set1_epi16(0x3f00)));
}

static void unpack(const uint8_t data[24], uint8_t codes[32])
{
    _mm256_storeu_si256((__m256i_u *)codes, expand(data));
}

typedef struct { __m256i even, odd; } lanes;

static inline lanes split(mx_format f, __m256i codes)
{
    /* The top half of the magnitude table fits in bytes after factoring
       out 8 (E3M2) or 2 (E2M3). Bits 4 and 5 select the signed factor. */
    __m128i low, high, factors;
    if (f == MX_E3M2) {
        low = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,10,12,14,16,20,24,28);
        high = _mm_setr_epi8(4,5,6,7,8,10,12,14,16,20,24,28,32,40,48,56);
        factors = _mm_setr_epi8(1,8,-1,-8,0,0,0,0,0,0,0,0,0,0,0,0);
    } else {
        low = _mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        high = _mm_setr_epi8(8,9,10,11,12,13,14,15,16,18,20,22,24,26,28,30);
        factors = _mm_setr_epi8(1,2,-1,-2,0,0,0,0,0,0,0,0,0,0,0,0);
    }
    __m256i base = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(low), codes),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(high), codes),
        _mm256_slli_epi16(codes, 3));
    __m256i index = _mm256_and_si256(_mm256_srli_epi16(codes, 4), _mm256_set1_epi8(3));
    __m256i factor = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(factors), index);
    __m256i mask = _mm256_set1_epi16(255);
    lanes v = {
        _mm256_maddubs_epi16(_mm256_and_si256(base, mask), factor),
        _mm256_maddubs_epi16(_mm256_andnot_si256(mask, base), factor)
    };
    return v;
}

static void decode(mx_format f, const uint8_t codes[32], int32_t units[32])
{
    lanes v = split(f, _mm256_loadu_si256((const __m256i_u *)codes));
    __m256i lo = _mm256_unpacklo_epi16(v.even, v.odd);
    __m256i hi = _mm256_unpackhi_epi16(v.even, v.odd);
    _mm256_storeu_si256((__m256i_u *)units, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo)));
    _mm256_storeu_si256((__m256i_u *)(units+8), _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi)));
    _mm256_storeu_si256((__m256i_u *)(units+16), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo, 1)));
    _mm256_storeu_si256((__m256i_u *)(units+24), _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi, 1)));
}

static void quantise(mx_format f, const int32_t x[32], uint8_t codes[32])
{
    const int m = f == MX_E3M2 ? 2 : 3;
    const __m256i one = _mm256_set1_epi32(1);
    for (int i = 0; i < 32; i += 8) {
        __m256i raw = _mm256_loadu_si256((const __m256i_u *)(x+i));
        __m256i sign = _mm256_and_si256(_mm256_srli_epi32(raw, 26), _mm256_set1_epi32(32));
        __m256i a = _mm256_min_epu32(_mm256_abs_epi32(raw),
                                     _mm256_set1_epi32(f == MX_E3M2 ? 114688 : 30720));
        /* Count step doublings. Subnormals share the first normal step. */
        __m256i j = _mm256_setzero_si256();
        for (int t = f == MX_E3M2 ? 2048 : 8192; t <= (f == MX_E3M2 ? 65536 : 16384); t *= 2)
            j = _mm256_sub_epi32(j, _mm256_cmpgt_epi32(a, _mm256_set1_epi32(t-1)));
        __m256i shift = _mm256_add_epi32(j, _mm256_set1_epi32(m + 6));
        __m256i half = _mm256_sllv_epi32(one, _mm256_sub_epi32(shift, one));
        __m256i odd = _mm256_and_si256(_mm256_srlv_epi32(a, shift), one);
        __m256i bias = _mm256_add_epi32(_mm256_sub_epi32(half, one), odd);
        __m256i rounded = _mm256_srlv_epi32(_mm256_add_epi32(a, bias), shift);
        __m256i c = _mm256_or_si256(sign, _mm256_add_epi32(rounded, _mm256_slli_epi32(j, m)));
        __m128i v = _mm_packus_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
        _mm_storel_epi64((__m128i_u *)(codes+i), _mm_packus_epi16(v, v));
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
    lanes x = split(f, expand(a->data));
    lanes y = split(f, expand(b->data));
    __m256i sum = _mm256_add_epi32(_mm256_madd_epi16(x.even, y.even),
                                    _mm256_madd_epi16(x.odd, y.odd));
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 8));
    v = _mm_add_epi32(v, _mm_srli_si128(v, 4));
    out->coefficient = _mm_cvtsi128_si32(v);
    return true;
}

const mx_kernel mx_avx2 = {"AVX2", pack, unpack, decode, quantise, encode, dot};
