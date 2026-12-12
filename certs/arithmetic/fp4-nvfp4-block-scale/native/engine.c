#include "engine.h"

#include <string.h>

static unsigned quantize(int32_t x, int32_t s)
{
    /* Upper codes 2, 4 and 6 own the tie. All other tests are strict. */
    int32_t a = 4 * (x < 0 ? -x : x);
    unsigned level = (a > s) + (a >= 3*s) + (a > 5*s) + (a >= 7*s)
                   + (a > 10*s) + (a >= 14*s) + (a > 20*s);
    return level | (x < 0 ? 8u : 0u);
}

static void encode(size_t blocks, size_t width, const int32_t *x,
                   const int32_t *scale, uint8_t *packed)
{
    for (size_t b = 0; b < blocks; ++b, x += width, packed += width / 2) {
        int32_t s = scale[b];
        if (!s) {
            memset(packed, 0, width / 2);
            continue;
        }
        for (size_t i = 0; i < width; i += 2)
            packed[i/2] = (uint8_t)(quantize(x[i], s) | quantize(x[i+1], s) << 4);
    }
}

static void decode(size_t blocks, size_t width, const uint8_t *packed,
                   const int32_t *scale, int32_t *twice)
{
    const int32_t q2[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};
    for (size_t b = 0; b < blocks; ++b, twice += width, packed += width / 2) {
        for (size_t i = 0; i < width; i += 2) {
            twice[i]   = scale[b] * q2[packed[i/2] & 15];
            twice[i+1] = scale[b] * q2[packed[i/2] >> 4];
        }
    }
}

static void h16(size_t count, const int64_t *x, int64_t *y)
{
    for (size_t b = 0; b < count; ++b) {
        int64_t v[16];
        for (size_t i = 0; i < 16; ++i)
            v[i] = x[i*count+b];
        for (size_t d = 1; d < 16; d *= 2)
            for (size_t i = 0; i < 16; i += 2*d)
                for (size_t j = i; j < i+d; ++j) {
                    int64_t lo = v[j], hi = v[j+d];
                    v[j] = lo + hi;
                    v[j+d] = lo - hi;
                }
        for (size_t i = 0; i < 16; ++i)
            y[i*count+b] = v[i];
    }
}

#if (defined(__x86_64__) || defined(__i386__)) && !defined(FP4_SCALAR_ONLY)
#include <immintrin.h>
#define SIMD
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

/* Pair consecutive bytes as lo + 16*hi, then narrow eight words. */
static AVX2 __m128i pack_pairs(__m128i bytes)
{
    __m128i words = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
    return _mm_packus_epi16(words, words);
}

static AVX2 __m128i unpack_pairs(__m128i bytes)
{
    __m128i both = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    return _mm_and_si128(both, _mm_set1_epi8(15));
}

static AVX2 void encode256(size_t blocks, size_t width, const int32_t *x,
                           const int32_t *scale, uint8_t *packed)
{
    for (size_t b = 0; b < blocks; ++b, x += width, packed += width / 2) {
        int32_t s = scale[b];
        if (!s) {
            memset(packed, 0, width / 2);
            continue;
        }
        for (size_t i = 0; i < width; i += 8) {
            __m256i v = _mm256_loadu_si256((const void *)(x+i));
            __m256i a = _mm256_slli_epi32(_mm256_abs_epi32(v), 2);
            __m256i q = _mm256_and_si256(_mm256_srli_epi32(v, 28), _mm256_set1_epi32(8));
            /* A true comparison supplies -1. Subtract to count crossings. */
#define CROSS(t) q = _mm256_sub_epi32(q, _mm256_cmpgt_epi32(a, _mm256_set1_epi32(t)))
            CROSS(s);
            CROSS(3*s - 1);
            CROSS(5*s);
            CROSS(7*s - 1);
            CROSS(10*s);
            CROSS(14*s - 1);
            CROSS(20*s);
#undef CROSS
            __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(q),
                                            _mm256_extracti128_si256(q, 1));
            __m128i bytes = pack_pairs(_mm_packus_epi16(words, words));
            memcpy(packed + i/2, &bytes, 4);
        }
    }
}

static AVX2 void decode256(size_t blocks, size_t width, const uint8_t *packed,
                           const int32_t *scale, int32_t *twice)
{
    __m256i lut = _mm256_setr_epi32(0,1,2,3,4,6,8,12);
    for (size_t b = 0; b < blocks; ++b, twice += width, packed += width / 2) {
        __m256i s = _mm256_set1_epi32(scale[b]);
        for (size_t i = 0; i < width; i += 8) {
            __m128i bytes = _mm_setzero_si128();
            memcpy(&bytes, packed + i/2, 4);
            __m256i idx = _mm256_cvtepu8_epi32(unpack_pairs(bytes));
            /* Permutation uses the low three bits. Code 8 already gives zero. */
            __m256i mag = _mm256_permutevar8x32_epi32(lut, idx);
            __m256i sign = _mm256_sub_epi32(_mm256_set1_epi32(8), idx);
            __m256i q2 = _mm256_sign_epi32(mag, sign);
            _mm256_storeu_si256((void *)(twice+i), _mm256_mullo_epi32(q2, s));
        }
    }
}

static AVX512 void encode512(size_t blocks, size_t width, const int32_t *x,
                             const int32_t *scale, uint8_t *packed)
{
    for (size_t b = 0; b < blocks; ++b, x += width, packed += width / 2) {
        int32_t s = scale[b];
        if (!s) {
            memset(packed, 0, width / 2);
            continue;
        }
        for (size_t i = 0; i < width; i += 16) {
            __m512i v = _mm512_loadu_si512(x+i);
            __m512i a = _mm512_slli_epi32(_mm512_abs_epi32(v), 2);
            __m512i q = _mm512_and_si512(_mm512_srli_epi32(v, 28), _mm512_set1_epi32(8));
            __m512i one = _mm512_set1_epi32(1);
#define CROSS(t) q = _mm512_mask_add_epi32(q, _mm512_cmpgt_epi32_mask(a, _mm512_set1_epi32(t)), q, one)
            CROSS(s);
            CROSS(3*s - 1);
            CROSS(5*s);
            CROSS(7*s - 1);
            CROSS(10*s);
            CROSS(14*s - 1);
            CROSS(20*s);
#undef CROSS
            __m128i bytes = pack_pairs(_mm512_cvtepi32_epi8(q));
            memcpy(packed + i/2, &bytes, 8);
        }
    }
}

static AVX512 void decode512(size_t blocks, size_t width, const uint8_t *packed,
                             const int32_t *scale, int32_t *twice)
{
    __m512i lut = _mm512_setr_epi32(0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12);
    for (size_t b = 0; b < blocks; ++b, twice += width, packed += width / 2) {
        __m512i s = _mm512_set1_epi32(scale[b]);
        for (size_t i = 0; i < width; i += 16) {
            __m128i bytes = _mm_setzero_si128();
            memcpy(&bytes, packed + i/2, 8);
            __m512i idx = _mm512_cvtepu8_epi32(unpack_pairs(bytes));
            __m512i q2 = _mm512_permutexvar_epi32(idx, lut);
            _mm512_storeu_si512(twice+i, _mm512_mullo_epi32(q2, s));
        }
    }
}

/* One coordinate per register. Each lane is a different input block. */
#define DEFINE_H16(name, attr, type, lanes, load, add, sub, store)               \
static attr void name(size_t count, const int64_t *x, int64_t *y)               \
{                                                                                \
    for (size_t b = 0; b < count; b += lanes) {                                  \
        type v[16];                                                              \
        for (size_t i = 0; i < 16; ++i)                                          \
            v[i] = load((const void *)(x+i*count+b));                             \
        for (size_t d = 1; d < 16; d *= 2)                                       \
            for (size_t i = 0; i < 16; i += 2*d)                                 \
                for (size_t j = i; j < i+d; ++j) {                               \
                    type lo = v[j], hi = v[j+d];                                 \
                    v[j] = add(lo, hi);                                          \
                    v[j+d] = sub(lo, hi);                                        \
                }                                                                \
        for (size_t i = 0; i < 16; ++i)                                          \
            store((void *)(y+i*count+b), v[i]);                                  \
    }                                                                            \
}
DEFINE_H16(h16_256, AVX2, __m256i, 4, _mm256_loadu_si256,
           _mm256_add_epi64, _mm256_sub_epi64, _mm256_storeu_si256)
DEFINE_H16(h16_512, AVX512, __m512i, 8, _mm512_loadu_si512,
           _mm512_add_epi64, _mm512_sub_epi64, _mm512_storeu_si512)
#endif

size_t available(const struct engine **engines)
{
    static const struct engine scalar = {"scalar", encode, decode, h16};
    size_t n = 0;
    engines[n++] = &scalar;
#ifdef SIMD
    static const struct engine avx2 = {"AVX2", encode256, decode256, h16_256};
    static const struct engine avx512 = {"AVX-512F", encode512, decode512, h16_512};
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = &avx2;
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2"))
        engines[n++] = &avx512;
#endif
    return n;
}
