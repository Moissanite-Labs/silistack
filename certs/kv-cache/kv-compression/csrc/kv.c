#include "kv.h"

#if !defined(KV_SCALAR_ONLY) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__))
#define KV_SIMD 1
#include <immintrin.h>
#else
#define KV_SIMD 0
#endif

int kv_available(int isa)
{
#if KV_SIMD
    if (isa == KV_AVX512F)
        return __builtin_cpu_supports("avx512f") != 0;
    if (isa == KV_AVX2)
        return __builtin_cpu_supports("avx2") != 0;
#endif
    return isa == KV_SCALAR || isa == KV_AUTO;
}

typedef int32_t (*block_fn)(unsigned, size_t, const int8_t *, const uint8_t *);

static inline int32_t fixed_block(unsigned bits, size_t count, const int8_t *q,
                                  const uint8_t *p)
{
    const unsigned fields = 8 / bits;
    const int sign = 1 << (bits - 1);
    const int mask = (1 << bits) - 1;
    int32_t sum = 0;
    size_t i = 0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#endif
    for (; i + fields <= count; i += fields) {
        int x = *p++;
        for (unsigned j = 0; j < fields; ++j) {
            int code = (x >> (bits * j)) & mask;
            sum += q[i + j] * ((code ^ sign) - sign);
        }
    }
    for (size_t j = 0; i + j < count; ++j) {
        int code = (*p >> (bits * j)) & mask;
        sum += q[i + j] * ((code ^ sign) - sign);
    }
    return sum;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static int32_t scalar_block(unsigned bits, size_t count, const int8_t *q,
                            const uint8_t *p)
{
    if (bits == 8)
        return fixed_block(8, count, q, p);
    if (bits == 4)
        return fixed_block(4, count, q, p);
    return fixed_block(2, count, q, p);
}

#if KV_SIMD
/* Place the sign of each field at bit 7 of its own byte. Shifting
 * adjacent bytes together can only affect low bits discarded later. */
static inline __m128i unpack16(unsigned bits, const uint8_t *p)
{
    if (bits == 8)
        return _mm_loadu_si128((const __m128i_u *)p);
    if (bits == 4) {
        __m128i x = _mm_loadl_epi64((const __m128i_u *)p);
        return _mm_unpacklo_epi8(_mm_slli_epi16(x, 4), x);
    }
    __m128i x = _mm_loadu_si32(p);
    __m128i a = _mm_unpacklo_epi8(_mm_slli_epi16(x, 6), _mm_slli_epi16(x, 4));
    __m128i b = _mm_unpacklo_epi8(_mm_slli_epi16(x, 2), x);
    return _mm_unpacklo_epi16(a, b);
}

__attribute__((target("avx2")))
static int32_t avx2_block(unsigned bits, size_t count, const int8_t *q,
                          const uint8_t *p)
{
    __m256i sum = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i query = _mm_loadu_si128((const __m128i_u *)(q + i));
        __m128i packed = unpack16(bits, p + i * bits / 8);
        __m256i k = _mm256_cvtepi8_epi16(packed);
        k = _mm256_sra_epi16(k, _mm_cvtsi32_si128(8 - (int)bits));
        __m256i pair = _mm256_madd_epi16(_mm256_cvtepi8_epi16(query), k);
        sum = _mm256_add_epi32(sum, pair);
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(sum),
                              _mm256_extracti128_si256(sum, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    int32_t total = _mm_cvtsi128_si32(s);
    if (i < count)
        total += scalar_block(bits, count - i, q + i, p + i * bits / 8);
    return total;
}

__attribute__((target("avx512f")))
static int32_t avx512_block(unsigned bits, size_t count, const int8_t *q,
                            const uint8_t *p)
{
    /* Widen bytes directly to dwords. This path does not require AVX-512BW. */
    __m512i sum = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        __m128i query = _mm_loadu_si128((const __m128i_u *)(q + i));
        __m128i packed = unpack16(bits, p + i * bits / 8);
        __m512i k = _mm512_cvtepi8_epi32(packed);
        k = _mm512_sra_epi32(k, _mm_cvtsi32_si128(8 - (int)bits));
        __m512i prod = _mm512_mullo_epi32(_mm512_cvtepi8_epi32(query), k);
        sum = _mm512_add_epi32(sum, prod);
    }
    int32_t total = _mm512_reduce_add_epi32(sum);
    if (i < count)
        total += scalar_block(bits, count - i, q + i, p + i * bits / 8);
    return total;
}
#endif

int kv_scores(int isa, unsigned bits, size_t length, size_t rank,
              const int8_t *q, size_t nq, const uint8_t *cache, size_t ncache,
              const int32_t *scales, size_t nscales, int64_t *out, size_t nout)
{
    if (isa < KV_SCALAR || isa > KV_AUTO ||
        (bits != 2 && bits != 4 && bits != 8) ||
        !length || length > KV_MAX_LENGTH || !rank || rank > KV_MAX_RANK ||
        !q || !cache || !scales || !out || nq != rank || nout != length)
        return KV_INVALID;

    const size_t stride = (bits * rank + 7) / 8;
    const size_t blocks = (rank + KV_BLOCK - 1) / KV_BLOCK;
    if (length > SIZE_MAX / stride ||
        length > SIZE_MAX / sizeof(*scales) / blocks ||
        ncache != length * stride || nscales != length * blocks)
        return KV_INVALID;

    if (!kv_available(isa))
        return KV_UNAVAILABLE;
    block_fn dot = scalar_block;
#if KV_SIMD
    if (isa == KV_AVX512F || (isa == KV_AUTO && kv_available(KV_AVX512F)))
        dot = avx512_block;
    else if (isa == KV_AVX2 || (isa == KV_AUTO && kv_available(KV_AVX2)))
        dot = avx2_block;
#endif

    const unsigned tail = bits * rank % 8;
    if (tail) {
        for (size_t t = 0; t < length; ++t)
            if (cache[t * stride + stride - 1] >> tail)
                return KV_INVALID;
    }

    /* |block dot| <= 64 * 128^2 = 2^20. Multiplying by signed int32
     * and summing at most 1024 blocks bounds |score| by 2^61. */
    for (size_t t = 0; t < length; ++t) {
        int64_t score = 0;
        for (size_t i = 0; i < rank; i += KV_BLOCK) {
            size_t count = rank - i < KV_BLOCK ? rank - i : KV_BLOCK;
            int32_t d = dot(bits, count, q + i, cache + i * bits / 8);
            score += (int64_t)d * *scales++;
        }
        out[t] = score;
        cache += stride;
    }
    return KV_OK;
}
