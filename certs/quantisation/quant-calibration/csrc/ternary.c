#include "ternary.h"

#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(TERNARY_SCALAR_ONLY)
#include <immintrin.h>
#define VECTOR_PATHS 1
#define AVX2 __attribute__((target("avx2,popcnt")))
#define AVX512 __attribute__((target("avx512f,bmi2,popcnt")))
#else
#define VECTOR_PATHS 0
#endif

unsigned ternary_paths(void)
{
    unsigned available = TERNARY_SCALAR;
#if VECTOR_PATHS
    if (__builtin_cpu_supports("popcnt")) {
        if (__builtin_cpu_supports("avx2"))
            available |= TERNARY_AVX2;
        if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("bmi2"))
            available |= TERNARY_AVX512;
    }
#endif
    return available;
}

static uint64_t word(const uint8_t *p)
{
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t result;
    memcpy(&result, p, sizeof result);
#else
    uint64_t result = 0;
    for (unsigned i = 0; i < 8; ++i)
        result |= (uint64_t)p[i] << (8 * i);
#endif
    return result;
}

static uint64_t count_bits(const uint8_t *masks, size_t bytes)
{
    uint64_t bits = 0;
    for (size_t i = 0; i < bytes; i += 8) {
        uint64_t m = word(masks + i);
        m -= (m >> 1) & UINT64_C(0x5555555555555555);
        m = (m & UINT64_C(0x3333333333333333)) + ((m >> 2) & UINT64_C(0x3333333333333333));
        m = (m + (m >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
        bits += (m * UINT64_C(0x0101010101010101)) >> 56;
    }
    return bits;
}

static void scalar(size_t rows, size_t blocks, const uint8_t *masks,
                   const uint8_t *signs, const int16_t *scales,
                   const int16_t *x, int64_t *y)
{
    uint64_t bit = 0;
    for (size_t r = 0; r < rows; ++r) {
        int64_t total = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const size_t i = r * blocks + b;
            uint64_t m = word(masks + 8 * i);
            int32_t dot = 0;
            while (m) {
#if defined(__GNUC__) || defined(__clang__)
                unsigned j = (unsigned)__builtin_ctzll(m);
#else
                unsigned j = 0;
                while (((m >> j) & 1) == 0)
                    ++j;
#endif
                const int32_t value = x[b * 64 + j];
                dot += (signs[bit / 8] >> (bit % 8)) & 1 ? -value : value;
                ++bit;
                m &= m - 1;
            }
            total += (int64_t)dot * scales[i];
        }
        y[r] = total;
    }
}

#if VECTOR_PATHS
__attribute__((target("popcnt")))
static uint64_t count_hardware(const uint8_t *masks, size_t bytes)
{
    uint64_t bits = 0;
    for (size_t i = 0; i < bytes; i += 8)
        bits += __builtin_popcountll(word(masks + i));
    return bits;
}

/* Read up to 64 packed sign bits beginning at an arbitrary bit offset.
 * A nonempty block guarantees at least one byte at the cursor. */
static inline uint64_t window(const uint8_t *signs, size_t bytes, size_t bit)
{
    const uint8_t *p = signs + bit / 8;
    const size_t left = bytes - bit / 8;
    const unsigned shift = bit % 8;
    if (left < 9) {
        uint64_t end = 0;
        memcpy(&end, p, left);
        return end >> shift;
    }
    /* Split the high shift so even shift == 0 is defined. */
    return (word(p) >> shift) | (((uint64_t)p[8] << 56) << (8 - shift));
}

/* Replicate each input byte 8 times and test one bit per byte lane.
 * Each 128-bit half receives its own 16-bit input. */
AVX2 static inline __m256i unpack_bits(unsigned low, unsigned high)
{
    const __m256i spread = _mm256_setr_epi8(
        0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1);
    const __m256i bit = _mm256_setr_epi8(
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128,
        1,2,4,8,16,32,64,-128, 1,2,4,8,16,32,64,-128);
    const __m256i sources = _mm256_set_epi64x(0, high, 0, low);
    const __m256i bytes = _mm256_shuffle_epi8(sources, spread);
    return _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit);
}

AVX2 static inline __m256i dot32(const int16_t *x, uint32_t mask, uint32_t signs)
{
    const __m256i present = unpack_bits(mask, mask >> 16);
    const __m256i negative = unpack_bits(signs, signs >> __builtin_popcount(mask & 65535));
    const __m256i values = _mm256_or_si256(negative, _mm256_set1_epi8(1));

    /* Each lane holds minus its inclusive population count. Complementing
     * gives a zero-based sign index, or 0xff to zero an absent coefficient. */
    __m256i rank = present;
    rank = _mm256_add_epi8(rank, _mm256_slli_si256(rank, 1));
    rank = _mm256_add_epi8(rank, _mm256_slli_si256(rank, 2));
    rank = _mm256_add_epi8(rank, _mm256_slli_si256(rank, 4));
    rank = _mm256_add_epi8(rank, _mm256_slli_si256(rank, 8));
    rank = _mm256_xor_si256(_mm256_and_si256(rank, present), _mm256_set1_epi8(-1));
    const __m256i weights = _mm256_shuffle_epi8(values, rank);
    const __m256i a = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(weights));
    const __m256i b = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(weights, 1));
    const __m256i u = _mm256_loadu_si256((const __m256i_u *)x);
    const __m256i v = _mm256_loadu_si256((const __m256i_u *)(x + 16));
    return _mm256_add_epi32(_mm256_madd_epi16(a, u), _mm256_madd_epi16(b, v));
}

AVX2 static void avx2(size_t rows, size_t blocks, const uint8_t *masks,
                      const uint8_t *signs, size_t bytes, const int16_t *scales,
                      const int16_t *x, const int16_t *last, int64_t *y)
{
    size_t bit = 0;
    for (size_t r = 0; r < rows; ++r) {
        int64_t total = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const size_t i = r * blocks + b;
            const uint64_t mask = word(masks + 8 * i);
            if (!mask)
                continue;
            const int16_t *v = b + 1 == blocks ? last : x + 64 * b;
            const uint64_t packed = window(signs, bytes, bit);
            bit += __builtin_popcountll(mask);
            const unsigned offset = __builtin_popcount((uint32_t)mask);
            const __m256i lo = dot32(v, (uint32_t)mask, (uint32_t)packed);
            const __m256i hi = dot32(v + 32, mask >> 32, (uint32_t)(packed >> offset));
            const __m256i sum = _mm256_add_epi32(lo, hi);
            __m128i pairs = _mm_add_epi32(_mm256_castsi256_si128(sum),
                                          _mm256_extracti128_si256(sum, 1));
            pairs = _mm_add_epi32(pairs, _mm_srli_si128(pairs, 8));
            pairs = _mm_add_epi32(pairs, _mm_srli_si128(pairs, 4));
            total += (int64_t)_mm_cvtsi128_si32(pairs) * scales[i];
        }
        y[r] = total;
    }
}

AVX512 static void avx512(size_t rows, size_t blocks, const uint8_t *masks,
                          const uint8_t *signs, size_t bytes, const int16_t *scales,
                          const int16_t *x, const int16_t *last, int64_t *y)
{
    size_t bit = 0;
    for (size_t r = 0; r < rows; ++r) {
        int64_t total = 0;
        for (size_t b = 0; b < blocks; ++b) {
            const size_t i = r * blocks + b;
            const uint64_t mask = word(masks + 8 * i);
            if (!mask)
                continue;
            const int16_t *v = b + 1 == blocks ? last : x + 64 * b;
            const uint64_t negative = _pdep_u64(window(signs, bytes, bit), mask);
            bit += __builtin_popcountll(mask);
            __m512i sum = _mm512_setzero_si512();
            for (unsigned j = 0; j < 64; j += 16) {
                const __m256i data = _mm256_loadu_si256((const __m256i_u *)(v + j));
                const __m512i active = _mm512_maskz_cvtepi16_epi32(mask >> j, data);
                const __m512i term = _mm512_mask_sub_epi32(
                    active, negative >> j, _mm512_setzero_si512(), active);
                sum = _mm512_add_epi32(sum, term);
            }
            total += (int64_t)_mm512_reduce_add_epi32(sum) * scales[i];
        }
        y[r] = total;
    }
}
#endif

int ternary_gemv(unsigned path, size_t rows, size_t cols,
                 const uint8_t *masks, size_t mask_bytes,
                 const uint8_t *signs, size_t sign_bytes,
                 const int16_t *scales, size_t scale_count,
                 const int16_t *x, size_t x_count, int64_t *y, size_t y_count)
{
    const unsigned available = ternary_paths();
    if (path == TERNARY_AUTO)
        path = available & TERNARY_AVX512 ? TERNARY_AVX512 :
               available & TERNARY_AVX2 ? TERNARY_AVX2 : TERNARY_SCALAR;
    if (!(path & available) || (path & (path - 1)))
        return TERNARY_UNSUPPORTED;
    if (!masks || (!signs && sign_bytes) || !scales || !x || !y ||
        !rows || !cols || rows > INT32_MAX || cols > INT32_MAX ||
        rows > SIZE_MAX / sizeof(*y) || cols > SIZE_MAX / sizeof(*x))
        return TERNARY_ARGUMENT;

    const size_t blocks = (cols + 63) / 64;
    if (rows > SIZE_MAX / 8 / blocks)
        return TERNARY_ARGUMENT;
    if (x_count != cols || y_count != rows || scale_count != rows * blocks ||
        mask_bytes != 8 * rows * blocks)
        return TERNARY_FORMAT;
    const size_t tail = cols % 64;
    if (tail) {
        for (size_t r = 0; r < rows; ++r) {
            if (word(masks + 8 * ((r + 1) * blocks - 1)) >> tail)
                return TERNARY_FORMAT;
        }
    }
    uint64_t nnz;
#if VECTOR_PATHS
    if (path != TERNARY_SCALAR)
        nnz = count_hardware(masks, mask_bytes);
    else
#endif
        nnz = count_bits(masks, mask_bytes);
    if (sign_bytes != (nnz + 7) / 8 ||
        ((nnz % 8) && (signs[sign_bytes - 1] >> (nnz % 8))))
        return TERNARY_FORMAT;

    /* A block contributes at most 64 * 2^15 before scaling. Even with
     * full-scale inputs the row magnitude is below 2^31 * 2^30. */
    if (path == TERNARY_SCALAR) {
        scalar(rows, blocks, masks, signs, scales, x, y);
        return TERNARY_OK;
    }
#if VECTOR_PATHS
    int16_t padded[64] = {0};
    const int16_t *last = x + (blocks - 1) * 64;
    if (tail) {
        memcpy(padded, last, tail * sizeof *x);
        last = padded;
    }
    if (path == TERNARY_AVX2)
        avx2(rows, blocks, masks, signs, sign_bytes, scales, x, last, y);
    else
        avx512(rows, blocks, masks, signs, sign_bytes, scales, x, last, y);
    return TERNARY_OK;
#else
    return TERNARY_UNSUPPORTED;
#endif
}
