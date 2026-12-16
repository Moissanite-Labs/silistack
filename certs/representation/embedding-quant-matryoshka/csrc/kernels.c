#include "kernels.h"

#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(EQ_PORTABLE)
#define EQ_SIMD 1
#include <immintrin.h>
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define EQ_SIMD 0
#endif

int eq_supported(int isa) {
    switch (isa) {
    case EQ_AUTO:
    case EQ_SCALAR:
        return 1;
#if EQ_SIMD
    case EQ_AVX2:
        return __builtin_cpu_supports("avx2") != 0;
    case EQ_AVX512F:
        return __builtin_cpu_supports("avx512f") != 0;
#endif
    default:
        return 0;
    }
}

int eq_best(void) {
    if (eq_supported(EQ_AVX512F)) return EQ_AVX512F;
    if (eq_supported(EQ_AVX2)) return EQ_AVX2;
    return EQ_SCALAR;
}

/* Count bits without requiring a hardware population count instruction. */
static unsigned ones(uint64_t x) {
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (unsigned)((x * UINT64_C(0x0101010101010101)) >> 56);
}

static int64_t matches(const uint8_t *q, const uint8_t *x, size_t d) {
    int64_t total = 0;
    while (d >= 64) {
        uint64_t a, b;
        memcpy(&a, q, sizeof a);
        memcpy(&b, x, sizeof b);
        total += ones(~(a ^ b));
        q += 8;
        x += 8;
        d -= 64;
    }
    while (d >= 8) {
        total += ones((uint8_t)~(*q++ ^ *x++));
        d -= 8;
    }
    if (d) total += ones(~(*q ^ *x) & ((1u << d) - 1u));
    return total;
}

static int64_t asymmetric(const int8_t *q, const uint8_t *x, size_t d) {
    int64_t total = 0;
    for (size_t i = 0; i < d; ++i) {
        int sign = 2 * ((x[i / 8] >> (i % 8)) & 1) - 1;
        total += sign * q[i];
    }
    return total;
}

#if EQ_SIMD
/* Count matching bits in each nibble by indexing with XOR. */
static AVX2 int64_t matches256(const uint8_t *q, const uint8_t *x, size_t d) {
    const __m256i count = _mm256_setr_epi8(
        4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0,
        4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0);
    const __m256i mask = _mm256_set1_epi8(15);
    __m256i totals = _mm256_setzero_si256();
    while (d >= 256) {
        __m256i group = _mm256_setzero_si256();
        /* At most 16 * 8 matches per byte, avoiding wraparound. */
        for (int j = 0; j < 16 && d >= 256; ++j) {
            __m256i a = _mm256_loadu_si256((const __m256i *)q);
            __m256i b = _mm256_loadu_si256((const __m256i *)x);
            __m256i diff = _mm256_xor_si256(a, b);
            __m256i lo = _mm256_and_si256(diff, mask);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(diff, 4), mask);
            __m256i hits = _mm256_add_epi8(_mm256_shuffle_epi8(count, lo),
                                            _mm256_shuffle_epi8(count, hi));
            group = _mm256_add_epi8(group, hits);
            q += 32;
            x += 32;
            d -= 256;
        }
        totals = _mm256_add_epi64(totals, _mm256_sad_epu8(group, _mm256_setzero_si256()));
    }
    int64_t sums[4];
    _mm256_storeu_si256((__m256i *)sums, totals);
    return sums[0] + sums[1] + sums[2] + sums[3] + matches(q, x, d);
}

/* Use only foundation operations. No vector popcount or byte extension required. */
static AVX512F inline __m512i byte_counts(__m512i v) {
    const __m512i m1 = _mm512_set1_epi32(0x55555555);
    const __m512i m2 = _mm512_set1_epi32(0x33333333);
    const __m512i m4 = _mm512_set1_epi32(0x0f0f0f0f);
    v = _mm512_sub_epi32(v, _mm512_and_si512(_mm512_srli_epi32(v, 1), m1));
    v = _mm512_add_epi32(_mm512_and_si512(v, m2),
                         _mm512_and_si512(_mm512_srli_epi32(v, 2), m2));
    return _mm512_and_si512(_mm512_add_epi32(v, _mm512_srli_epi32(v, 4)), m4);
}

static AVX512F int64_t matches512(const uint8_t *q, const uint8_t *x, size_t d) {
    const __m512i mask = _mm512_set1_epi32(0x00ff00ff);
    int64_t total = 0;
    while (d >= 32) {
        __m512i group = _mm512_setzero_si512();
        /* At most 16 full vectors and one partial give at most 136
         * matches per byte. Carries cannot cross a byte boundary. */
        for (int j = 0; j < 16 && d >= 512; ++j) {
            __m512i a = _mm512_loadu_si512(q);
            __m512i b = _mm512_loadu_si512(x);
            __m512i v = _mm512_xor_si512(_mm512_xor_si512(a, b), _mm512_set1_epi32(-1));
            group = _mm512_add_epi32(group, byte_counts(v));
            q += 64;
            x += 64;
            d -= 512;
        }
        if (d >= 32 && d < 512) {
            size_t lanes = d / 32;
            __mmask16 active = (__mmask16)((1u << lanes) - 1u);
            __m512i a = _mm512_maskz_loadu_epi32(active, q);
            __m512i b = _mm512_maskz_loadu_epi32(active, x);
            __m512i v = _mm512_maskz_xor_epi32(active, _mm512_xor_si512(a, b),
                                                _mm512_set1_epi32(-1));
            group = _mm512_add_epi32(group, byte_counts(v));
            q += 4 * lanes;
            x += 4 * lanes;
            d %= 32;
        }
        __m512i pairs = _mm512_add_epi32(_mm512_and_si512(group, mask),
                                        _mm512_and_si512(_mm512_srli_epi32(group, 8), mask));
        __m512i sums = _mm512_add_epi32(pairs, _mm512_slli_epi32(pairs, 16));
        total += _mm512_reduce_add_epi32(_mm512_srli_epi32(sums, 16));
    }
    return total + matches(q, x, d);
}

/* Reduce to int64 after at most 2^20 terms. Every 32-bit partial and
 * horizontal sum then has magnitude at most 2^27. */
enum { BLOCK = 1 << 20 };

static AVX2 int64_t asymmetric256(const int8_t *q, const uint8_t *x, size_t d) {
    const __m256i index = _mm256_setr_epi32(0, 0, 0x01010101, 0x01010101,
                                           0x02020202, 0x02020202, 0x03030303, 0x03030303);
    const __m256i weight = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128);
    int64_t total = 0;
    while (d >= 32) {
        size_t len = d >= BLOCK ? BLOCK : d - d % 32;
        __m256i sums = _mm256_setzero_si256();
        for (size_t i = 0; i < len; i += 32) {
            int32_t bits;
            memcpy(&bits, x + i / 8, sizeof bits);
            __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits), index);
            __m256i clear = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, weight),
                                               _mm256_setzero_si256());
            __m256i signs = _mm256_or_si256(clear, _mm256_set1_epi8(1));
            __m256i v = _mm256_loadu_si256((const __m256i *)(q + i));
            /* Magnitude is unsigned, so abs(-128) contributes 128. The
             * signed factor is in {-1,0,1}, each pair sum fits int16. */
            __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(v),
                                                  _mm256_sign_epi8(signs, v));
            sums = _mm256_add_epi32(sums, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
        }
        int32_t lanes[8];
        _mm256_storeu_si256((__m256i *)lanes, sums);
        for (int j = 0; j < 8; ++j) total += lanes[j];
        q += len;
        x += len / 8;
        d -= len;
    }
    return total + asymmetric(q, x, d);
}

static AVX512F int64_t asymmetric512(const int8_t *q, const uint8_t *x, size_t d) {
    int64_t total = 0;
    while (d >= 16) {
        size_t len = d >= BLOCK ? BLOCK : d - d % 16;
        __m512i sums = _mm512_setzero_si512();
        for (size_t i = 0; i < len; i += 16) {
            uint16_t bits;
            memcpy(&bits, x + i / 8, sizeof bits);
            __m512i v = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(q + i)));
            __m512i terms = _mm512_mask_sub_epi32(v, (__mmask16)~bits,
                                                   _mm512_setzero_si512(), v);
            sums = _mm512_add_epi32(sums, terms);
        }
        total += _mm512_reduce_add_epi32(sums);
        q += len;
        x += len / 8;
        d -= len;
    }
    return total + asymmetric(q, x, d);
}
#endif

static int valid(int isa, size_t d, size_t n, const void *q,
                 const uint8_t *docs, const int64_t *scores) {
    if (!eq_supported(isa) || d == 0) return 0;
#if SIZE_MAX > INT64_MAX / 128
    if (d > INT64_MAX / 128) return 0;
#endif
    if (n == 0) return 1;
    size_t stride = d / 8 + (d % 8 != 0);
    return q && docs && scores && n <= SIZE_MAX / stride && n <= SIZE_MAX / sizeof *scores;
}

int eq_binary(int isa, size_t d, size_t n, const uint8_t *query,
              const uint8_t *docs, int64_t *scores) {
    if (!valid(isa, d, n, query, docs, scores)) return -1;
    size_t stride = d / 8 + (d % 8 != 0);
    int64_t (*count)(const uint8_t *, const uint8_t *, size_t) = matches;
#if EQ_SIMD
    if (isa == EQ_AUTO) isa = eq_best();
    if (isa == EQ_AVX2) count = matches256;
    if (isa == EQ_AVX512F) count = matches512;
#endif
    for (size_t i = 0; i < n; ++i)
        scores[i] = 2 * count(query, docs + i * stride, d) - (int64_t)d;
    return 0;
}

int eq_asymmetric(int isa, size_t d, size_t n, const int8_t *query,
                  const uint8_t *docs, int64_t *scores) {
    if (!valid(isa, d, n, query, docs, scores)) return -1;
    size_t stride = d / 8 + (d % 8 != 0);
    int64_t (*dot)(const int8_t *, const uint8_t *, size_t) = asymmetric;
#if EQ_SIMD
    if (isa == EQ_AUTO) isa = eq_best();
    if (isa == EQ_AVX2) dot = asymmetric256;
    if (isa == EQ_AVX512F) dot = asymmetric512;
#endif
    for (size_t i = 0; i < n; ++i) scores[i] = dot(query, docs + i * stride, d);
    return 0;
}
