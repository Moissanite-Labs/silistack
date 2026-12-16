#include "kernels.h"

#if defined(USE_AVX2) || defined(USE_AVX512F)
#include <immintrin.h>
#endif

static int invalid(const void *a, const void *b, size_t n, size_t bytes,
                   const uint64_t *counts, const uint64_t *bands)
{
    return n > SIZE_MAX / bytes || n > SIZE_MAX / sizeof *counts ||
           (n && (!a || !b || !counts || !bands));
}

static uint64_t ends(unsigned width, unsigned r)
{
    uint64_t mask = 0;
    for (unsigned i = r; i <= width; i += r)
        mask |= UINT64_C(1) << (i - 1);
    return mask;
}

/* Set each band's high bit exactly when any difference bit in it is set.
   The lower r-1 bits overflow into the high bit when added to r-1 ones,
   unless all are zero. Neither summand has the high bit set, so a carry
   cannot cross a band boundary. Complement to obtain the matching ends. */
static uint64_t hits(uint64_t diff, uint64_t high)
{
    return ~(((diff & ~high) + ~high) | diff) & high;
}

static uint64_t differences32(const uint32_t *a, const uint32_t *b, unsigned rows)
{
    uint64_t diff = 0;
    unsigned i = 0;
#if defined(USE_AVX512F)
    for (; i + 16 <= rows; i += 16) {
        __m512i x = _mm512_loadu_si512(a + i);
        __m512i y = _mm512_loadu_si512(b + i);
        diff |= (uint64_t)_mm512_cmpneq_epi32_mask(x, y) << i;
    }
#elif defined(USE_AVX2)
    for (; i + 8 <= rows; i += 8) {
        __m256i x = _mm256_loadu_si256((const __m256i_u *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i_u *)(b + i));
        __m256i eq = _mm256_cmpeq_epi32(x, y);
        diff |= (uint64_t)(255 ^ _mm256_movemask_ps(_mm256_castsi256_ps(eq))) << i;
    }
#endif
    for (; i < rows; ++i)
        diff |= (uint64_t)(a[i] != b[i]) << i;
    return diff;
}

static uint64_t differences64(const uint64_t *a, const uint64_t *b, unsigned rows)
{
    uint64_t diff = 0;
    unsigned i = 0;
#if defined(USE_AVX512F)
    for (; i + 8 <= rows; i += 8) {
        __m512i x = _mm512_loadu_si512(a + i);
        __m512i y = _mm512_loadu_si512(b + i);
        diff |= (uint64_t)_mm512_cmpneq_epi64_mask(x, y) << i;
    }
#elif defined(USE_AVX2)
    for (; i + 4 <= rows; i += 4) {
        __m256i x = _mm256_loadu_si256((const __m256i_u *)(a + i));
        __m256i y = _mm256_loadu_si256((const __m256i_u *)(b + i));
        __m256i eq = _mm256_cmpeq_epi64(x, y);
        diff |= (uint64_t)(15 ^ _mm256_movemask_pd(_mm256_castsi256_pd(eq))) << i;
    }
#endif
    for (; i < rows; ++i)
        diff |= (uint64_t)(a[i] != b[i]) << i;
    return diff;
}

static int min32(const uint32_t *a, const uint32_t *b, size_t n,
                 unsigned rows, unsigned r, uint64_t *matches, uint64_t *bands)
{
    if (!rows || rows > 64 || !r || rows % r ||
        invalid(a, b, n, rows * sizeof *a, matches, bands))
        return -1;
    uint64_t high = ends(rows, r);
    for (size_t i = 0; i < n; ++i) {
        uint64_t diff = differences32(a + i * rows, b + i * rows, rows);
        matches[i] = rows - (unsigned)__builtin_popcountll(diff);
        bands[i] = hits(diff, high);
    }
    return 0;
}

static int min64(const uint64_t *a, const uint64_t *b, size_t n,
                 unsigned rows, unsigned r, uint64_t *matches, uint64_t *bands)
{
    if (!rows || rows > 64 || !r || rows % r ||
        invalid(a, b, n, rows * sizeof *a, matches, bands))
        return -1;
    uint64_t high = ends(rows, r);
    for (size_t i = 0; i < n; ++i) {
        uint64_t diff = differences64(a + i * rows, b + i * rows, rows);
        matches[i] = rows - (unsigned)__builtin_popcountll(diff);
        bands[i] = hits(diff, high);
    }
    return 0;
}

#if defined(USE_AVX512F)
/* SWAR population count in 32-bit lanes. Reduce adjacent lanes by pairs.
   Only foundation instructions are needed, including for the multiply. */
static __m512i counts512(__m512i x)
{
    __m512i ones = _mm512_set1_epi32(0x55555555);
    __m512i pairs = _mm512_set1_epi32(0x33333333);
    __m512i nibbles = _mm512_set1_epi32(0x0f0f0f0f);
    x = _mm512_sub_epi32(x, _mm512_and_si512(_mm512_srli_epi32(x, 1), ones));
    x = _mm512_add_epi32(_mm512_and_si512(x, pairs),
                         _mm512_and_si512(_mm512_srli_epi32(x, 2), pairs));
    x = _mm512_and_si512(_mm512_add_epi32(x, _mm512_srli_epi32(x, 4)), nibbles);
    x = _mm512_srli_epi32(_mm512_mullo_epi32(x, _mm512_set1_epi32(0x01010101)), 24);
    return _mm512_add_epi64(_mm512_and_si512(x, _mm512_set1_epi64(63)),
                            _mm512_srli_epi64(x, 32));
}

static size_t vector_words(const uint64_t *a, const uint64_t *b, size_t total,
                           unsigned words, uint64_t high, uint64_t *dist, uint64_t *bands)
{
    __m512i low = _mm512_set1_epi64((long long)~high);
    size_t i = 0;
    for (; i + 8 <= total; i += 8) {
        __m512i x = _mm512_xor_si512(_mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
        __m512i sum = _mm512_add_epi64(_mm512_and_si512(x, low), low);
        __m512i hit = _mm512_ternarylogic_epi64(x, sum, low, 0x01); /* ~(x | sum | low) */
        _mm512_storeu_si512(bands + i, hit);
        __m512i c = counts512(x);
        if (words == 1) {
            _mm512_storeu_si512(dist + i, c);
        } else {
            c = _mm512_add_epi64(c, _mm512_shuffle_epi32(c, _MM_SHUFFLE(1, 0, 3, 2)));
            c = _mm512_add_epi64(c, _mm512_shuffle_i64x2(c, c, _MM_SHUFFLE(2, 3, 0, 1)));
            _mm512_mask_compressstoreu_epi64(dist + i / 4, 0x11, c);
        }
    }
    return i;
}
#elif defined(USE_AVX2)
/* Count each nibble by table lookup, then sum eight bytes at a time. */
static __m256i counts256(__m256i x)
{
    __m256i lut = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
                                    0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);
    __m256i mask = _mm256_set1_epi8(15);
    __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(x, mask));
    __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), mask));
    return _mm256_sad_epu8(_mm256_add_epi8(lo, hi), _mm256_setzero_si256());
}

static size_t vector_words(const uint64_t *a, const uint64_t *b, size_t total,
                           unsigned words, uint64_t high, uint64_t *dist, uint64_t *bands)
{
    __m256i low = _mm256_set1_epi64x((long long)~high);
    size_t i = 0;
    for (; i + 4 <= total; i += 4) {
        __m256i x = _mm256_xor_si256(_mm256_loadu_si256((const __m256i_u *)(a + i)),
                                     _mm256_loadu_si256((const __m256i_u *)(b + i)));
        __m256i sum = _mm256_add_epi64(_mm256_and_si256(x, low), low);
        __m256i hit = _mm256_andnot_si256(_mm256_or_si256(x, sum), _mm256_set1_epi64x((long long)high));
        _mm256_storeu_si256((__m256i_u *)(bands + i), hit);
        __m256i c = counts256(x);
        if (words == 1) {
            _mm256_storeu_si256((__m256i_u *)(dist + i), c);
        } else {
            __m128i pair = _mm_add_epi64(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1));
            dist[i / 4] = (uint64_t)_mm_cvtsi128_si64(_mm_add_epi64(pair, _mm_srli_si128(pair, 8)));
        }
    }
    return i;
}
#endif

static int sim(const uint64_t *a, const uint64_t *b, size_t n,
               unsigned bits, unsigned r, uint64_t *dist, uint64_t *bands)
{
    if ((bits != 64 && bits != 256) || !r || bits % r ||
        invalid(a, b, n, bits / 8, dist, bands))
        return -1;
    unsigned words = bits / 64;
    size_t total = words * n;
    uint64_t high = ends(64, r < 64 ? r : 64);
    size_t i = 0;
#if defined(USE_AVX2) || defined(USE_AVX512F)
    i = vector_words(a, b, total, words, high, dist, bands);
#endif
    size_t out = i / words;
    for (; i < total; i += words) {
        uint64_t d = 0;
        for (unsigned j = 0; j < words; ++j) {
            uint64_t diff = a[i + j] ^ b[i + j];
            d += (unsigned)__builtin_popcountll(diff);
            bands[i + j] = hits(diff, high);
        }
        dist[out++] = d;
    }
    /* A 128- or 256-bit band matches iff every constituent word matches. */
    if (r > 64) {
        unsigned width = r / 64;
        for (i = 0; i < total; i += width) {
            for (unsigned j = 1; j < width; ++j) {
                bands[i + j] &= bands[i + j - 1];
                bands[i + j - 1] = 0;
            }
        }
    }
    return 0;
}

#if defined(USE_AVX512F)
const struct kernels avx512f = {"AVX-512F", min32, min64, sim};
#elif defined(USE_AVX2)
const struct kernels avx2 = {"AVX2", min32, min64, sim};
#else
const struct kernels scalar = {"scalar", min32, min64, sim};
#endif
