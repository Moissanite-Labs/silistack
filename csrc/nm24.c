#include "nm24.h"

#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__)) && !defined(NM24_PORTABLE)
#include <immintrin.h>
#define NM24_SIMD 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))
#endif

int nm24_available(int isa)
{
    switch (isa) {
    case NM24_AUTO:
    case NM24_SCALAR:
        return 1;
#ifdef NM24_SIMD
    case NM24_AVX2:
        return !!__builtin_cpu_supports("avx2");
    case NM24_AVX512F:
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx2");
#endif
    default:
        return 0;
    }
}

static int valid_dimensions(size_t m, size_t k, size_t n, size_t width)
{
    const uint64_t bound = width == 1 ? UINT64_C(16384) : UINT64_C(1073741824);
    return m && n && k && k % 4 == 0 && k <= INT64_MAX / bound &&
           m <= PTRDIFF_MAX / width / k && n <= PTRDIFF_MAX / width / k &&
           m <= PTRDIFF_MAX / sizeof(int64_t) / n;
}

static inline unsigned code_at(const uint8_t *meta, size_t g)
{
    return (meta[g / 2] >> (4 * (g % 2))) & 15;
}

static int valid_row(const uint8_t *meta, size_t groups)
{
    /* Per nibble, 4 + i - j lies in [1,7] and its bit 2 flags i >= j.
     * Both comparisons fit in one byte without cross-nibble borrows. */
    unsigned char flags = 0;
    for (size_t t = 0; t < groups / 2; ++t) {
        unsigned x = meta[t];
        flags |= (0x44 + (x & 0x33)) - ((x >> 2) & 0x33);
    }
    if (flags & 0x44)
        return 0;
    if (groups % 2) {
        unsigned x = meta[groups / 2];
        return x < 16 && (x & 3) < (x >> 2);
    }
    return 1;
}

static inline int32_t read_input(const void *p, size_t i, size_t width)
{
    return width == 1 ? ((const int8_t *)p)[i] : ((const int16_t *)p)[i];
}

static int64_t dot(const uint8_t *meta, const void *values, const void *b,
                   size_t width, size_t start, size_t groups, size_t n, size_t j)
{
    int64_t sum = 0;
    for (size_t g = start; g < groups; ++g) {
        unsigned code = code_at(meta, g);
        size_t p = (4*g + (code & 3)) * n + j;
        size_t q = (4*g + (code >> 2)) * n + j;
        sum += (int64_t)read_input(values, 2*g, width) * read_input(b, p, width);
        sum += (int64_t)read_input(values, 2*g+1, width) * read_input(b, q, width);
    }
    return sum;
}

#ifdef NM24_SIMD
/* GEMV selects the live indices by permuting a contiguous, complete block.
 * Every 16-bit product fits in 32 bits. Widen before the first addition. */
static inline __m128i load_four_bytes(const void *p)
{
    int32_t x;
    memcpy(&x, p, sizeof x);
    return _mm_cvtsi32_si128(x);
}

static AVX2 int64_t gemv256(const uint8_t *meta, const void *values,
                            const void *b, size_t width, size_t groups)
{
    const __m128i shifts = _mm_setr_epi32(0, 2, 4, 6);
    const __m128i bases = _mm_setr_epi32(0, 0, 4, 4);
    __m256i sum = _mm256_setzero_si256();
    size_t g = 0;
    for (; g + 2 <= groups; g += 2) {
        __m128i packed = _mm_set1_epi32(meta[g / 2]);
        __m128i offsets = _mm_and_si128(_mm_srlv_epi32(packed, shifts), _mm_set1_epi32(3));
        __m128i idx = _mm_or_si128(bases, offsets);
        __m256i x;
        __m128i v;
        if (width == 1) {
            x = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i_u *)((const int8_t *)b + 4*g)));
            v = _mm_cvtepi8_epi32(load_four_bytes((const int8_t *)values + 2*g));
        } else {
            x = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i_u *)((const int16_t *)b + 4*g)));
            v = _mm_cvtepi16_epi32(_mm_loadl_epi64((const __m128i_u *)((const int16_t *)values + 2*g)));
        }
        __m256i live = _mm256_permutevar8x32_epi32(x, _mm256_zextsi128_si256(idx));
        __m128i product = _mm_mullo_epi32(v, _mm256_castsi256_si128(live));
        sum = _mm256_add_epi64(sum, _mm256_cvtepi32_epi64(product));
    }
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i_u *)lanes, sum);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3]
           + dot(meta, values, b, width, g, groups, 1, 0);
}

static AVX512 int64_t gemv512(const uint8_t *meta, const void *values,
                              const void *b, size_t width, size_t groups)
{
    const __m256i shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i bases = _mm256_setr_epi32(0, 0, 4, 4, 8, 8, 12, 12);
    __m512i sum = _mm512_setzero_si512();
    size_t g = 0;
    for (; g + 4 <= groups; g += 4) {
        __m256i packed = _mm256_set1_epi32(meta[g / 2] | (meta[g / 2 + 1] << 8));
        __m256i offsets = _mm256_and_si256(_mm256_srlv_epi32(packed, shifts), _mm256_set1_epi32(3));
        __m256i idx = _mm256_or_si256(bases, offsets);
        __m512i x;
        __m256i v;
        if (width == 1) {
            x = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i_u *)((const int8_t *)b + 4*g)));
            v = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i_u *)((const int8_t *)values + 2*g)));
        } else {
            x = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i_u *)((const int16_t *)b + 4*g)));
            v = _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i_u *)((const int16_t *)values + 2*g)));
        }
        __m512i live = _mm512_permutexvar_epi32(_mm512_zextsi256_si512(idx), x);
        __m256i product = _mm256_mullo_epi32(v, _mm512_castsi512_si256(live));
        sum = _mm512_add_epi64(sum, _mm512_cvtepi32_epi64(product));
    }
    return _mm512_reduce_add_epi64(sum)
           + dot(meta, values, b, width, g, groups, 1, 0);
}

static AVX2 inline __m256i load256(const void *b, size_t i, size_t width)
{
    if (width == 1)
        return _mm256_cvtepi8_epi64(load_four_bytes((const int8_t *)b + i));
    return _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i_u *)((const int16_t *)b + i)));
}

static AVX512 inline __m512i load512(const void *b, size_t i, size_t width)
{
    if (width == 1)
        return _mm512_cvtepi8_epi64(_mm_loadl_epi64((const __m128i_u *)((const int8_t *)b + i)));
    return _mm512_cvtepi16_epi64(_mm_loadu_si128((const __m128i_u *)((const int16_t *)b + i)));
}

/* GEMM tiles span contiguous RHS columns. Four accumulators amortize the
 * metadata decode. A single vector and a scalar tail finish short rows. */
#define DEFINE_TILE(TARGET, NAME, V, LANES, SET, LOAD, MUL, ADD, STORE)                \
static TARGET inline __attribute__((always_inline)) void NAME(                        \
    const uint8_t *meta, const void *values, const void *b, size_t width,             \
    size_t groups, size_t n, size_t j, int64_t *out, size_t blocks)                   \
{                                                                                     \
    V sums[4] = {0};                                                                  \
    for (size_t g = 0; g < groups; ++g) {                                             \
        unsigned code = code_at(meta, g);                                             \
        size_t p = (4*g + (code & 3)) * n + j;                                        \
        size_t q = (4*g + (code >> 2)) * n + j;                                       \
        V left = SET(read_input(values, 2*g, width));                                 \
        V right = SET(read_input(values, 2*g+1, width));                              \
        for (size_t t = 0; t < blocks; ++t) {                                         \
            V x = LOAD(b, p + t * LANES, width);                                      \
            V y = LOAD(b, q + t * LANES, width);                                      \
            sums[t] = ADD(sums[t], ADD(MUL(left, x), MUL(right, y)));                 \
        }                                                                             \
    }                                                                                 \
    for (size_t t = 0; t < blocks; ++t)                                               \
        STORE((void *)(out + j + t * LANES), sums[t]);                                \
}

DEFINE_TILE(AVX2, tile256, __m256i, 4, _mm256_set1_epi32, load256,
            _mm256_mul_epi32, _mm256_add_epi64, _mm256_storeu_si256)
DEFINE_TILE(AVX512, tile512, __m512i, 8, _mm512_set1_epi32, load512,
            _mm512_mul_epi32, _mm512_add_epi64, _mm512_storeu_si512)
#undef DEFINE_TILE

static AVX2 size_t gemm256(const uint8_t *meta, const void *values, const void *b,
                           size_t width, size_t groups, size_t n, int64_t *out)
{
    size_t j = 0;
    for (; j + 16 <= n; j += 16)
        tile256(meta, values, b, width, groups, n, j, out, 4);
    for (; j + 4 <= n; j += 4)
        tile256(meta, values, b, width, groups, n, j, out, 1);
    return j;
}

static AVX512 size_t gemm512(const uint8_t *meta, const void *values, const void *b,
                             size_t width, size_t groups, size_t n, int64_t *out)
{
    size_t j = 0;
    for (; j + 32 <= n; j += 32)
        tile512(meta, values, b, width, groups, n, j, out, 4);
    for (; j + 8 <= n; j += 8)
        tile512(meta, values, b, width, groups, n, j, out, 1);
    return j;
}
#endif

static int sparse(int isa, size_t m, size_t k, size_t n, const uint8_t *meta,
                  const void *values, const void *b, int64_t *out, size_t width)
{
    if (!meta || !values || !b || !out || !valid_dimensions(m, k, n, width)
        || isa < NM24_AUTO || isa > NM24_AVX512F)
        return NM24_INVALID;
    if (!nm24_available(isa))
        return NM24_UNSUPPORTED;
    const size_t groups = k / 4;
    const size_t stride = (groups + 1) / 2;
    for (size_t i = 0; i < m; ++i)
        if (!valid_row(meta + i * stride, groups))
            return NM24_INVALID;
#ifdef NM24_SIMD
    if (isa == NM24_AUTO)
        isa = nm24_available(NM24_AVX512F) ? NM24_AVX512F :
              nm24_available(NM24_AVX2) ? NM24_AVX2 : NM24_SCALAR;
#endif
    for (size_t i = 0; i < m; ++i) {
        const uint8_t *codes = meta + i * stride;
        const void *row = (const unsigned char *)values + i * (k / 2) * width;
        int64_t *dest = out + i * n;
        size_t j = 0;
#ifdef NM24_SIMD
        if (isa == NM24_AVX512F) {
            if (n == 1) {
                dest[0] = gemv512(codes, row, b, width, groups);
                continue;
            }
            j = gemm512(codes, row, b, width, groups, n, dest);
        } else if (isa == NM24_AVX2) {
            if (n == 1) {
                dest[0] = gemv256(codes, row, b, width, groups);
                continue;
            }
            j = gemm256(codes, row, b, width, groups, n, dest);
        }
#endif
        for (; j < n; ++j)
            dest[j] = dot(codes, row, b, width, 0, groups, n, j);
    }
    return NM24_OK;
}

static int dense(size_t m, size_t k, size_t n, const void *a, const void *b,
                 int64_t *out, size_t width)
{
    if (!a || !b || !out || !valid_dimensions(m, k, n, width))
        return NM24_INVALID;
    for (size_t i = 0; i < m; ++i) {
        int64_t *dest = out + i * n;
        if (n == 1) {
            int64_t sum = 0;
            for (size_t h = 0; h < k; ++h)
                sum += (int64_t)read_input(a, i*k+h, width) * read_input(b, h, width);
            dest[0] = sum;
            continue;
        }
        memset(dest, 0, n * sizeof *dest);
        for (size_t h = 0; h < k; ++h) {
            int64_t weight = read_input(a, i*k+h, width);
            for (size_t j = 0; j < n; ++j)
                dest[j] += weight * read_input(b, h*n+j, width);
        }
    }
    return NM24_OK;
}

int nm24_i8(int isa, size_t m, size_t k, size_t n, const uint8_t *meta,
            const int8_t *values, const int8_t *b, int64_t *out)
{
    return sparse(isa, m, k, n, meta, values, b, out, sizeof *values);
}

int nm24_i16(int isa, size_t m, size_t k, size_t n, const uint8_t *meta,
             const int16_t *values, const int16_t *b, int64_t *out)
{
    return sparse(isa, m, k, n, meta, values, b, out, sizeof *values);
}

int nm24_dense_i8(size_t m, size_t k, size_t n, const int8_t *a,
                  const int8_t *b, int64_t *out)
{
    return dense(m, k, n, a, b, out, sizeof *a);
}

int nm24_dense_i16(size_t m, size_t k, size_t n, const int16_t *a,
                   const int16_t *b, int64_t *out)
{
    return dense(m, k, n, a, b, out, sizeof *a);
}
