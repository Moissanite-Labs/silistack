#include "kv.h"

#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define KV_X86 1
#define AVX2 __attribute__((target("avx2")))
#define AVX512F __attribute__((target("avx512f")))
#else
#define KV_X86 0
#endif

static int resolve(int isa)
{
#if KV_X86
    if ((isa == KV_AUTO || isa == KV_AVX512F) && __builtin_cpu_supports("avx2") &&
        __builtin_cpu_supports("avx512f"))
        return KV_AVX512F;
    if ((isa == KV_AUTO || isa == KV_AVX2) && __builtin_cpu_supports("avx2"))
        return KV_AVX2;
#endif
    return isa == KV_AUTO || isa == KV_SCALAR ? KV_SCALAR : -1;
}

int kv_supported(int isa)
{
    return resolve(isa) >= 0;
}

typedef unsigned char byte;

static int64_t dot(size_t n, size_t width, const byte *q, const byte *k)
{
    int64_t sum = 0;
    if (width == 1) {
        for (size_t i = 0; i < n; ++i)
            sum += ((const int8_t *)q)[i] * ((const int8_t *)k)[i];
    } else {
        for (size_t i = 0; i < n; ++i)
            sum += (int64_t)((const int16_t *)q)[i] * ((const int16_t *)k)[i];
    }
    return sum;
}

static void add(size_t n, size_t width, const byte *v, int64_t s, int64_t *out)
{
    if (width == 1) {
        for (size_t i = 0; i < n; ++i)
            out[i] += s * ((const int8_t *)v)[i];
    } else {
        for (size_t i = 0; i < n; ++i)
            out[i] += s * ((const int16_t *)v)[i];
    }
}

typedef int64_t row_fn(size_t, size_t, const byte *, const byte *, const byte *,
                       int64_t *);

static int64_t scalar(size_t n, size_t width, const byte *q, const byte *k,
                      const byte *v, int64_t *out)
{
    int64_t s = dot(n, width, q, k);
    add(n, width, v, s, out);
    return s;
}

#if KV_X86
/*
 * A signed 16-bit product fits in 32 bits. Even a pair can overflow, so
 * sign-extend each product to 64 bits before adding. For the value pass
 * these ISAs multiply signed low words into 64 bits. A large score needs
 * two products. With lo = sign_extend_32(s), hi = (s - lo) / 2^32.
 * Biasing by 2^31 before shifting accounts for lo's sign bit. Shifts and
 * adds in the vectors are modulo 2^64, the final result fits by construction.
 */
static int64_t high_word(int64_t s)
{
    return (int64_t)(((uint64_t)s + (UINT64_C(1) << 31)) >> 32);
}

AVX2 static inline __m256i load8(const byte *x, size_t width)
{
    if (width == 1)
        return _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i_u *)x));
    return _mm256_cvtepi16_epi32(_mm_loadu_si128((const __m128i_u *)x));
}

AVX2 static int64_t avx2(size_t n, size_t width, const byte *q, const byte *k,
                        const byte *v, int64_t *out)
{
    size_t i = 0;
    __m256i a = _mm256_setzero_si256(), b = a;
    for (; i + 8 <= n; i += 8) {
        __m256i p = _mm256_mullo_epi32(load8(q + i * width, width),
                                       load8(k + i * width, width));
        a = _mm256_add_epi64(a, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p)));
        b = _mm256_add_epi64(b, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p, 1)));
    }
    int64_t lanes[4];
    _mm256_storeu_si256((__m256i_u *)lanes, _mm256_add_epi64(a, b));
    int64_t s = lanes[0] + lanes[1] + lanes[2] + lanes[3] +
                dot(n - i, width, q + i * width, k + i * width);
    __m256i lo = _mm256_set1_epi64x(s), hi = _mm256_set1_epi64x(high_word(s));
    for (i = 0; i + 4 <= n; i += 4) {
        const byte *x = v + i * width;
        __m256i val = width == 1
            ? _mm256_cvtepi8_epi64(_mm_loadu_si32(x))
            : _mm256_cvtepi16_epi64(_mm_loadl_epi64((const __m128i_u *)x));
        __m256i inc = _mm256_mul_epi32(val, lo);
        if (s < INT32_MIN || s > INT32_MAX) {
            __m256i upper = _mm256_mul_epi32(val, hi);
            inc = _mm256_add_epi64(inc, _mm256_slli_epi64(upper, 32));
        }
        __m256i_u *dst = (__m256i_u *)(out + i);
        _mm256_storeu_si256(dst, _mm256_add_epi64(_mm256_loadu_si256(dst), inc));
    }
    add(n - i, width, v + i * width, s, out + i);
    return s;
}

AVX512F static inline __m512i load16(const byte *x, size_t width)
{
    if (width == 1)
        return _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i_u *)x));
    return _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i_u *)x));
}

AVX512F static int64_t avx512f(size_t n, size_t width, const byte *q, const byte *k,
                              const byte *v, int64_t *out)
{
    size_t i = 0;
    __m512i a = _mm512_setzero_si512(), b = a;
    for (; i + 16 <= n; i += 16) {
        __m512i p = _mm512_mullo_epi32(load16(q + i * width, width),
                                       load16(k + i * width, width));
        a = _mm512_add_epi64(a, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(p)));
        b = _mm512_add_epi64(b, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p, 1)));
    }
    int64_t s = _mm512_reduce_add_epi64(_mm512_add_epi64(a, b)) +
                dot(n - i, width, q + i * width, k + i * width);
    __m512i lo = _mm512_set1_epi64(s), hi = _mm512_set1_epi64(high_word(s));
    for (i = 0; i + 8 <= n; i += 8) {
        const byte *x = v + i * width;
        __m512i val = width == 1
            ? _mm512_cvtepi8_epi64(_mm_loadl_epi64((const __m128i_u *)x))
            : _mm512_cvtepi16_epi64(_mm_loadu_si128((const __m128i_u *)x));
        __m512i inc = _mm512_mul_epi32(val, lo);
        if (s < INT32_MIN || s > INT32_MAX) {
            __m512i upper = _mm512_mul_epi32(val, hi);
            inc = _mm512_add_epi64(inc, _mm512_slli_epi64(upper, 32));
        }
        _mm512_storeu_si512(out + i, _mm512_add_epi64(_mm512_loadu_si512(out + i), inc));
    }
    add(n - i, width, v + i * width, s, out + i);
    return s;
}
#endif

struct span {
    const void *ptr;
    size_t bytes;
    size_t alignment;
};

static int valid(struct span a)
{
    return a.ptr != NULL && (uintptr_t)a.ptr % a.alignment == 0 &&
           a.bytes <= PTRDIFF_MAX && (uintptr_t)a.ptr <= UINTPTR_MAX - a.bytes;
}

static int overlap(struct span a, struct span b)
{
    uintptr_t x = (uintptr_t)a.ptr, y = (uintptr_t)b.ptr;
    return a.bytes && b.bytes && (x <= y ? y - x < a.bytes : x - y < b.bytes);
}

static int compare_pages(const void *lhs, const void *rhs)
{
    uint32_t a = *(const uint32_t *)lhs, b = *(const uint32_t *)rhs;
    return (a > b) - (a < b);
}

static int valid_table(const uint32_t *table, size_t pages, size_t pool)
{
    if (pages == 0)
        return 1;
    if (pool <= 4096) {
        uint64_t seen[64] = {0};
        for (size_t i = 0; i < pages; ++i) {
            uint32_t p = table[i];
            uint64_t bit = UINT64_C(1) << (p % 64);
            if (p >= pool || (seen[p / 64] & bit))
                return 0;
            seen[p / 64] |= bit;
        }
        return 1;
    }

    /* Bound scratch by request size even for a very sparse address space. */
    uint32_t *tmp = malloc(pages * sizeof *tmp);
    if (!tmp)
        return 0;
    memcpy(tmp, table, pages * sizeof *tmp);
    qsort(tmp, pages, sizeof *tmp, compare_pages);
    int ok = tmp[pages - 1] < pool;
    for (size_t i = 1; ok && i < pages; ++i)
        ok = tmp[i] != tmp[i - 1];
    free(tmp);
    return ok;
}

int kv_attention(int isa, int bits, size_t B, size_t M, size_t L, size_t H,
                 size_t D, const uint32_t *table, const void *q, const void *k,
                 const void *v, int64_t *scores, int64_t *out)
{
    isa = resolve(isa);
    if (isa < 0 || (bits != 8 && bits != 16) ||
        (B != 4 && B != 8 && B != 16 && B != 32) || !M || !H || !D)
        return -1;

    size_t width = bits / 8, pages = L / B + (L % B != 0);
    uint64_t max_terms = (uint64_t)INT64_MAX >> (3 * (bits - 1));
    if ((L && D > max_terms / L) || pages > M || (pages && pages - 1 > UINT32_MAX) ||
        D > PTRDIFF_MAX / sizeof *out / H || L > PTRDIFF_MAX / sizeof *scores / H ||
        M > PTRDIFF_MAX / width / B / H / D)
        return -1;

    size_t hd = H * D, cache = M * B * hd * width;
    size_t align = width == 1 ? _Alignof(int8_t) : _Alignof(int16_t);
    struct span buffers[] = {
        {out, hd * sizeof *out, _Alignof(int64_t)},
        {scores, L * H * sizeof *scores, _Alignof(int64_t)},
        {table, pages * sizeof *table, _Alignof(uint32_t)},
        {q, hd * width, align}, {k, cache, align}, {v, cache, align}
    };
    for (size_t i = 0; i < sizeof buffers / sizeof *buffers; ++i) {
        if (!valid(buffers[i]))
            return -1;
        for (size_t j = 0; j < 2 && j < i; ++j)
            if (overlap(buffers[i], buffers[j]))
                return -1;
    }
    if (!valid_table(table, pages, M))
        return -1;

    row_fn *row = scalar;
#if KV_X86
    if (isa == KV_AVX2)
        row = avx2;
    if (isa == KV_AVX512F)
        row = avx512f;
#endif
    memset(out, 0, hd * sizeof *out);
    for (size_t b = 0; b < pages; ++b) {
        size_t start = (size_t)table[b] * B;
        size_t count = L - b * B < B ? L - b * B : B;
        for (size_t o = 0; o < count; ++o) {
            for (size_t h = 0; h < H; ++h) {
                size_t offset = ((start + o) * hd + h * D) * width;
                scores[(b * B + o) * H + h] = row(
                    D, width, (const byte *)q + h * D * width,
                    (const byte *)k + offset, (const byte *)v + offset, out + h * D);
            }
        }
    }
    return 0;
}

#if KV_X86
AVX2 static void copy256(byte *dst, const byte *src, size_t n)
{
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)(src + i));
        _mm256_storeu_si256((__m256i_u *)(dst + i), v);
    }
    memcpy(dst + i, src + i, n - i);
}

AVX512F static void copy512(byte *dst, const byte *src, size_t n)
{
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i v = _mm512_loadu_si512(src + i);
        _mm512_storeu_si512(dst + i, v);
    }
    memcpy(dst + i, src + i, n - i);
}
#endif

int kv_copy(int isa, void *dst, const void *src, size_t nbytes)
{
    struct span d = {dst, nbytes, 1}, s = {src, nbytes, 1};
    isa = resolve(isa);
    if (isa < 0 || !valid(d) || !valid(s))
        return -1;
    if (dst == src || !nbytes)
        return 0;
    if (overlap(d, s))
        return -1;
#if KV_X86
    if (isa == KV_AVX2) {
        copy256(dst, src, nbytes);
        return 0;
    }
    if (isa == KV_AVX512F) {
        copy512(dst, src, nbytes);
        return 0;
    }
#endif
    for (size_t i = 0; i < nbytes; ++i)
        ((byte *)dst)[i] = ((const byte *)src)[i];
    return 0;
}
