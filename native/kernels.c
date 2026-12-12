#include "kernels.h"

static void scalar_add(int64_t *dst, const int64_t *src, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        dst[i] += src[i];
}

static void scalar_copy(int64_t *dst, const int64_t *src, size_t n)
{
    for (size_t i = 0; i < n; ++i)
        dst[i] = src[i];
}

static const struct engine scalar = {"scalar", scalar_add, scalar_copy};

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>

__attribute__((target("avx2")))
static void add256(int64_t *dst, const int64_t *src, size_t n)
{
    while (n >= 4) {
        __m256i a = _mm256_loadu_si256((const __m256i_u *)dst);
        __m256i b = _mm256_loadu_si256((const __m256i_u *)src);
        _mm256_storeu_si256((__m256i_u *)dst, _mm256_add_epi64(a, b));
        dst += 4;
        src += 4;
        n -= 4;
    }
    scalar_add(dst, src, n);
}

__attribute__((target("avx2")))
static void copy256(int64_t *dst, const int64_t *src, size_t n)
{
    while (n >= 4) {
        __m256i v = _mm256_loadu_si256((const __m256i_u *)src);
        _mm256_storeu_si256((__m256i_u *)dst, v);
        dst += 4;
        src += 4;
        n -= 4;
    }
    scalar_copy(dst, src, n);
}

__attribute__((target("avx512f")))
static void add512(int64_t *dst, const int64_t *src, size_t n)
{
    while (n >= 8) {
        __m512i a = _mm512_loadu_si512(dst);
        __m512i b = _mm512_loadu_si512(src);
        _mm512_storeu_si512(dst, _mm512_add_epi64(a, b));
        dst += 8;
        src += 8;
        n -= 8;
    }
    scalar_add(dst, src, n);
}

__attribute__((target("avx512f")))
static void copy512(int64_t *dst, const int64_t *src, size_t n)
{
    while (n >= 8) {
        _mm512_storeu_si512(dst, _mm512_loadu_si512(src));
        dst += 8;
        src += 8;
        n -= 8;
    }
    scalar_copy(dst, src, n);
}

static const struct engine avx2 = {"avx2", add256, copy256};
static const struct engine avx512f = {"avx512f", add512, copy512};
#endif

const struct engine *dispatch(const struct engine *paths[static 3], size_t *count)
{
    *count = 0;
    paths[(*count)++] = &scalar;
#if defined(__x86_64__) || defined(__i386__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        paths[(*count)++] = &avx2;
    if (__builtin_cpu_supports("avx512f"))
        paths[(*count)++] = &avx512f;
#endif
    return paths[*count - 1];
}
