#include "attention.h"

static int64_t dot(const int64_t *q, const int64_t *k, int d)
{
    int64_t sum = 0;
    for (int h = 0; h < d; ++h)
        sum += q[h] * k[h];
    return sum;
}

static void accumulate(int64_t *u, const int64_t *v, int width, int shift)
{
    const int64_t weight = INT64_C(1) << shift;
    for (int h = 0; h < width; ++h)
        u[h] += v[h] * weight;
}

static void merge(int64_t *u, const int64_t *v, int width, int a, int b)
{
    /* Avoid implementation-defined negative shifts. Every exact or
       mutated numerator lies in [-bias, bias]. */
    const int64_t bias = INT64_C(1) << 57;
    const int64_t correction = (bias >> a) + (bias >> b);
    for (int h = 0; h < width; ++h)
        u[h] = ((u[h] + bias) >> a) + ((v[h] + bias) >> b) - correction;
}

static const struct engine scalar = { "scalar", dot, accumulate, merge };

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define HAVE_SIMD
#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

/* Q and K have magnitude at most 2^20. Each low 32-bit
   operand is sign-extended by the widening multiply into a 64-bit lane. */
static AVX2 int64_t dot4(const int64_t *q, const int64_t *k, int d)
{
    __m256i sum = _mm256_setzero_si256();
    int h = 0;
    for (; h + 4 <= d; h += 4) {
        const __m256i x = _mm256_loadu_si256((const __m256i_u *)(q + h));
        const __m256i y = _mm256_loadu_si256((const __m256i_u *)(k + h));
        sum = _mm256_add_epi64(sum, _mm256_mul_epi32(x, y));
    }
    int64_t lane[4];
    _mm256_storeu_si256((__m256i_u *)lane, sum);
    return lane[0] + lane[1] + lane[2] + lane[3] + dot(q + h, k + h, d - h);
}

static AVX2 void accumulate4(int64_t *u, const int64_t *v, int width, int shift)
{
    const __m128i power = _mm_cvtsi32_si128(shift);
    int h = 0;
    for (; h + 4 <= width; h += 4) {
        const __m256i x = _mm256_loadu_si256((const __m256i_u *)(u + h));
        const __m256i y = _mm256_loadu_si256((const __m256i_u *)(v + h));
        const __m256i z = _mm256_add_epi64(x, _mm256_sll_epi64(y, power));
        _mm256_storeu_si256((__m256i_u *)(u + h), z);
    }
    accumulate(u + h, v + h, width - h, shift);
}

/* Bias the signed input by 2^63 before a logical right shift. Remove
   the scaled bias after shifting. The divisions have no remainder. */
static AVX2 __m256i down4(__m256i x, __m128i count)
{
    const __m256i bias = _mm256_set1_epi64x(INT64_MIN);
    const __m256i positive = _mm256_xor_si256(x, bias);
    return _mm256_sub_epi64(_mm256_srl_epi64(positive, count),
                            _mm256_srl_epi64(bias, count));
}

static AVX2 void merge4(int64_t *u, const int64_t *v, int width, int a, int b)
{
    const __m128i da = _mm_cvtsi32_si128(a), db = _mm_cvtsi32_si128(b);
    int h = 0;
    for (; h + 4 <= width; h += 4) {
        const __m256i x = _mm256_loadu_si256((const __m256i_u *)(u + h));
        const __m256i y = _mm256_loadu_si256((const __m256i_u *)(v + h));
        const __m256i z = _mm256_add_epi64(down4(x, da), down4(y, db));
        _mm256_storeu_si256((__m256i_u *)(u + h), z);
    }
    merge(u + h, v + h, width - h, a, b);
}

static AVX512 int64_t dot8(const int64_t *q, const int64_t *k, int d)
{
    __m512i sum = _mm512_setzero_si512();
    int h = 0;
    for (; h + 8 <= d; h += 8) {
        const __m512i x = _mm512_loadu_si512(q + h);
        const __m512i y = _mm512_loadu_si512(k + h);
        sum = _mm512_add_epi64(sum, _mm512_mul_epi32(x, y));
    }
    return _mm512_reduce_add_epi64(sum) + dot(q + h, k + h, d - h);
}

static AVX512 void accumulate8(int64_t *u, const int64_t *v, int width, int shift)
{
    const __m128i power = _mm_cvtsi32_si128(shift);
    int h = 0;
    for (; h + 8 <= width; h += 8) {
        const __m512i x = _mm512_loadu_si512(u + h);
        const __m512i y = _mm512_loadu_si512(v + h);
        _mm512_storeu_si512(u + h, _mm512_add_epi64(x, _mm512_sll_epi64(y, power)));
    }
    accumulate(u + h, v + h, width - h, shift);
}

static AVX512 void merge8(int64_t *u, const int64_t *v, int width, int a, int b)
{
    const __m128i da = _mm_cvtsi32_si128(a), db = _mm_cvtsi32_si128(b);
    int h = 0;
    for (; h + 8 <= width; h += 8) {
        const __m512i x = _mm512_loadu_si512(u + h);
        const __m512i y = _mm512_loadu_si512(v + h);
        const __m512i z = _mm512_add_epi64(_mm512_sra_epi64(x, da),
                                            _mm512_sra_epi64(y, db));
        _mm512_storeu_si512(u + h, z);
    }
    merge(u + h, v + h, width - h, a, b);
}

static const struct engine avx2 = { "avx2", dot4, accumulate4, merge4 };
static const struct engine avx512 = { "avx512f", dot8, accumulate8, merge8 };
#endif

int available(const struct engine **list)
{
    int n = 0;
    list[n++] = &scalar;
#ifdef HAVE_SIMD
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) list[n++] = &avx2;
    if (__builtin_cpu_supports("avx512f")) list[n++] = &avx512;
#endif
    return n;
}
