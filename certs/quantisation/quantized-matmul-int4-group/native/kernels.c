#include "gemm.h"

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define X86_TARGETS
#include <immintrin.h>
#endif

/* Every raw partial and every correction term has absolute value at most
   128 * 128 * 15. All scalar intermediates fit in signed 32 bits. */
static int32_t scalar(const int8_t *a, const uint8_t *w, int len)
{
    int32_t sum = 0;
    for (int j = 0; j < len / 2; ++j) {
        int b = w[j];
        sum += a[2*j] * (b & 15) + a[2*j+1] * (b >> 4);
    }
    if (len % 2)
        sum += a[len-1] * (w[len/2] & 15);
    return sum;
}

#ifdef X86_TARGETS
__attribute__((target("avx2")))
static int32_t avx2(const int8_t *a, const uint8_t *w, int len)
{
    __m256i acc = _mm256_setzero_si256();
    while (len >= 32) {
        __m256i b = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i_u *)w));
        __m256i q = _mm256_and_si256(_mm256_or_si256(b, _mm256_slli_epi16(b, 4)),
                                     _mm256_set1_epi16(0x0f0f));
        __m256i u = _mm256_loadu_si256((const __m256i_u *)a);
        /* Two products lie in [-3840,3810], so saturation cannot occur. */
        __m256i pair = _mm256_maddubs_epi16(q, u);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
        a += 32;
        w += 16;
        len -= 32;
    }
    __m128i half = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    half = _mm_add_epi32(half, _mm_srli_si128(half, 8));
    half = _mm_add_epi32(half, _mm_srli_si128(half, 4));
    return _mm_cvtsi128_si32(half) + scalar(a, w, len);
}

__attribute__((target("avx512f")))
static int32_t avx512f(const int8_t *a, const uint8_t *w, int len)
{
    __m512i acc = _mm512_setzero_si512();
    while (len >= 32) {
        /* Each 32-bit lane gets one packed byte and a signed pair of
           activations. Arithmetic shifts sign-extend the two bytes. */
        __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i_u *)w));
        __m512i u = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i_u *)a));
        __m512i lo = _mm512_srai_epi32(_mm512_slli_epi32(u, 24), 24);
        __m512i hi = _mm512_srai_epi32(u, 8);
        __m512i x = _mm512_mullo_epi32(lo, _mm512_and_si512(b, _mm512_set1_epi32(15)));
        __m512i y = _mm512_mullo_epi32(hi, _mm512_srli_epi32(b, 4));
        acc = _mm512_add_epi32(acc, _mm512_add_epi32(x, y));
        a += 32;
        w += 16;
        len -= 32;
    }
    return _mm512_reduce_add_epi32(acc) + scalar(a, w, len);
}
#endif

int detect(Engine engines[MAX_ENGINES])
{
    int n = 0;
    engines[n++] = (Engine){"scalar", scalar};
#ifdef X86_TARGETS
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (Engine){"avx512f", avx512f};
#endif
    return n;
}

void gemm(const Problem *p, RawDot dot, Output *out)
{
    const int ng = groups(p), stride = (p->k + 1) / 2;
    int32_t row[DIM * GROUPS], bias[DIM * GROUPS];

    for (int h = 0; h < ng; ++h) {
        int start = h * p->g;
        int len = p->k - start < p->g ? p->k - start : p->g;
        for (int i = 0; i < p->m; ++i) {
            const int8_t *a = p->a + i * p->k + start;
            int32_t sum = 0;
            for (int t = 0; t < len; ++t)
                sum += a[t];
            row[i * ng + h] = sum;
        }
        for (int j = 0; j < p->n; ++j) {
            const uint8_t *w = p->packed + j * stride + start / 2;
            int32_t sum = 0;
            for (int t = 0; t < len / 2; ++t)
                sum += (w[t] & 15) + (w[t] >> 4);
            if (len % 2)
                sum += w[len/2] & 15;
            int c = j * ng + h;
            bias[c] = p->za * (len * p->z[c] - sum);
        }
    }

    for (int i = 0; i < p->m; ++i) {
        for (int j = 0; j < p->n; ++j) {
            int cell = i * p->n + j;
            int64_t total = 0;
            for (int h = 0; h < ng; ++h) {
                int start = h * p->g, c = j * ng + h;
                int len = p->k - start < p->g ? p->k - start : p->g;
                int32_t raw = dot(p->a + i * p->k + start,
                                  p->packed + j * stride + start / 2, len);
                int32_t value = raw - p->z[c] * row[i * ng + h] + bias[c];
                out->partial[cell * ng + h] = value;
                /* Absolute bound K * 255 * 15 * SCALE_MAX < 2^42. */
                total += (int64_t)value * p->scale[c];
            }
            out->total[cell] = total;
        }
    }
}
