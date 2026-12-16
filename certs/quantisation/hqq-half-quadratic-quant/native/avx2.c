#include "hqq.h"
#include <immintrin.h>
#include <string.h>

static __m256i dequantise(const group *g, int i)
{
    __m128i bytes = _mm_setzero_si128();
    memcpy(&bytes, g->packed + i / 2, 4);
    /* After interleaving, each byte has the desired code in its low nibble.
     * The mask also discards bits brought across byte boundaries. */
    const __m128i pairs = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    const __m256i q = _mm256_and_si256(_mm256_cvtepu8_epi32(pairs), _mm256_set1_epi32(15));
    const __m256i scaled = _mm256_mullo_epi32(q, _mm256_set1_epi32(g->scale));
    return _mm256_sub_epi32(scaled, _mm256_set1_epi32(g->bias));
}

static int32_t reduce_sum(__m256i v)
{
    __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
    sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
    return _mm_cvtsi128_si32(sum);
}

int32_t avx2_dot(const group *g)
{
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < GROUP; i += 8) {
        __m256i x;
        memcpy(&x, g->x + i, sizeof x);
        sum = _mm256_add_epi32(sum, _mm256_mullo_epi32(x, dequantise(g, i)));
    }
    return reduce_sum(sum);
}

int32_t avx2_step(const group *restrict g,
                  int32_t r[restrict GROUP], int32_t e[restrict GROUP])
{
    const __m256i hi = _mm256_set1_epi32(g->threshold);
    const __m256i lo = _mm256_set1_epi32(-g->threshold);
    __m256i sum = _mm256_setzero_si256();
    for (int i = 0; i < GROUP; i += 8) {
        __m256i w;
        memcpy(&w, g->weight + i, sizeof w);
        const __m256i residual = _mm256_sub_epi32(w, dequantise(g, i));
        const __m256i clipped = _mm256_min_epi32(hi, _mm256_max_epi32(lo, residual));
        const __m256i shrink = _mm256_sub_epi32(residual, clipped);
        memcpy(r + i, &residual, sizeof residual);
        memcpy(e + i, &shrink, sizeof shrink);
        sum = _mm256_add_epi32(sum, clipped);
    }
    return GROUP * g->bias - reduce_sum(sum);
}
