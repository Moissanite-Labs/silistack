#include "hqq.h"
#include <immintrin.h>
#include <string.h>

/* Split 8 bytes with baseline operations before widening to 16 dwords.
 * No wide byte operations or AVX-512BW instructions are needed. */
static __m512i dequantise(const group *g, int i)
{
    __m128i bytes = _mm_setzero_si128();
    memcpy(&bytes, g->packed + i / 2, 8);
    /* After interleaving, each byte has the desired code in its low nibble.
     * The mask also discards bits brought across byte boundaries. */
    const __m128i pairs = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));
    const __m512i q = _mm512_and_si512(_mm512_cvtepu8_epi32(pairs), _mm512_set1_epi32(15));
    const __m512i scaled = _mm512_mullo_epi32(q, _mm512_set1_epi32(g->scale));
    return _mm512_sub_epi32(scaled, _mm512_set1_epi32(g->bias));
}

int32_t avx512f_dot(const group *g)
{
    __m512i sum = _mm512_setzero_si512();
    for (int i = 0; i < GROUP; i += 16) {
        const __m512i x = _mm512_loadu_si512(g->x + i);
        sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(x, dequantise(g, i)));
    }
    return _mm512_reduce_add_epi32(sum);
}

int32_t avx512f_step(const group *restrict g,
                     int32_t r[restrict GROUP], int32_t e[restrict GROUP])
{
    const __m512i hi = _mm512_set1_epi32(g->threshold);
    const __m512i lo = _mm512_set1_epi32(-g->threshold);
    __m512i sum = _mm512_setzero_si512();
    for (int i = 0; i < GROUP; i += 16) {
        const __m512i w = _mm512_loadu_si512(g->weight + i);
        const __m512i residual = _mm512_sub_epi32(w, dequantise(g, i));
        const __m512i clipped = _mm512_min_epi32(hi, _mm512_max_epi32(lo, residual));
        const __m512i shrink = _mm512_sub_epi32(residual, clipped);
        _mm512_storeu_si512(r + i, residual);
        _mm512_storeu_si512(e + i, shrink);
        sum = _mm512_add_epi32(sum, clipped);
    }
    return GROUP * g->bias - _mm512_reduce_add_epi32(sum);
}
