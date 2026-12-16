#include "speculative.h"

typedef unsigned __int128 sc_wide;

uint32_t sc_scalar(const uint32_t *p, const uint32_t *q, size_t n,
                   uint32_t *res, uint32_t *cdf)
{
    uint32_t accepted = 0, prefix = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = p[i] < q[i] ? p[i] : q[i];
        accepted += a;
        res[i] = p[i] - a;
        prefix += res[i];
        cdf[i] = prefix;
    }
    return accepted;
}

size_t sc_draw(const uint32_t *cdf, size_t n, uint32_t ticket)
{
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (cdf[mid] <= ticket)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

int sc_verify(const uint32_t *p, const uint32_t *q, size_t n, uint32_t d,
              const uint32_t *res, const uint32_t *cdf, uint32_t overlap)
{
    if (!n || !d || !p || !q || !res || !cdf || overlap > d)
        return 0;
    uint64_t sp = 0, sq = 0, z = 0;
    for (size_t i = 0; i < n; ++i) {
        sp += p[i];
        sq += q[i];
        z += res[i];
        if (sp > d || sq > d || z > d || cdf[i] != z)
            return 0;
        uint32_t diff = p[i] > q[i] ? p[i] - q[i] : 0;
        if (res[i] != diff)
            return 0;
    }
    if (sp != d || sq != d || overlap + z != d)
        return 0;

    /* Clear denominators in q_i/d * a/b + (d-overlap)/d * res_i/h.
       Use 0/1 for an impossible proposal or an unreachable fallback.
       Three 32-bit factors need up to 96 bits. */
    sc_wide h = z ? z : 1;
    for (size_t i = 0; i < n; ++i) {
        uint32_t a = p[i] < q[i] ? p[i] : q[i];
        sc_wide b = q[i] ? q[i] : 1;
        sc_wide direct = q[i] * h * a;
        sc_wide fallback = (d - overlap) * b * res[i];
        if (direct + fallback != p[i] * b * h)
            return 0;
    }
    return 1;
}

#if defined(__x86_64__) && !defined(SC_FORCE_SCALAR)
#include <immintrin.h>

int sc_has_avx512(void)
{
    return __builtin_cpu_supports("avx512f") != 0;
}

/* Only this function needs AVX-512F. Each align shifts across all 16
   lanes with zeros entering at the low end, including across 128-bit
   boundaries. The inter-block dependency is one addition of block sums. */
__attribute__((target("avx512f")))
static uint32_t vector_scan(const uint32_t *p, const uint32_t *q, size_t n,
                            uint32_t *res, uint32_t *cdf)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i last = _mm512_set1_epi32(15);
    __m512i sums = zero, carry = zero;
    size_t i = 0;
    for (; n - i >= 16; i += 16) {
        __m512i x = _mm512_loadu_si512(p + i);
        __m512i y = _mm512_loadu_si512(q + i);
        __m512i a = _mm512_min_epu32(x, y);
        sums = _mm512_add_epi32(sums, a);
        __m512i v = _mm512_sub_epi32(x, a);
        _mm512_storeu_si512(res + i, v);
        v = _mm512_add_epi32(v, _mm512_alignr_epi32(v, zero, 15));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32(v, zero, 14));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32(v, zero, 12));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32(v, zero, 8));
        _mm512_storeu_si512(cdf + i, _mm512_add_epi32(carry, v));
        carry = _mm512_add_epi32(carry, _mm512_permutexvar_epi32(last, v));
    }

    /* Reduce in unsigned arithmetic even for d > INT32_MAX. */
    uint32_t lanes[16], accepted = 0;
    _mm512_storeu_si512(lanes, sums);
    for (size_t j = 0; j < 16; ++j)
        accepted += lanes[j];
    uint32_t prefix = (uint32_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
    for (; i < n; ++i) {
        uint32_t a = p[i] < q[i] ? p[i] : q[i];
        accepted += a;
        res[i] = p[i] - a;
        prefix += res[i];
        cdf[i] = prefix;
    }
    return accepted;
}
#else
int sc_has_avx512(void)
{
    return 0;
}
#endif

uint32_t sc_avx512(const uint32_t *p, const uint32_t *q, size_t n,
                  uint32_t *res, uint32_t *cdf)
{
#if defined(__x86_64__) && !defined(SC_FORCE_SCALAR)
    if (sc_has_avx512())
        return vector_scan(p, q, n, res, cdf);
#endif
    return sc_scalar(p, q, n, res, cdf);
}
