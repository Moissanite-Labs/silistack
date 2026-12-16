#include "kernels.h"

#include <string.h>

static void scalar_rows(const Attention *in, int first, int end, int row, Sums *out)
{
    for (; row < ROWS; ++row) {
        int64_t num = out->num[row], den = out->den[row];
        for (int k = first; k < end; ++k) {
            const int64_t weight = in->weight[k][row];
            num += weight * in->value[k];
            den += weight;
        }
        out->num[row] = num;
        out->den[row] = den;
    }
}

static void scalar_attention(const Attention *in, const int *order,
                             int devices, int block, Sums *out)
{
    memset(out, 0, sizeof *out);
    for (int t = 0; t < devices; ++t) {
        const int first = order[t] * block;
        scalar_rows(in, first, first + block, 0, out);
    }
}

static int64_t chunk(int64_t width, int64_t index)
{
    return width * ((2 * index + 1) * width + 1) / 2;
}

static void plan_tail(const Plans *in, size_t i, size_t n, Results *out)
{
    for (; i < n; ++i) {
        const int64_t b = in->block[i], p = in->rank[i];
        const int64_t mirror = 2 * in->devices[i] - 1 - p;
        out->naive[i] = chunk(b, p);
        out->paired[i] = chunk(b / 2, p) + chunk(b / 2, mirror);
        out->margin[i] = 2 * b * in->bandwidth[i] - (int64_t)in->rate[i] * in->bytes[i];
        out->overlaps[i] = out->margin[i] >= 0;
    }
}

static void scalar_plans(const Plans *in, size_t n, Results *out)
{
    plan_tail(in, 0, n, out);
}

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

static AVX2 __m256i load4(const int32_t *p)
{
    return _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)p));
}

static AVX512 __m512i load8(const int32_t *p)
{
    return _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)p));
}

static AVX2 void attention4(const Attention *in, const int *order,
                            int devices, int block, Sums *out)
{
    memset(out, 0, sizeof *out);
    for (int t = 0; t < devices; ++t) {
        const int first = order[t] * block;
        int row = 0;
        for (; row + 4 <= ROWS; row += 4) {
            __m256i num = _mm256_loadu_si256((const __m256i *)&out->num[row]);
            __m256i den = _mm256_loadu_si256((const __m256i *)&out->den[row]);
            for (int k = first; k < first + block; ++k) {
                const __m256i w = load4(&in->weight[k][row]);
                const __m256i v = _mm256_set1_epi64x(in->value[k]);
                num = _mm256_add_epi64(num, _mm256_mul_epi32(w, v));
                den = _mm256_add_epi64(den, w);
            }
            _mm256_storeu_si256((__m256i *)&out->num[row], num);
            _mm256_storeu_si256((__m256i *)&out->den[row], den);
        }
        scalar_rows(in, first, first + block, row, out);
    }
}

static AVX512 void attention8(const Attention *in, const int *order,
                              int devices, int block, Sums *out)
{
    memset(out, 0, sizeof *out);
    for (int t = 0; t < devices; ++t) {
        const int first = order[t] * block;
        int row = 0;
        for (; row + 8 <= ROWS; row += 8) {
            __m512i num = _mm512_loadu_si512(&out->num[row]);
            __m512i den = _mm512_loadu_si512(&out->den[row]);
            for (int k = first; k < first + block; ++k) {
                const __m512i w = load8(&in->weight[k][row]);
                const __m512i v = _mm512_set1_epi64(in->value[k]);
                num = _mm512_add_epi64(num, _mm512_mul_epi32(w, v));
                den = _mm512_add_epi64(den, w);
            }
            _mm512_storeu_si512(&out->num[row], num);
            _mm512_storeu_si512(&out->den[row], den);
        }
        scalar_rows(in, first, first + block, row, out);
    }
}

/* Both multiplicands of each widening product fit a signed low dword. */
static AVX2 __m256i chunk4(__m256i width, __m256i index)
{
    const __m256i one = _mm256_set1_epi64x(1);
    const __m256i odd = _mm256_add_epi64(_mm256_slli_epi64(index, 1), one);
    const __m256i sum = _mm256_add_epi64(_mm256_mul_epi32(odd, width), one);
    return _mm256_srli_epi64(_mm256_mul_epi32(width, sum), 1);
}

static AVX512 __m512i chunk8(__m512i width, __m512i index)
{
    const __m512i one = _mm512_set1_epi64(1);
    const __m512i odd = _mm512_add_epi64(_mm512_slli_epi64(index, 1), one);
    const __m512i sum = _mm512_add_epi64(_mm512_mul_epi32(odd, width), one);
    return _mm512_srli_epi64(_mm512_mul_epi32(width, sum), 1);
}

static AVX2 void plans4(const Plans *in, size_t n, Results *out)
{
    const __m256i one = _mm256_set1_epi64x(1);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256i b = load4(in->block + i), p = load4(in->rank + i);
        const __m256i h = _mm256_srli_epi64(b, 1);
        const __m256i twice = _mm256_slli_epi64(load4(in->devices + i), 1);
        const __m256i mirror = _mm256_sub_epi64(twice, _mm256_add_epi64(p, one));
        const __m256i paired = _mm256_add_epi64(chunk4(h, p), chunk4(h, mirror));
        const __m256i lhs = _mm256_mul_epi32(_mm256_slli_epi64(b, 1), load4(in->bandwidth + i));
        const __m256i rhs = _mm256_mul_epi32(load4(in->rate + i), load4(in->bytes + i));
        const __m256i fits = _mm256_andnot_si256(_mm256_cmpgt_epi64(rhs, lhs), one);
        _mm256_storeu_si256((__m256i *)&out->naive[i], chunk4(b, p));
        _mm256_storeu_si256((__m256i *)&out->paired[i], paired);
        _mm256_storeu_si256((__m256i *)&out->margin[i], _mm256_sub_epi64(lhs, rhs));
        _mm256_storeu_si256((__m256i *)&out->overlaps[i], fits);
    }
    plan_tail(in, i, n, out);
}

static AVX512 void plans8(const Plans *in, size_t n, Results *out)
{
    const __m512i one = _mm512_set1_epi64(1);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m512i b = load8(in->block + i), p = load8(in->rank + i);
        const __m512i h = _mm512_srli_epi64(b, 1);
        const __m512i twice = _mm512_slli_epi64(load8(in->devices + i), 1);
        const __m512i mirror = _mm512_sub_epi64(twice, _mm512_add_epi64(p, one));
        const __m512i paired = _mm512_add_epi64(chunk8(h, p), chunk8(h, mirror));
        const __m512i lhs = _mm512_mul_epi32(_mm512_slli_epi64(b, 1), load8(in->bandwidth + i));
        const __m512i rhs = _mm512_mul_epi32(load8(in->rate + i), load8(in->bytes + i));
        const __m512i fits = _mm512_maskz_mov_epi64(_mm512_cmpge_epi64_mask(lhs, rhs), one);
        _mm512_storeu_si512(&out->naive[i], chunk8(b, p));
        _mm512_storeu_si512(&out->paired[i], paired);
        _mm512_storeu_si512(&out->margin[i], _mm512_sub_epi64(lhs, rhs));
        _mm512_storeu_si512(&out->overlaps[i], fits);
    }
    plan_tail(in, i, n, out);
}
#endif

size_t dispatch(Engine engines[MAX_ENGINES])
{
    size_t n = 0;
    engines[n++] = (Engine){"scalar", scalar_attention, scalar_plans};
#ifdef AVX2
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[n++] = (Engine){"avx2", attention4, plans4};
    if (__builtin_cpu_supports("avx512f"))
        engines[n++] = (Engine){"avx512f", attention8, plans8};
#endif
    return n;
}
