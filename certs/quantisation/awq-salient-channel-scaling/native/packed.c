#include "engine.h"

#ifdef X86_SIMD
#include <immintrin.h>
#include <math.h>

#define AVX2 __attribute__((target("avx2")))
#define AVX512 __attribute__((target("avx512f")))

/* These four scaled values are exactly representable in binary32. Narrow
   once to binary16 with explicit nearest-even rounding, then widen exactly. */
AVX512 int half_witness(float w, float x, float scale)
{
    const float clamp = 8192.0f;
    const float values[16] = {w * scale, x / scale, w * clamp, x / clamp};
    const __m256i words = _mm512_cvtps_ph(_mm512_loadu_ps(values), _MM_FROUND_TO_NEAREST_INT);
    float y[16];
    _mm512_storeu_ps(y, _mm512_cvtph_ps(words));
    return y[0] == INFINITY && y[1] == 0.0f && isnan(y[0] * y[1]) &&
           y[2] == 65504.0f && y[3] == 0x1p-24f && y[2] * y[3] == w * x;
}

/* The seven boundaries of |q| are (2k+1)peak for 14|w|. Binary search
   first compares to 7peak, then 3 or 11, then 1, 5, 9 or 13. At the
   first two levels equality rounds up to even, at the last it rounds down.
   Setting a zero peak to one for the comparisons alone gives q=0. */
static AVX2 inline __m256i encode8(__m256i w, __m256i peak)
{
    const __m256i t = _mm256_mullo_epi32(_mm256_abs_epi32(w), _mm256_set1_epi32(14));
    const __m256i four = _mm256_set1_epi32(4), two = _mm256_set1_epi32(2);
    const __m256i unit = _mm256_max_epi32(peak, _mm256_set1_epi32(1));
    __m256i bound = _mm256_mullo_epi32(unit, _mm256_set1_epi32(7));
    __m256i q = _mm256_andnot_si256(_mm256_cmpgt_epi32(bound, t), four);
    bound = _mm256_mullo_epi32(unit, _mm256_add_epi32(_mm256_add_epi32(q, q),
                                                       _mm256_set1_epi32(3)));
    q = _mm256_add_epi32(q, _mm256_andnot_si256(_mm256_cmpgt_epi32(bound, t), two));
    bound = _mm256_add_epi32(unit, _mm256_mullo_epi32(unit, _mm256_add_epi32(q, q)));
    q = _mm256_sub_epi32(q, _mm256_cmpgt_epi32(t, bound));
    return _mm256_sign_epi32(q, w);
}

AVX2 void quant_avx2(const QuantInput *in, QuantResult *out, size_t first)
{
    size_t i = first;
    for (; i + 8 <= N; i += 8) {
        __m256i w[G], x[G], peak = _mm256_setzero_si256(), dot = peak;
        __m256i scaled = peak, accum = peak;
        for (int j = 0; j < G; ++j) {
            const __m256i raw = _mm256_loadu_si256((const __m256i_u *)&in->w[j][i]);
            const __m256i act = _mm256_loadu_si256((const __m256i_u *)&in->x[j][i]);
            const __m256i e = _mm256_loadu_si256((const __m256i_u *)&in->e[j][i]);
            w[j] = _mm256_sllv_epi32(raw, e);
            x[j] = _mm256_srav_epi32(act, e);
            peak = _mm256_max_epi32(peak, _mm256_abs_epi32(w[j]));
            dot = _mm256_add_epi32(dot, _mm256_mullo_epi32(raw, act));
            scaled = _mm256_add_epi32(scaled, _mm256_mullo_epi32(w[j], x[j]));
        }
        for (int j = 0; j < G; ++j) {
            const __m256i q = encode8(w[j], peak);
            _mm256_storeu_si256((__m256i_u *)&out->q[j][i], q);
            accum = _mm256_add_epi32(accum, _mm256_mullo_epi32(q, x[j]));
        }
        const __m256i hat = _mm256_mullo_epi32(accum, peak);
        const __m256i err = _mm256_sub_epi32(_mm256_mullo_epi32(dot, _mm256_set1_epi32(7)), hat);
        _mm256_storeu_si256((__m256i_u *)&out->peak[i], peak);
        _mm256_storeu_si256((__m256i_u *)&out->dot[i], dot);
        _mm256_storeu_si256((__m256i_u *)&out->scaled[i], scaled);
        _mm256_storeu_si256((__m256i_u *)&out->hat7[i], hat);
        _mm256_storeu_si256((__m256i_u *)&out->err49[i], _mm256_mullo_epi32(err, err));
    }
    quant_scalar(in, out, i);
}

static AVX512 inline __m512i encode16(__m512i w, __m512i peak)
{
    const __m512i unit = _mm512_max_epi32(peak, _mm512_set1_epi32(1));
    const __m512i t = _mm512_mullo_epi32(_mm512_abs_epi32(w), _mm512_set1_epi32(14));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mid = _mm512_mullo_epi32(unit, _mm512_set1_epi32(7));
    const __mmask16 high = _mm512_cmpge_epi32_mask(t, mid);
    __m512i q = _mm512_maskz_set1_epi32(high, 4);
    const __m512i next = _mm512_mask_blend_epi32(high, _mm512_set1_epi32(3),
                                                 _mm512_set1_epi32(11));
    const __mmask16 up = _mm512_cmpge_epi32_mask(t, _mm512_mullo_epi32(next, unit));
    q = _mm512_mask_add_epi32(q, up, q, _mm512_set1_epi32(2));
    const __m512i last = _mm512_add_epi32(unit, _mm512_mullo_epi32(unit, _mm512_add_epi32(q, q)));
    q = _mm512_mask_add_epi32(q, _mm512_cmpgt_epi32_mask(t, last), q, _mm512_set1_epi32(1));
    return _mm512_mask_sub_epi32(q, _mm512_cmplt_epi32_mask(w, zero), zero, q);
}

AVX512 void quant_avx512(const QuantInput *in, QuantResult *out, size_t first)
{
    size_t i = first;
    for (; i + 16 <= N; i += 16) {
        __m512i w[G], x[G], peak = _mm512_setzero_si512(), dot = peak;
        __m512i scaled = peak, accum = peak;
        for (int j = 0; j < G; ++j) {
            const __m512i raw = _mm512_loadu_si512(&in->w[j][i]);
            const __m512i act = _mm512_loadu_si512(&in->x[j][i]);
            const __m512i e = _mm512_loadu_si512(&in->e[j][i]);
            w[j] = _mm512_sllv_epi32(raw, e);
            x[j] = _mm512_srav_epi32(act, e);
            peak = _mm512_max_epi32(peak, _mm512_abs_epi32(w[j]));
            dot = _mm512_add_epi32(dot, _mm512_mullo_epi32(raw, act));
            scaled = _mm512_add_epi32(scaled, _mm512_mullo_epi32(w[j], x[j]));
        }
        for (int j = 0; j < G; ++j) {
            const __m512i q = encode16(w[j], peak);
            _mm512_storeu_si512(&out->q[j][i], q);
            accum = _mm512_add_epi32(accum, _mm512_mullo_epi32(q, x[j]));
        }
        const __m512i hat = _mm512_mullo_epi32(accum, peak);
        const __m512i err = _mm512_sub_epi32(_mm512_mullo_epi32(dot, _mm512_set1_epi32(7)), hat);
        _mm512_storeu_si512(&out->peak[i], peak);
        _mm512_storeu_si512(&out->dot[i], dot);
        _mm512_storeu_si512(&out->scaled[i], scaled);
        _mm512_storeu_si512(&out->hat7[i], hat);
        _mm512_storeu_si512(&out->err49[i], _mm512_mullo_epi32(err, err));
    }
    quant_scalar(in, out, i);
}

/* One 64-bit lane per group. Every multiply has two factors < 2^26.
   Widen the low signed dword of each factor, including the final product,
   so the implementation needs no 64-by-64 vector multiply extension. */
static AVX2 inline __m256i max4(__m256i x, __m256i y)
{
    return _mm256_blendv_epi8(y, x, _mm256_cmpgt_epi64(x, y));
}

AVX2 void sweep_avx2(const SweepInput *in, SweepResult *out, size_t first)
{
    size_t i = first;
    for (; i + 4 <= N; i += 4) {
        const __m256i u = _mm256_loadu_si256((const __m256i_u *)&in->v[0][i]);
        __m256i low = _mm256_setzero_si256(), right = low;
        for (int j = 1; j < G / 2; ++j)
            low = max4(low, _mm256_loadu_si256((const __m256i_u *)&in->v[j][i]));
        for (int j = G / 2; j < G; ++j)
            right = max4(right, _mm256_loadu_si256((const __m256i_u *)&in->v[j][i]));
        const __m256i left = max4(low, u), m = max4(low, right), parent = max4(u, m);
        const __m256i p = _mm256_loadu_si256((const __m256i_u *)&in->p[i]);
        const __m256i r = _mm256_loadu_si256((const __m256i_u *)&in->r[i]);
        const __m256i a = _mm256_loadu_si256((const __m256i_u *)&in->a[i]);
        const __m256i b = _mm256_loadu_si256((const __m256i_u *)&in->b[i]);
        const __m256i top = max4(_mm256_mul_epi32(m, r), _mm256_mul_epi32(u, p));
        const __m256i pr = _mm256_mul_epi32(p, r);
        const __m256i opt = _mm256_add_epi64(
            _mm256_mul_epi32(a, _mm256_mul_epi32(u, u)),
            _mm256_mul_epi32(b, _mm256_mul_epi32(parent, parent)));
        const __m256i test = _mm256_add_epi64(
            _mm256_mul_epi32(a, _mm256_mul_epi32(r, r)),
            _mm256_mul_epi32(b, _mm256_mul_epi32(p, p)));
        const __m256i best = _mm256_mul_epi32(opt, _mm256_mul_epi32(pr, pr));
        const __m256i trial = _mm256_mul_epi32(test, _mm256_mul_epi32(top, top));
        const __m256i failed = _mm256_or_si256(_mm256_cmpgt_epi64(best, trial),
            _mm256_or_si256(_mm256_cmpgt_epi64(left, parent), _mm256_cmpgt_epi64(right, parent)));
        _mm256_storeu_si256((__m256i_u *)&out->left[i], left);
        _mm256_storeu_si256((__m256i_u *)&out->right[i], right);
        _mm256_storeu_si256((__m256i_u *)&out->parent[i], parent);
        _mm256_storeu_si256((__m256i_u *)&out->best[i], best);
        _mm256_storeu_si256((__m256i_u *)&out->trial[i], trial);
        _mm256_storeu_si256((__m256i_u *)&out->failed[i], _mm256_srli_epi64(failed, 63));
    }
    sweep_scalar(in, out, i);
}

AVX512 void sweep_avx512(const SweepInput *in, SweepResult *out, size_t first)
{
    size_t i = first;
    for (; i + 8 <= N; i += 8) {
        const __m512i u = _mm512_loadu_si512(&in->v[0][i]);
        __m512i low = _mm512_setzero_si512(), right = low;
        for (int j = 1; j < G / 2; ++j)
            low = _mm512_max_epi64(low, _mm512_loadu_si512(&in->v[j][i]));
        for (int j = G / 2; j < G; ++j)
            right = _mm512_max_epi64(right, _mm512_loadu_si512(&in->v[j][i]));
        const __m512i m = _mm512_max_epi64(low, right), parent = _mm512_max_epi64(u, m);
        const __m512i left = _mm512_max_epi64(u, low);
        const __m512i p = _mm512_loadu_si512(&in->p[i]), r = _mm512_loadu_si512(&in->r[i]);
        const __m512i a = _mm512_loadu_si512(&in->a[i]), b = _mm512_loadu_si512(&in->b[i]);
        const __m512i top = _mm512_max_epi64(_mm512_mul_epi32(m, r), _mm512_mul_epi32(u, p));
        const __m512i pr = _mm512_mul_epi32(p, r);
        const __m512i opt = _mm512_add_epi64(
            _mm512_mul_epi32(a, _mm512_mul_epi32(u, u)),
            _mm512_mul_epi32(b, _mm512_mul_epi32(parent, parent)));
        const __m512i test = _mm512_add_epi64(
            _mm512_mul_epi32(a, _mm512_mul_epi32(r, r)),
            _mm512_mul_epi32(b, _mm512_mul_epi32(p, p)));
        const __m512i best = _mm512_mul_epi32(opt, _mm512_mul_epi32(pr, pr));
        const __m512i trial = _mm512_mul_epi32(test, _mm512_mul_epi32(top, top));
        const __mmask8 failed = _mm512_cmpgt_epi64_mask(left, parent) |
                                _mm512_cmpgt_epi64_mask(right, parent) |
                                _mm512_cmpgt_epi64_mask(best, trial);
        _mm512_storeu_si512(&out->left[i], left);
        _mm512_storeu_si512(&out->right[i], right);
        _mm512_storeu_si512(&out->parent[i], parent);
        _mm512_storeu_si512(&out->best[i], best);
        _mm512_storeu_si512(&out->trial[i], trial);
        _mm512_storeu_si512(&out->failed[i], _mm512_maskz_set1_epi64(failed, 1));
    }
    sweep_scalar(in, out, i);
}
#endif
