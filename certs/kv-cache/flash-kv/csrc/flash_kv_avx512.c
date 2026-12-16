#include "flash_kv.h"

#include <float.h>
#include <limits.h>
#include <math.h>

_Static_assert(CHAR_BIT == 8 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128 && sizeof(float) == 4, "requires binary32");

#if defined(__x86_64__) && defined(__GNUC__) && !defined(KV_SCALAR_ONLY)
#include <immintrin.h>
#define KV_VECTOR 1
#define AVX __attribute__((target("avx512f")))
#else
#define KV_VECTOR 0
#endif

int kv_avx512(void)
{
#if KV_VECTOR
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return 0;
#endif
}

/* The old and local numerators live in two different max-shifted frames. */
static void merge_scalar(int count, int d, const float *weights,
                         const float *v, float a, float b, float *out)
{
    float local[128] = {0};
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < d; ++j)
            local[j] += weights[i] * v[i * d + j];
    for (int j = 0; j < d; ++j)
        out[j] = a * out[j] + b * local[j];
}

static void fwht_scalar(int d, float *x)
{
    for (int span = 1; span < d; span *= 2) {
        for (int base = 0; base < d; base += 2 * span) {
            for (int j = base; j < base + span; ++j) {
                float u = x[j], v = x[j + span];
                x[j] = u + v;
                x[j + span] = u - v;
            }
        }
    }
}

/* A nonzero subnormal group must retain a nonzero scale. */
static float group_scale(float peak, int limit)
{
    float s = peak / (float)limit;
    return peak > 0.0f && s == 0.0f ? FLT_TRUE_MIN : s;
}

static void pack_scalar(int groups, int bits, const float *keys,
                        float *scales, unsigned char *codes)
{
    int limit = (1 << (bits - 1)) - 1;
    for (int g = 0; g < groups; ++g) {
        float peak = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float magnitude = fabsf(keys[j]);
            if (magnitude > peak)
                peak = magnitude;
        }
        float scale = group_scale(peak, limit);
        scales[g] = scale;
        for (int j = 0; j < 32; ++j) {
            int z = scale == 0.0f ? 0 : (int)roundf(keys[j] / scale);
            if (z > limit)
                z = limit;
            if (z < -limit)
                z = -limit;
            int shift = (j * bits) % 8;
            int index = (j * bits) / 8;
            if (shift == 0)
                codes[index] = 0;
            codes[index] |= (unsigned char)((z + limit) << shift);
        }
        keys += 32;
        codes += 4 * bits;
    }
}

static void dot_scalar(int n, int d, int bits, const float *query,
                       const float *scales, const unsigned char *codes, float *out)
{
    int limit = (1 << (bits - 1)) - 1;
    int mask = (1 << bits) - 1;
    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (int base = 0; base < d; base += 32) {
            float p[32];
            for (int j = 0; j < 32; ++j) {
                int field = codes[(j * bits) / 8] >> ((j * bits) % 8);
                int level = (field & mask) - limit;
                p[j] = query[base + j] * (float)level;
            }
            /* Match the vector reduction tree, starting 16 lanes apart. */
            for (int gap = 16; gap > 0; gap /= 2)
                for (int j = 0; j < gap; ++j)
                    p[j] += p[j + gap];
            sum += p[0] * *scales++;
            codes += 4 * bits;
        }
        out[i] = sum;
    }
}

#if KV_VECTOR

/* Traverse each tile in panels of 64 channels, with four independent
 * accumulators. No horizontal reduction changes the per-channel order. */
AVX static void merge_avx(int count, int d, const float *weights,
                          const float *v, float a, float b, float *out)
{
    const __m512 alpha = _mm512_set1_ps(a), beta = _mm512_set1_ps(b);
    for (int j = 0; j < d; j += 64) {
        __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int i = 0; i < count; ++i) {
            const float *p = v + i * d + j;
            __m512 w = _mm512_set1_ps(weights[i]);
            s0 = _mm512_add_ps(s0, _mm512_mul_ps(w, _mm512_loadu_ps(p)));
            s1 = _mm512_add_ps(s1, _mm512_mul_ps(w, _mm512_loadu_ps(p + 16)));
            s2 = _mm512_add_ps(s2, _mm512_mul_ps(w, _mm512_loadu_ps(p + 32)));
            s3 = _mm512_add_ps(s3, _mm512_mul_ps(w, _mm512_loadu_ps(p + 48)));
        }
        float *p = out + j;
        _mm512_storeu_ps(p, _mm512_add_ps(_mm512_mul_ps(alpha, _mm512_loadu_ps(p)),
                                          _mm512_mul_ps(beta, s0)));
        _mm512_storeu_ps(p + 16, _mm512_add_ps(_mm512_mul_ps(alpha, _mm512_loadu_ps(p + 16)),
                                               _mm512_mul_ps(beta, s1)));
        _mm512_storeu_ps(p + 32, _mm512_add_ps(_mm512_mul_ps(alpha, _mm512_loadu_ps(p + 32)),
                                               _mm512_mul_ps(beta, s2)));
        _mm512_storeu_ps(p + 48, _mm512_add_ps(_mm512_mul_ps(alpha, _mm512_loadu_ps(p + 48)),
                                               _mm512_mul_ps(beta, s3)));
    }
}

/* In each pair the high lane sees its partner as the minuend. */
AVX static inline __m512 butterfly(__m512 v, __m512 partner, __mmask16 high)
{
    return _mm512_mask_sub_ps(_mm512_add_ps(v, partner), high, partner, v);
}

AVX static void fwht_avx(int d, float *x)
{
    for (int j = 0; j < d; j += 16) {
        __m512 v = _mm512_loadu_ps(x + j);
        v = butterfly(v, _mm512_permute_ps(v, 0xb1), 0xaaaa);
        v = butterfly(v, _mm512_permute_ps(v, 0x4e), 0xcccc);
        v = butterfly(v, _mm512_shuffle_f32x4(v, v, 0xb1), 0xf0f0);
        v = butterfly(v, _mm512_shuffle_f32x4(v, v, 0x4e), 0xff00);
        _mm512_storeu_ps(x + j, v);
    }
    for (int span = 16; span < d; span *= 2) {
        for (int base = 0; base < d; base += 2 * span) {
            for (int j = base; j < base + span; j += 16) {
                __m512 u = _mm512_loadu_ps(x + j);
                __m512 v = _mm512_loadu_ps(x + j + span);
                _mm512_storeu_ps(x + j, _mm512_add_ps(u, v));
                _mm512_storeu_ps(x + j + span, _mm512_sub_ps(u, v));
            }
        }
    }
}

AVX static inline void pack16(__m512 v, __m512 denom, __m512i limit,
                              int bits, unsigned char *codes)
{
    __m512 y = _mm512_div_ps(v, denom);
    __m512 mag = _mm512_abs_ps(y);
    __m512i z = _mm512_cvttps_epi32(mag);
    /* Compare the residual directly. Adding 0.5 first would misround
     * the binary32 number immediately below a half. */
    __m512 residual = _mm512_sub_ps(mag, _mm512_cvtepi32_ps(z));
    __mmask16 up = _mm512_cmp_ps_mask(residual, _mm512_set1_ps(0.5f), _CMP_GE_OQ);
    z = _mm512_min_epi32(limit, _mm512_mask_add_epi32(z, up, z, _mm512_set1_epi32(1)));
    __mmask16 neg = _mm512_cmp_ps_mask(y, _mm512_setzero_ps(), _CMP_LT_OQ);
    __m512i fields = _mm512_mask_sub_epi32(_mm512_add_epi32(limit, z), neg, limit, z);

    /* Multiply adjacent bytes by (1, 2^bits), then add them into words. */
    __m128i pairs = _mm_maddubs_epi16(_mm512_cvtepi32_epi8(fields),
                                      _mm_set1_epi16(bits == 2 ? 0x0401 : 0x1001));
    if (bits == 2) {
        __m128i quads = _mm_madd_epi16(pairs, _mm_set1_epi32(0x00100001));
        __m128i words = _mm_packus_epi32(quads, quads);
        _mm_storeu_si32(codes, _mm_packus_epi16(words, words));
    } else {
        _mm_storel_epi64((__m128i_u *)codes, _mm_packus_epi16(pairs, pairs));
    }
}

AVX static void pack_avx(int groups, int bits, const float *keys,
                         float *scales, unsigned char *codes)
{
    int limit = (1 << (bits - 1)) - 1;
    __m512i max_level = _mm512_set1_epi32(limit);
    for (int g = 0; g < groups; ++g) {
        __m512 lo = _mm512_loadu_ps(keys), hi = _mm512_loadu_ps(keys + 16);
        __m512 peaks = _mm512_max_ps(_mm512_abs_ps(lo), _mm512_abs_ps(hi));
        float scale = group_scale(_mm512_reduce_max_ps(peaks), limit);
        scales[g] = scale;
        __m512 denom = _mm512_set1_ps(scale == 0.0f ? 1.0f : scale);
        pack16(lo, denom, max_level, bits, codes);
        pack16(hi, denom, max_level, bits, codes + 2 * bits);
        keys += 32;
        codes += 4 * bits;
    }
}

AVX static inline __m512 unpack16(const unsigned char *codes, int bits)
{
    __m512i word, shift;
    if (bits == 2) {
        word = _mm512_broadcastd_epi32(_mm_loadu_si32(codes));
        shift = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                  16, 18, 20, 22, 24, 26, 28, 30);
    } else {
        /* Expand the low and high 32-bit words into eight lanes each. */
        __m512i pair = _mm512_broadcastq_epi64(_mm_loadl_epi64((const __m128i_u *)codes));
        __m512i which = _mm512_maskz_set1_epi32(0xff00, 1);
        word = _mm512_permutexvar_epi32(which, pair);
        shift = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28,
                                  0, 4, 8, 12, 16, 20, 24, 28);
    }
    __m512i mask = _mm512_set1_epi32((1 << bits) - 1);
    __m512i fields = _mm512_and_si512(_mm512_srlv_epi32(word, shift), mask);
    __m512i limit = _mm512_set1_epi32((1 << (bits - 1)) - 1);
    return _mm512_cvtepi32_ps(_mm512_sub_epi32(fields, limit));
}

AVX static void dot_avx(int n, int d, int bits, const float *query,
                        const float *scales, const unsigned char *codes, float *out)
{
    for (int i = 0; i < n; ++i) {
        float sum = 0.0f;
        for (int base = 0; base < d; base += 32) {
            __m512 lo = unpack16(codes, bits);
            __m512 hi = unpack16(codes + 2 * bits, bits);
            __m512 p = _mm512_mul_ps(lo, _mm512_loadu_ps(query + base));
            __m512 q = _mm512_mul_ps(hi, _mm512_loadu_ps(query + base + 16));
            sum += _mm512_reduce_add_ps(_mm512_add_ps(p, q)) * *scales++;
            codes += 4 * bits;
        }
        out[i] = sum;
    }
}

#endif

void kv_attention(int vec, int n, int d, int tile, const float *scores,
                  const float *values, float *out)
{
    vec = vec && kv_avx512();
    float m = scores[0], mass = 0.0f;
    for (int j = 0; j < d; ++j)
        out[j] = 0.0f;
    for (int first = 0; first < n; first += tile) {
        int count = n - first < tile ? n - first : tile;
        float local_max = scores[first];
        for (int i = 1; i < count; ++i)
            if (scores[first + i] > local_max)
                local_max = scores[first + i];

        float weights[64], local_mass = 0.0f;
        for (int i = 0; i < count; ++i) {
            weights[i] = expf(scores[first + i] - local_max);
            local_mass += weights[i];
        }

        float next = m > local_max ? m : local_max;
        float a = expf(m - next), b = expf(local_max - next);
        mass = a * mass + b * local_mass;
        m = next;
        const float *v = values + first * d;
#if KV_VECTOR
        if (vec)
            merge_avx(count, d, weights, v, a, b, out);
        else
#endif
            merge_scalar(count, d, weights, v, a, b, out);
    }
    for (int j = 0; j < d; ++j)
        out[j] /= mass;
}

void kv_fwht(int vec, int d, float *x)
{
#if KV_VECTOR
    if (vec && kv_avx512()) {
        fwht_avx(d, x);
        return;
    }
#endif
    (void)vec;
    fwht_scalar(d, x);
}

void kv_pack(int vec, int n, int d, int bits, const float *keys,
             float *scales, unsigned char *codes)
{
#if KV_VECTOR
    if (vec && kv_avx512()) {
        pack_avx(n * d / 32, bits, keys, scales, codes);
        return;
    }
#endif
    (void)vec;
    pack_scalar(n * d / 32, bits, keys, scales, codes);
}

void kv_dot(int vec, int n, int d, int bits, const float *query,
            const float *scales, const unsigned char *codes, float *out)
{
#if KV_VECTOR
    if (vec && kv_avx512()) {
        dot_avx(n, d, bits, query, scales, codes, out);
        return;
    }
#endif
    (void)vec;
    dot_scalar(n, d, bits, query, scales, codes, out);
}
