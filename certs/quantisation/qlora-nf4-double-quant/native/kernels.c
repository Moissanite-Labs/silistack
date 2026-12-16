#include "nf4.h"

#include <float.h>
#include <immintrin.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24 &&
               FLT_MAX_EXP == 128 && FLT_MIN_EXP == -125 && FLT_EVAL_METHOD == 0,
               "binary32 arithmetic required");

#ifdef NF4_MUTATE
#define FAULT(name) (injected == (name))
#else
#define FAULT(name) false
#endif

/* Hexadecimal literals preserve the exact binary32 levels. */
static const float level[16] = {
    -0x1.000000p0f,  -0x1.647362p-1f, -0x1.0cd660p-1f, -0x1.946540p-2f,
    -0x1.23449ap-2f, -0x1.7a6a7ep-3f, -0x1.74f0e2p-4f,  0x0p0f,
     0x1.45f5fep-4f,  0x1.4995c6p-3f,  0x1.f809bap-3f,  0x1.5a0674p-2f,
     0x1.c34970p-2f,  0x1.200f56p-1f,  0x1.722766p-1f,  0x1.000000p0f
};

static inline bool reconstruct(const nf4_input *in, size_t b, float *scale)
{
    const uint32_t code = in->fp8[b];
    if (code > 0x7e)
        return false;
    float v;
    if (code < 8) {
        v = FAULT(FLUSH_SUBNORMALS) ? 0.0f : code * 0x1p-9f;
    } else {
        /* Move the three fraction bits and change the exponent bias. */
        const uint32_t bias = FAULT(WRONG_BIAS) ? 119u : 127u - 7u;
        const uint32_t bits = (((code >> 3) + bias) << 23) | ((code & 7u) << 20);
        memcpy(&v, &bits, sizeof v);
    }
    const float group = in->group[FAULT(FIRST_GROUP) ? 0 : b / GROUP];
    *scale = FAULT(NO_FP8) ? group : group * v;
    return true;
}

bool nf4_scalar(size_t count, const nf4_input *in, nf4_output *restrict out)
{
    for (size_t b = 0; b < count; ++b) {
        nf4_output *y = out + b;
        if (!reconstruct(in, b, &y->scale))
            return false;
        float p[BLOCK];
        for (size_t i = 0; i < BLOCK; ++i) {
            const unsigned byte = in->packed[b * PACKED + i / 2];
            const unsigned shift = 4u * ((i & 1u) ^ FAULT(SWAP_NIBBLES));
            const unsigned index = (byte >> shift) & (FAULT(THREE_BITS) ? 7u : 15u);
            y->index[i] = (uint8_t)index;
            const float q = level[FAULT(NO_ZERO) && index == 7 ? 8 : index];
            y->weight[i] = FAULT(NO_SCALE) ? q : q * y->scale;
            p[i] = y->weight[i] * in->x[b * BLOCK + i];
        }
        if (FAULT(SEQUENTIAL_SUM)) {
            for (size_t i = 1; i < BLOCK; ++i)
                p[0] += p[i];
        } else {
            for (size_t stride = BLOCK / 2; stride; stride /= 2)
                for (size_t i = 0; i < stride; ++i)
                    p[i] += p[i + stride];
        }
        y->dot = p[0];
    }
    return true;
}

/* Split eight packed bytes, then interleave the two streams in memory order. */
static inline __m128i unpack(const uint8_t *packed, uint8_t *indices)
{
    __m128i bytes = _mm_setzero_si128();
    memcpy(&bytes, packed, 8);
    const __m128i mask = _mm_set1_epi8(15);
    const __m128i lo = _mm_and_si128(bytes, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
    const __m128i v = _mm_unpacklo_epi8(lo, hi);
    memcpy(indices, &v, sizeof v);
    return v;
}

__attribute__((target("avx2")))
static inline float reduce8(__m256 p)
{
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(p),
                                   _mm256_extractf128_ps(p, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_shuffle_ps(two, two, 0x55)));
}

__attribute__((target("avx2")))
static inline __m256 lookup8(__m128i packed_indices)
{
    const __m256i index = _mm256_cvtepu8_epi32(packed_indices);
    const __m256 lo = _mm256_permutevar8x32_ps(_mm256_loadu_ps(level), index);
    const __m256 hi = _mm256_permutevar8x32_ps(_mm256_loadu_ps(level + 8), index);
    const __m256i split = _mm256_set1_epi32(FAULT(BAD_SPLIT) ? 8 : 7);
    const __m256i upper = _mm256_cmpgt_epi32(index, split);
    return _mm256_blendv_ps(lo, hi, _mm256_castsi256_ps(upper));
}

__attribute__((target("avx2")))
bool nf4_avx2(size_t count, const nf4_input *in, nf4_output *restrict out)
{
    for (size_t b = 0; b < count; ++b) {
        nf4_output *y = out + b;
        if (!reconstruct(in, b, &y->scale))
            return false;
        const __m256 scale = _mm256_set1_ps(y->scale);
        __m256 p[8];
        for (size_t i = 0; i < BLOCK; i += 16) {
            const __m128i v = unpack(in->packed + b * PACKED + i / 2, y->index + i);
            const __m256 a = _mm256_mul_ps(lookup8(v), scale);
            const __m256 c = _mm256_mul_ps(lookup8(_mm_srli_si128(v, 8)), scale);
            _mm256_storeu_ps(y->weight + i, a);
            _mm256_storeu_ps(y->weight + i + 8, c);
            const float *x = in->x + b * BLOCK + i;
            p[i / 8] = _mm256_mul_ps(a, _mm256_loadu_ps(x));
            p[i / 8 + 1] = _mm256_mul_ps(c, _mm256_loadu_ps(x + 8));
        }
        for (size_t i = 0; i < 4; ++i)
            p[i] = _mm256_add_ps(p[i], p[i + 4]);
        p[0] = _mm256_add_ps(p[0], p[2]);
        p[1] = _mm256_add_ps(p[1], p[3]);
        y->dot = reduce8(_mm256_add_ps(p[0], p[1]));
    }
    return true;
}

__attribute__((target("avx512f")))
bool nf4_avx512f(size_t count, const nf4_input *in, nf4_output *restrict out)
{
    const __m512 table = _mm512_loadu_ps(level);
    for (size_t b = 0; b < count; ++b) {
        nf4_output *y = out + b;
        if (!reconstruct(in, b, &y->scale))
            return false;
        const __m512 scale = _mm512_set1_ps(y->scale);
        __m512 p[4];
        for (size_t i = 0; i < BLOCK; i += 16) {
            const __m128i v = unpack(in->packed + b * PACKED + i / 2, y->index + i);
            __m512i index = _mm512_cvtepu8_epi32(v);
            if (FAULT(LOW_TABLE))
                index = _mm512_and_si512(index, _mm512_set1_epi32(7));
            const __m512 q = _mm512_permutexvar_ps(index, table);
            const __m512 weight = _mm512_mul_ps(q, scale);
            _mm512_storeu_ps(y->weight + i, weight);
            p[i / 16] = _mm512_mul_ps(weight, _mm512_loadu_ps(in->x + b * BLOCK + i));
        }
        const __m512 a = _mm512_add_ps(p[0], p[2]);
        const __m512 c = FAULT(LOST_QUARTER) ? p[1] : _mm512_add_ps(p[1], p[3]);
        const __m512 v = _mm512_add_ps(a, c);
        /* Extract in 64-bit units to stay within AVX-512F. */
        const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
        y->dot = reduce8(_mm256_add_ps(_mm512_castps512_ps256(v), hi));
    }
    return true;
}
