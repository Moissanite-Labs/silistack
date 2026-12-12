// SPDX-License-Identifier: Apache-2.0
// Fixed-width VNNI comparators only, stripped of dictionary formats. Adapted from the local reference kernels.
// The runtime validates row geometry and rank/scale ranges before generation.
enum { BASE_INT2=2, BASE_Q2_K=3, HALF_ROW=10, GROUP64=11, E8_DIRECT=12 };
typedef struct {
    size_t rows, cols;
    unsigned bits;
    const uint8_t *data;
    const uint8_t *scale;
} Matrix;

static size_t base_stride(int fmt, size_t k) {
    return fmt==BASE_INT2 ? k/4+sizeof(float) : (k+255)/256*84;
}

static double half(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return _cvtsh_ss(v);
}

// Each 16-bit word holds eight consecutive 2-bit fields.
static inline __m512i int2_dot(__m512i sum, const uint8_t *p, const int8_t *x) {
    __m512i packed = _mm512_cvtepu16_epi64(_mm_loadu_si128((const __m128i *)p));
    __m512i lanes = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200), packed);
    return _mm512_dpbusd_epi32(sum, _mm512_and_si512(lanes, _mm512_set1_epi8(3)),
                               _mm512_loadu_si512(x));
}

static double int2(const uint8_t *p, const int8_t *x, size_t k, int bias) {
    __m512i sums[4] = {0};
    size_t j = 0;
    for (; j+256 <= k; j += 256) {
        for (int a = 0; a < 4; ++a) {
            sums[a] = int2_dot(sums[a], p+j/4+a*16, x+j+a*64);
        }
    }
    for (; j < k; j += 64) sums[0] = int2_dot(sums[0], p+j/4, x+j);
    __m512i sum = _mm512_add_epi32(_mm512_add_epi32(sums[0], sums[1]),
                                   _mm512_add_epi32(sums[2], sums[3]));
    float d;
    memcpy(&d, p+k/4, sizeof d);
    return (2*_mm512_reduce_add_epi32(sum) - bias) * ((double)d/32);
}

// Fold two groups of eight partial sums, then widen to preserve exact scaling.
static __m512d fold(__m512i v) {
    return _mm512_cvtepi32_pd(_mm256_add_epi32(_mm512_castsi512_si256(v),
                                               _mm512_extracti64x4_epi64(v, 1)));
}

static double q2_k(const uint8_t *p, const int8_t *x, size_t nb, const __m256i *sums) {
    const __m512i shifts = _mm512_set_epi64(0x200000002, 0x200000002, 0x200000002,
                                           0x200000002, 0, 0, 0, 0);
    const __m512i idx = _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
    __m512d y = _mm512_setzero_pd();
    for (size_t b = 0; b < nb; ++b, p += 84, x += 256) {
        __m128i scales = _mm_loadu_si128((const __m128i *)p);
        __m512i sc = _mm512_cvtepu8_epi32(_mm_and_si128(scales, _mm_set1_epi8(15)));
        __m256i mn = _mm256_srli_epi16(_mm256_cvtepu8_epi16(scales), 4);
        __m512i packed = _mm512_loadu_si512(p+16);
        __m512i sum = _mm512_setzero_si512();
        // Each 32-byte stripe contains four 2-bit planes of 32 weights.
        for (int h = 0; h < 2; ++h) {
            __m512i stripe = h ? _mm512_shuffle_i32x4(packed, packed, 0xee)
                               : _mm512_shuffle_i32x4(packed, packed, 0x44);
            __m512i pair = _mm512_srlv_epi32(stripe, shifts);
            for (int a = 0; a < 2; ++a) {
                int j = 2*h + a;
                __m512i q = _mm512_and_si512(_mm512_srli_epi32(pair, 4*a), _mm512_set1_epi8(3));
                __m512i local = _mm512_permutexvar_epi32(_mm512_add_epi32(idx, _mm512_set1_epi32(4*j)), sc);
                __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q,
                                                  _mm512_loadu_si512(x+j*64));
                // |dot| <= 1536. Its low i16 is signed, high i16 pairs with zero.
                sum = _mm512_dpwssd_epi32(sum, dot, local);
            }
        }
        __m512d correction = _mm512_cvtepi32_pd(_mm256_madd_epi16(mn, sums[b]));
        y = _mm512_fmadd_pd(fold(sum), _mm512_set1_pd(half(p+80)), y);
        y = _mm512_fnmadd_pd(correction, _mm512_set1_pd(half(p+82)), y);
    }
    return _mm512_reduce_add_pd(y) / 32;
}

static void base_gemv(int fmt, size_t k, size_t rows, const uint8_t *data,
               const int8_t *x, double *out) {
    size_t stride = base_stride(fmt, k), nb = (k+255)/256;
    if (fmt == BASE_INT2) {
        int bias = 0;
        for (size_t j = 0; j < k; ++j) bias += 3*x[j];
        for (size_t r = 0; r < rows; ++r)
            out[r] = int2(data+r*stride, x, k, bias);
    } else if (fmt == BASE_Q2_K) {
        __m256i sums[1536/256];
        for (size_t b = 0; b < nb; ++b) {
            int16_t part[16] = {0};
            for (int j = 0; j < 256; ++j) part[j/16] += x[b*256+j];
            sums[b] = _mm256_loadu_si256((const __m256i *)part);
        }
        for (size_t r = 0; r < rows; ++r)
            out[r] = q2_k(data+r*stride, x, nb, sums);
    }
}
