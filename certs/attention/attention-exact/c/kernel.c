#include "kernel.h"

#include <stdlib.h>
#include <string.h>

#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define HAS_TARGET_DISPATCH 1
#include <immintrin.h>
#else
#define HAS_TARGET_DISPATCH 0
#endif

enum { Q = 16 };

static bool shape(size_t n, size_t d) {
    return (n == 256 || n == 1024 || n == 4096) && (d == 64 || d == 128);
}

bool kernel_has_avx512(void) {
#if HAS_TARGET_DISPATCH
    /* The builtin also checks OS support for saving ZMM register state. */
    return __builtin_cpu_supports("avx512f") != 0;
#else
    return false;
#endif
}

bool kernel_fixture(size_t n, size_t d, uint8_t *scores, int8_t *values) {
    if (!scores || !values || !shape(n, d)) return false;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t level = (i * 29 + 5) % 20;
        scores[i] = (uint8_t)((level < 14 ? level : 14) + 3 * i / n);
        for (uint64_t j = 0; j < d; j++) {
            uint64_t bits = (i + 1) * 73856093 ^ (j + 1) * 19349663 ^ (i * j) * 83492791;
            values[i*d + j] = (int8_t)((int)(bits % 255) - 127);
        }
    }
    return true;
}

/* These bounds apply to arbitrary accepted arrays, including values of -128.
 * w = 2^(16 + k - m) is in [1, 65536]. A tile has at most 256 terms.
 * Every partial numerator in it lies in [-2^31, 127 * 2^24]. All merged
 * numerators have magnitude <= 2^35, and mass <= 2^28. When m increases
 * by h, every old weight is divisible by 2^h because the new m <= 16.
 * Scalar shifts use nonnegative operands for portable C11 semantics. */
static void scalar_tile(size_t count, size_t d, const uint8_t *scores,
                        const int8_t *values, int m, int h, kernel_state *state) {
    int32_t partial[128] = {0};
    int32_t mass = 0;
    for (size_t i = 0; i < count; i++) {
        int32_t weight = 1 << (Q + scores[i] - m);
        mass += weight;
        for (size_t j = 0; j < d; j++) {
            partial[j] += weight * values[i*d + j];
        }
    }
    for (size_t j = 0; j < d; j++) {
        int64_t old = state->numerator[j];
        int64_t scaled = old < 0 ? -((-old) >> h) : old >> h;
        state->numerator[j] = scaled + partial[j];
    }
    state->mass = (state->mass >> h) + mass;
}

#if HAS_TARGET_DISPATCH
__attribute__((target("avx512f")))
static void vector_tile(size_t count, size_t d, const uint8_t *scores,
                        const int8_t *values, int m, int h, kernel_state *state) {
    __m512i partial[8];
    for (size_t j = 0; j < d / 16; j++) partial[j] = _mm512_setzero_si512();
    int32_t mass = 0;
    for (size_t i = 0; i < count; i++) {
        int exponent = Q + scores[i] - m;
        mass += 1 << exponent;
        __m128i shift = _mm_cvtsi32_si128(exponent);
        for (size_t j = 0; j < d / 16; j++) {
            __m128i bytes = _mm_loadu_si128((const __m128i_u *)(values + i*d + j*16));
            __m512i product = _mm512_sll_epi32(_mm512_cvtepi8_epi32(bytes), shift);
            partial[j] = _mm512_add_epi32(partial[j], product);
        }
    }
    __m128i shift = _mm_cvtsi32_si128(h);
    for (size_t j = 0; j < d / 16; j++) {
        int64_t *p = &state->numerator[j*16];
        __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(partial[j]));
        __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(partial[j], 1));
        __m512i a = _mm512_sra_epi64(_mm512_loadu_si512(p), shift);
        __m512i b = _mm512_sra_epi64(_mm512_loadu_si512(p + 8), shift);
        _mm512_storeu_si512(p, _mm512_add_epi64(a, lo));
        _mm512_storeu_si512(p + 8, _mm512_add_epi64(b, hi));
    }
    state->mass = (state->mass >> h) + mass;
}
#endif

bool kernel_run(size_t n, size_t d, size_t tile,
                const uint8_t *scores, const int8_t *values,
                bool force_scalar, kernel_state *out) {
    if (!shape(n, d) || !scores || !values || !out) return false;
    if (tile != 16 && tile != 32 && tile != 64 && tile != 128 && tile != 256)
        return false;
    memset(out, 0, sizeof(*out));
#if HAS_TARGET_DISPATCH
    bool vector = !force_scalar && kernel_has_avx512();
#else
    (void)force_scalar;
#endif
    for (size_t i = 0; i < n; i += tile) {
        int m = (int)out->maximum;
        for (size_t r = i; r < i + tile; r++)
            if (scores[r] > m) m = scores[r];
        if (m > Q) return false;
        int h = m - (int)out->maximum;
#if HAS_TARGET_DISPATCH
        if (vector)
            vector_tile(tile, d, scores + i, values + i*d, m, h, out);
        else
#endif
            scalar_tile(tile, d, scores + i, values + i*d, m, h, out);
        out->maximum = m;
    }
    return true;
}

/* Independent direct evaluation. Use checked 128-bit operations, a single
 * global maximum and no accumulated-state shifts. */
static bool direct(size_t n, size_t d, const uint8_t *scores, const int8_t *values,
                   const int64_t *expected) {
    int m = 0;
    for (size_t i = 0; i < n; i++)
        if (scores[i] > m) m = scores[i];
    if (m > Q || m != expected[0]) return false;
    __int128 mass = 0, sums[128] = {0};
    for (size_t i = 0; i < n; i++) {
        __int128 w = (__int128)1 << (Q + scores[i] - m);
        if (__builtin_add_overflow(mass, w, &mass)) return false;
        for (size_t j = 0; j < d; j++) {
            __int128 term;
            if (__builtin_mul_overflow(w, values[i*d + j], &term) ||
                __builtin_add_overflow(sums[j], term, &sums[j])) return false;
        }
    }
    if (mass != expected[1]) return false;
    for (size_t j = 0; j < d; j++)
        if (sums[j] != expected[2+j]) return false;
    return true;
}

bool kernel_verify(const int64_t *fields, size_t count, bool force_scalar) {
    if (!fields || count < 4) return false;
    if (fields[0] < 0 || fields[0] > 4096 || fields[1] < 0 || fields[1] > 128)
        return false;
    size_t n = (size_t)fields[0], d = (size_t)fields[1];
    if (!shape(n, d) || count != d + 4) return false;
    uint8_t scores[4096];
    int8_t *values = malloc(n*d);
    bool ok = kernel_fixture(n, d, scores, values) &&
              direct(n, d, scores, values, fields + 2);
    int backends = (!force_scalar && kernel_has_avx512()) ? 2 : 1;
    for (int mode = 0; ok && mode < backends; mode++) {
        for (size_t tile = 16; ok && tile <= 256; tile *= 2) {
            kernel_state r;
            ok = kernel_run(n, d, tile, scores, values, mode == 0, &r) &&
                 r.maximum == fields[2] && r.mass == fields[3] &&
                 !memcmp(r.numerator, fields + 4, d * sizeof(*fields));
        }
    }
    free(values);
    return ok;
}
