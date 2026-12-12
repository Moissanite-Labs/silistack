/* Independent replay of the 2 by 2 rank witnesses. The host must use
 * binary32 float with round-to-nearest, ties to even. */
#include <float.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || defined(__FAST_MATH__)
#error "The rank verifier requires strict binary32 arithmetic"
#endif

/* Retain the high half. The increment rounds midpoint inputs toward an
 * even low bit. Preserve infinities and quiet NaNs, including low payloads. */
uint32_t bf16_bits(uint32_t bits) {
    uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return (bits & 0xffff0000u) | 0x00400000u;
    return (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
}

static float narrow(float x, int precision) {
    if (precision == 8) {
        uint32_t bits;
        memcpy(&bits, &x, sizeof(bits));
        bits = bf16_bits(bits);
        memcpy(&x, &bits, sizeof(bits));
    }
    return x;
}

/* Each intermediate is integral. In the bf16 cases even the unrounded
 * results are bounded by 2^12, so binary32 stages them exactly.
 * Volatile stores separate the products from the sum, preventing fusion. */
static int64_t pair(int p, const int64_t *x, const int64_t *y, size_t stride) {
    if (p == 0) return x[0] * y[0] + x[1] * y[stride];
    volatile float a = (float)x[0] * (float)y[0];
    volatile float b = (float)x[1] * (float)y[stride];
    volatile float sum = narrow(a, p) + narrow(b, p);
    return (int64_t)narrow(sum, p);
}

static void scores(int p, const int64_t *h, const int64_t *wq, const int64_t *uk,
                   const int64_t *cache, int64_t *expanded, int64_t *absorbed) {
    int64_t projection[4], keys[4];
    for (size_t i = 0; i < 4; ++i) {
        projection[i] = pair(p, wq + 2 * (i / 2), uk + 2 * (i % 2), 1);
        keys[i] = pair(p, cache + 2 * (i / 2), uk + i % 2, 2);
    }
    for (size_t t = 0; t < 2; ++t) {
        const int64_t *row = h + 2 * t;
        int64_t q[] = {pair(p, row, wq, 2), pair(p, row, wq + 1, 2)};
        int64_t latent[] = {pair(p, row, projection, 2), pair(p, row, projection + 1, 2)};
        for (size_t j = 0; j < 2; ++j) {
            expanded[2*t+j] = pair(p, q, keys + 2*j, 1);
            absorbed[2*t+j] = pair(p, latent, cache + 2*j, 1);
        }
    }
}

static int64_t det(const int64_t *m) {
    return m[0] * m[3] - m[1] * m[2];
}

/* Seven row-major matrices (hidden, WQ, UK, cache, exact, expanded,
 * absorbed), three exact determinants of the score matrices and max gap. */
int check_drift(int precision, const int64_t *data, size_t count) {
    if (!data || count != 32 || (precision != 8 && precision != 24) ||
        sizeof(float) != sizeof(uint32_t)) return 0;

    /* Only WQ may exceed one. All scores are bounded by 8 * 2^(p+1)
     * and each determinant by 2^57. Never do arithmetic on claims. */
    for (size_t i = 0; i < 16; ++i) {
        int64_t limit = (i >= 4 && i < 8) ? INT64_C(1) << (precision + 1) : 1;
        if (data[i] < -limit || data[i] > limit ||
            (int64_t)narrow((float)data[i], precision) != data[i]) return 0;
    }
    int64_t exact[4], other[4], expanded[4], absorbed[4];
    scores(0, data, data + 4, data + 8, data + 12, exact, other);
    scores(precision, data, data + 4, data + 8, data + 12, expanded, absorbed);
    int nonzero = 0;
    int64_t gap = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (exact[i] != other[i] || data[16+i] != exact[i] ||
            data[20+i] != expanded[i] || data[24+i] != absorbed[i]) return 0;
        if (absorbed[i]) nonzero = 1;
        int64_t delta = expanded[i] - absorbed[i];
        if (delta < 0) delta = -delta;
        if (delta > gap) gap = delta;
    }
    return nonzero && det(exact) && det(expanded) && !det(absorbed) &&
           data[28] == det(exact) && data[29] == det(expanded) &&
           data[30] == 0 && data[31] == gap;
}
