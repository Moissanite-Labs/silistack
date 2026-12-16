#ifndef MX_COMMON_H
#define MX_COMMON_H

#include "mx.h"

/* The table starts with subnormals and includes the top exponent. */
static inline const int32_t *mx_values(mx_format f)
{
    static const int32_t e3m2[32] = {
         0,  1,  2,  3,   4,   5,   6,   7,   8,  10,  12,  14,  16,  20,  24,  28,
        32, 40, 48, 56,  64,  80,  96, 112, 128, 160, 192, 224, 256, 320, 384, 448
    };
    static const int32_t e2m3[32] = {
         0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
        16, 18, 20, 22, 24, 26, 28, 30, 32, 36, 40, 44, 48, 52, 56, 60
    };
    return f == MX_E3M2 ? e3m2 : e2m3;
}

static inline uint32_t mx_magnitude(int32_t x)
{
    return x < 0 ? 0u - (uint32_t)x : (uint32_t)x;
}

/* Every decision boundary in units of 1/4096 is a multiple of 128.
   A discarded non-zero tail sets bit zero. This preserves the side of
   every boundary, exact ties and the sign of tiny non-zero inputs. */
static inline uint8_t mx_prepare(mx_format f, const int32_t x[32], int k, int32_t y[32])
{
    uint32_t peak = 0;
    for (int i = 0; i < 32; ++i) {
        uint32_t a = mx_magnitude(x[i]);
        if (a > peak)
            peak = a;
    }
    int64_t e = 0;
    if (peak != 0) {
        e = (int64_t)k - (f == MX_E3M2 ? 4 : 2);
        while (peak > 1) {
            ++e;
            peak >>= 1;
        }
        e = e < -127 ? -127 : (e > 127 ? 127 : e);
    }
    const int64_t shift = (int64_t)k - e + 12;
    const uint32_t limit = 1u << 17; /* Beyond both saturation thresholds. */
    for (int i = 0; i < 32; ++i) {
        uint32_t a = mx_magnitude(x[i]);
        if (shift <= -32)
            a = (a != 0);
        else if (shift < 0) {
            unsigned n = (unsigned)-shift;
            a = (a >> n) | ((a & ((1u << n) - 1)) != 0);
        } else if (shift >= 17)
            a = a == 0 ? 0 : limit;
        else
            a = a >= (limit >> shift) ? limit : a << shift;
        y[i] = x[i] < 0 ? -(int32_t)a : (int32_t)a;
    }
    return (uint8_t)(e + 127);
}

static inline bool mx_exponent(mx_format f, const mx_block *a, const mx_block *b,
                               mx_product *out)
{
    if (a->scale == 255 || b->scale == 255)
        return false;
    out->exponent = a->scale + b->scale - 254 - (f == MX_E3M2 ? 8 : 6);
    return true;
}

#endif
