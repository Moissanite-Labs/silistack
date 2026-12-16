#include "common.h"

static uint32_t load24(const uint8_t *p)
{
    return p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

static void pack(const uint8_t codes[32], uint8_t data[24])
{
    for (int i = 0; i < 8; ++i) {
        const uint8_t *p = codes + 4 * i;
        uint32_t word = p[0] | ((uint32_t)p[1] << 6) |
                        ((uint32_t)p[2] << 12) | ((uint32_t)p[3] << 18);
        data[3*i] = (uint8_t)word;
        data[3*i+1] = (uint8_t)(word >> 8);
        data[3*i+2] = (uint8_t)(word >> 16);
    }
}

static void unpack(const uint8_t data[24], uint8_t codes[32])
{
    for (int i = 0; i < 8; ++i) {
        uint32_t word = load24(data + 3 * i);
        for (int j = 0; j < 4; ++j)
            codes[4*i+j] = (uint8_t)((word >> (6 * j)) & 63u);
    }
}

static int32_t value(const int32_t *lut, uint32_t code)
{
    int32_t a = lut[code & 31u];
    return (code & 32u) ? -a : a;
}

static void decode(mx_format f, const uint8_t codes[32], int32_t units[32])
{
    const int32_t *lut = mx_values(f);
    for (int i = 0; i < 32; ++i)
        units[i] = value(lut, codes[i]);
}

static void quantise(mx_format f, const int32_t x[32], uint8_t codes[32])
{
    const int32_t *lut = mx_values(f);
    int shift = f == MX_E3M2 ? 7 : 8;
    for (int i = 0; i < 32; ++i) {
        uint32_t a = mx_magnitude(x[i]);
        unsigned lo = 0, hi = 31;
        while (lo < hi) {
            unsigned mid = (lo + hi) / 2;
            uint32_t boundary = (uint32_t)(lut[mid] + lut[mid + 1]) << shift;
            if (a > boundary || (a == boundary && (mid & 1u)))
                lo = mid + 1;
            else
                hi = mid;
        }
        codes[i] = (uint8_t)(lo | (x[i] < 0 ? 32u : 0u));
    }
}

static void encode(mx_format f, const int32_t x[32], int k, mx_block *out)
{
    int32_t y[32];
    uint8_t codes[32];
    out->scale = mx_prepare(f, x, k, y);
    quantise(f, y, codes);
    pack(codes, out->data);
}

static bool dot(mx_format f, const mx_block *a, const mx_block *b, mx_product *out)
{
    if (!mx_exponent(f, a, b, out))
        return false;
    const int32_t *lut = mx_values(f);
    int32_t sum = 0; /* |sum| <= 32 * 448^2 */
    for (int i = 0; i < 8; ++i) {
        uint32_t x = load24(a->data + 3*i);
        uint32_t y = load24(b->data + 3*i);
        for (int j = 0; j < 4; ++j)
            sum += value(lut, x >> (6*j)) * value(lut, y >> (6*j));
    }
    out->coefficient = sum;
    return true;
}

const mx_kernel mx_scalar = {"scalar", pack, unpack, decode, quantise, encode, dot};
