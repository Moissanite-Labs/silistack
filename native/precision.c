#include <stdint.h>
#include <stdio.h>

/* Inputs count eighths in [8,64]. Products and dots count 1/64,
   fourth-degree terms count 1/4096. Before division every rounded
   result stays on its own integer grid and fits in 26 magnitude bits
   plus the endpoint 2^26. The ratio lies in [2^-12,2^12], so all
   intermediates are normal in both formats. */
static uint32_t nearest(uint64_t n, uint32_t d)
{
    uint32_t q = (uint32_t)(n / d);
    uint32_t r = (uint32_t)(n % d);
    return q + (r > d - r || (r == d - r && (q & 1u)));
}

static uint32_t quantise(uint32_t x, unsigned p)
{
    uint32_t step = 1;
    while (x / step >= (1u << p))
        step *= 2;
    return nearest(x, step) * step;
}

static uint32_t dot(const uint32_t *x, const uint32_t *y, unsigned p)
{
    uint32_t a = quantise(x[0] * y[0], p);
    uint32_t b = quantise(x[1] * y[1], p);
    return quantise(a + b, p);
}

static uint32_t score_bits(const uint32_t *x, const uint32_t *y, unsigned p)
{
    uint32_t t = dot(x, y, p);
    uint32_t n = quantise(t * t, p);
    uint32_t d = quantise(dot(x, x, p) * dot(y, y, p), p);
    unsigned exponent = p == 11 ? 15 : 127;
    while (n < d) {
        n *= 2;
        --exponent;
    }
    while (n >= 2 * d) {
        d *= 2;
        ++exponent;
    }
    /* Adding the implicit bit also handles carry into the next binade. */
    uint32_t mantissa = nearest((uint64_t)n << (p - 1), d);
    return ((exponent - 1) << (p - 1)) + mantissa;
}

static int exact_score(const uint32_t *x, const uint32_t *y, const uint32_t *pair)
{
    uint32_t inner = x[0] * y[0] + x[1] * y[1];
    uint32_t n = inner * inner;
    uint32_t d = (x[0] * x[0] + x[1] * x[1]) * (y[0] * y[0] + y[1] * y[1]);
    uint32_t a = n, b = d;
    while (b) {
        uint32_t r = a % b;
        a = b;
        b = r;
    }
    return pair[0] == n / a && pair[1] == d / a;
}

/* Six component numerators, two reduced fractions, two binary16 and two
   binary32 encodings, then the three winning source indices. */
int precision_check(FILE *stream)
{
    uint32_t w[17];
    for (unsigned i = 0; i < 17; ++i) {
        unsigned char b[4];
        if (fread(b, 1, 4, stream) != 4)
            return 0;
        w[i] = b[0] | ((uint32_t)b[1] << 8) |
               ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        if (i < 6 && (w[i] < 8 || w[i] > 64))
            return 0;
    }
    const uint32_t *target = w + 2;
    for (unsigned i = 0; i < 2; ++i) {
        const uint32_t *source = w + 4 * i;
        if (!exact_score(source, target, w + 6 + 2 * i) ||
            score_bits(source, target, 11) != w[10 + i] ||
            score_bits(source, target, 24) != w[12 + i])
            return 0;
    }
    return (uint64_t)w[6] * w[9] > (uint64_t)w[7] * w[8] &&
           w[10] < w[11] && w[12] < w[13] &&
           w[14] == 0 && w[15] == 2 && w[16] == 2;
}
