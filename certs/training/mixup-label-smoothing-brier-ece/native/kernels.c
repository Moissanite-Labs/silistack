#include "api.h"

#include <stdlib.h>

enum { D = 128 };
enum { THREE_QUARTERS = 0x3f400000 };

static int32_t square(int32_t v)
{
    return v * v;
}

/* Likelihood of one particular sequence of four binary observations.
   The empty product is one, even for a forecast at the boundary. */
static int32_t likelihood(int32_t forecast, int32_t rate)
{
    int32_t result = 1;
    for (int i = 0; i < 4; ++i)
        result *= i < rate / 32 ? forecast : D - forecast;
    return result;
}

static int32_t ordering(int32_t a, int32_t b)
{
    return (a > b) + 2 * (a > 0) + 4 * (b > 0)
           + 8 * (a == b) + 16 * (a == 0) + 32 * (b == 0);
}

/* At 3/4 a binary32 unit in the last place spans four input steps.
   Round the magnitude, then restore the sign of the displacement. */
static int32_t rounded_word(int32_t x)
{
    const int32_t distance = abs(x);
    int32_t steps = distance / 4;
    if (distance % 4 > 2 || (distance % 4 == 2 && steps % 2 != 0))
        ++steps;
    return THREE_QUARTERS + (x < 0 ? -steps : steps);
}

/* Keep the original column stride when processing a short final span. */
static void scalar_span(size_t first, size_t n, const int32_t *restrict in,
                        int32_t *restrict out)
{
    for (size_t i = first; i < n; ++i) {
        const int32_t p = in[i], u = in[n + i];
        const int32_t q = in[2*n + i], r = in[3*n + i];
        const int32_t s = in[4*n + i], l = in[5*n + i];
        const int32_t x = in[6*n + i], y = in[7*n + i];
        const int32_t m = (q + r) / 2;
        const int32_t bp = p == D ? 7 : p / 16;
        const int32_t bu = u == D ? 7 : u / 16;

        out[i] = (q * square(D - p) + (D - q) * square(p)
                  + r * square(D - u) + (D - r) * square(u)) / D;
        out[1*n + i] = p == u ? 2 * square(p - m) : square(p - q) + square(u - r);
        out[2*n + i] = p == u ? 0 : square(q - m) + square(r - m);
        out[3*n + i] = 2 * m * (D - m);
        out[4*n + i] = bp;
        out[5*n + i] = bu;
        out[6*n + i] = bp == bu ? abs(p - q + u - r) : abs(p - q) + abs(u - r);
        out[7*n + i] = likelihood(p, q);
        out[8*n + i] = likelihood(q, q);

        out[9*n + i] = D - s;
        out[10*n + i] = 2 * square(p - D + s);
        out[11*n + i] = 2 * square(s);
        out[12*n + i] = D * q - (D - s) * p - s * (D - p);

        const int32_t projection = 3 * x - 2 * y;
        out[13*n + i] = square(l) + square(D - l);
        out[14*n + i] = 2 * l * (D - l);
        out[15*n + i] = l * (projection + 5) + (D - l) * (5 - projection);
        out[16*n + i] = l == D / 2;
        out[17*n + i] = ordering(x, y);
        out[18*n + i] = ordering((l + 1) * x, (l + 1) * y);
        out[19*n + i] = 2 * square(p - q);
        out[20*n + i] = square(D - s) + square(s);

        const int32_t word = rounded_word(x);
        out[21*n + i] = x < 0 ? 2 : 3;
        out[22*n + i] = word;
        out[23*n + i] = word < THREE_QUARTERS ? 2 : 3;
        out[24*n + i] = y < 0 ? 7500000 + y : 17500000 - y;
        out[25*n + i] = y * (y - 10000000);
    }
}

void scalar(size_t n, const int32_t *restrict in, int32_t *restrict out)
{
    scalar_span(0, n, in, out);
}

#if HAVE_X86
#include <immintrin.h>

/* Instantiate the vector equations for each width. No global ISA flags. */
#define LANES 8
#include "vector.h"
#undef LANES

#define LANES 16
#include "vector.h"
#undef LANES
#endif
