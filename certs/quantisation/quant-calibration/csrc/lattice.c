#include "lattice.h"

static int64_t smaller(int64_t a, int64_t b)
{
    return a < b ? a : b;
}

/* For a fixed residue r, minimize (2u - h * (r + 4t))^2 over every integer t.
 * The distance to a multiple of 4h is at most 2h. */
static int64_t cost(int32_t u, int64_t h, unsigned r)
{
    int64_t d = (2 * (int64_t)u - h * r) % (4 * h);
    if (d < 0)
        d = -d;
    d = smaller(d, 4 * h - d);
    return d * d;
}

/* A doubled point is s + 2y with sum(y) even. For each coordinate the parity
 * of y selects residue s or s+2 modulo 4. Hold the cheapest prefix of each
 * parity, then extend by either residue. The final even state minimizes over
 * the entire coset. Distances have a common factor 1 / (4 * denominator^2). */
static int64_t best(size_t n, const int32_t *u, int64_t h, unsigned s)
{
    int64_t even = cost(u[0], h, s);
    int64_t odd = cost(u[0], h, s + 2);
    for (size_t i = 1; i < n; ++i) {
        const int64_t a = cost(u[i], h, s);
        const int64_t b = cost(u[i], h, s + 2);
        const int64_t next = smaller(even + a, odd + b);
        odd = smaller(odd + a, even + b);
        even = next;
    }
    return even;
}

int lattice_check(size_t n, const int32_t *numerators, int32_t denominator,
                  int32_t scale, const int32_t *code2)
{
    if (!numerators || !code2 || (n != 4 && n != 8) ||
        denominator < 1 || denominator > 10000 || scale < 1 || scale > 10000)
        return 1;
    const int half = code2[0] % 2 != 0;
    if (n == 4 && half)
        return 1;
    int32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (numerators[i] < -10000 || numerators[i] > 10000 ||
            code2[i] < -10000 || code2[i] > 10000 || (code2[i] % 2 != 0) != half)
            return 1;
        sum += code2[i];
    }
    if (sum % 4)
        return 1;

    const int64_t h = (int64_t)denominator * scale;
    int64_t distance = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t d = 2 * (int64_t)numerators[i] - h * code2[i];
        /* Adding or subtracting four in one coordinate preserves membership.
         * Reject a strict improvement before squaring the residual. Thus all
         * squared-distance sums are at most 8 * (2 * 10^8)^2 < 2^59. */
        if (d > 2 * h || d < -2 * h)
            return 2;
        distance += d * d;
    }
    if (distance > best(n, numerators, h, 0))
        return 2;
    if (n == 8 && distance > best(n, numerators, h, 1))
        return 2;
    return 0;
}
