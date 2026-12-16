/* Rebuild the two fixed JSON lines from their document coordinates.
 * Only positive operands near unity occur after cancelling powers of two.
 * "grid" is 2^p, so all rounded values are integer multiples of 1/grid.
 */
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint64_t u64;
typedef struct { u64 n, d; } ratio;

static void require(bool ok)
{
    if (!ok) {
        fputs("cosine witness failed\n", stderr);
        exit(EXIT_FAILURE);
    }
}

/* Cross-products of the exact scores could overflow. Compare integer parts
 * and, on agreement, reverse the order of the reciprocal remainders. */
static int compare(ratio a, ratio b)
{
    u64 x = a.n / a.d, y = b.n / b.d;
    if (x != y)
        return x > y ? 1 : -1;
    u64 r = a.n % a.d, s = b.n % b.d;
    if (!r || !s)
        return (r != 0) - (s != 0);
    return compare((ratio){b.d, s}, (ratio){a.d, r});
}

static ratio threshold(u64 n, u64 d, bool root)
{
    return root ? (ratio){n * n, d * d} : (ratio){n, d};
}

/* Locate the binade, then the preceding representable number. For square
 * roots compare squared candidates and squared midpoints to the radicand.
 * The largest midpoint numerator is below 2 * 2^24 * 8 = 2^28. */
static u64 nearest(ratio value, u64 grid, bool root)
{
    require(compare(value, threshold(1, 2, root)) >= 0);
    require(compare(value, threshold(8, 1, root)) < 0);
    u64 step = 1;
    while (compare(value, threshold(step, 1, root)) >= 0)
        step *= 2;

    u64 lo = grid / 2, hi = grid;
    while (hi - lo > 1) {
        u64 mid = (lo + hi) / 2;
        if (compare(value, threshold(mid * step, grid, root)) < 0)
            hi = mid;
        else
            lo = mid;
    }
    int side = compare(value, threshold((2 * lo + 1) * step, 2 * grid, root));
    return step * ((side > 0 || (side == 0 && lo % 2)) ? hi : lo);
}

/* The query is all ones. Both documents repeat a pair 128 times. The
 * common denominator and repetition count cancel. Inputs are below 2^27. */
static ratio cosine_squared(u64 a, u64 b)
{
    return (ratio){(a + b) * (a + b), 2 * (a * a + b * b)};
}

static u64 tree_score(u64 a, u64 b, u64 grid)
{
    u64 dot = nearest((ratio){a + b, grid}, grid, false);
    u64 aa = nearest((ratio){a * a, grid * grid}, grid, false);
    u64 bb = nearest((ratio){b * b, grid * grid}, grid, false);
    u64 norm2 = nearest((ratio){aa + bb, grid}, grid, false);

    /* After the first level all nodes add identical values. The remaining
     * seven levels scale exactly by 128, and the query norm squared is 256.
     * Thus the product of squared norms is exactly 128^2 * 2 * norm2/grid.
     * Rounding the root commutes with scaling by 128 in this normal range. */
    u64 denom = nearest((ratio){2 * norm2, grid}, grid, true);
    return nearest((ratio){dot, denom}, grid, false);
}

static void fraction(ratio r)
{
    u64 gcd = r.d, rem = r.n;
    while (rem != 0) {
        u64 next = gcd % rem;
        gcd = rem;
        rem = next;
    }
    printf("\"%" PRIu64, r.n / gcd);
    if (r.d != gcd)
        printf("/%" PRIu64, r.d / gcd);
    putchar('"');
}

static void pair(const char *name, ratio a, ratio b)
{
    printf(",\"%s\":[", name);
    fraction(a);
    putchar(',');
    fraction(b);
    putchar(']');
}

static void witness(const char *format, unsigned p, const u64 inputs[2][2])
{
    u64 grid = UINT64_C(1) << p;
    ratio raw[2], stored[2], exact_score[2], stored_score[2], tree[2];
    ratio docs[2][2];
    for (unsigned i = 0; i < 2; ++i) {
        u64 a = inputs[i][0], b = inputs[i][1];
        docs[i][0] = (ratio){a, 4 * grid};
        docs[i][1] = (ratio){b, 4 * grid};
        raw[i] = cosine_squared(a, b);
        a = nearest(docs[i][0], grid, false);
        b = nearest(docs[i][1], grid, false);
        stored[i] = cosine_squared(a, b);
        exact_score[i] = (ratio){nearest(raw[i], grid, true), grid};
        stored_score[i] = (ratio){nearest(stored[i], grid, true), grid};
        tree[i] = (ratio){tree_score(a, b, grid), grid};
        require(exact_score[i].n == grid - i);
        require(stored_score[i].n == grid - 1 + i);
        require(tree[i].n == stored_score[i].n);
    }
    require(compare(raw[0], raw[1]) > 0 && compare(stored[0], stored[1]) < 0);

    printf("{\"dimension\":256");
    pair("exact_cos2", raw[0], raw[1]);
    pair("exact_rounded", exact_score[0], exact_score[1]);
    printf(",\"format\":\"%s\"", format);
    pair("q_pair", (ratio){1, 1}, (ratio){1, 1});
    pair("stored_cos2", stored[0], stored[1]);
    pair("stored_rounded", stored_score[0], stored_score[1]);
    pair("tree_rounded", tree[0], tree[1]);
    pair("x_pair", docs[0][0], docs[0][1]);
    pair("y_pair", docs[1][0], docs[1][1]);
    puts("}");
}

int main(void)
{
    /* Document numerators in units of 1 / (4 * 2^p). */
    static const u64 binary32[2][2] = {{100696069, 100646915}, {100696067, 100646909}};
    static const u64 bf16[2][2] = {{1669, 1475}, {1667, 1469}};
    witness("binary32", 24, binary32);
    witness("bf16", 8, bf16);
    return fflush(stdout) == 0 && !ferror(stdout) ? EXIT_SUCCESS : EXIT_FAILURE;
}
