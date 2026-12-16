#include "kernels.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { \
    fprintf(stderr, "native check failed at line %d (%s)\n", __LINE__, #test); \
    exit(EXIT_FAILURE); \
} } while (0)

enum { CAP = 16384 };
static Kernel kernels[3];
static size_t count, groups_checked, center_lanes, ppo_lanes, mutations, invalid;
static int64_t x[CAP], y[CAP], expected[CAP], expected_mask[CAP];

static int64_t *output(size_t n)
{
    int64_t *p = malloc(n * sizeof *p);
    CHECK(p != NULL);
    /* Every valid result is strictly below INT64_MAX. */
    for (size_t i = 0; i < n; ++i)
        p[i] = INT64_MAX;
    return p;
}

static int conserved(const int64_t *z, size_t n, size_t g)
{
    /* Bound each lane first, so even corrupted data cannot overflow the sum. */
    int64_t limit = (int64_t)g * UINT32_MAX;
    for (size_t base = 0; base < n; base += g) {
        int64_t total = 0;
        for (size_t i = base; i < base + g; ++i) {
            if (z[i] < -limit || z[i] > limit)
                return 0;
            total += z[i];
        }
        if (total != 0)
            return 0;
    }
    return 1;
}

static int equal_bits(const int64_t *actual, const int64_t *want, size_t n)
{
    return memcmp(actual, want, n * sizeof *actual) == 0;
}

/* Exercise every bit of every lane on a batch with a vector tail. */
static void flip_bits(int64_t *actual, const int64_t *want, size_t n, size_t g)
{
    unsigned char *p = (unsigned char *)actual;
    for (size_t i = 0; i < n * sizeof *actual; ++i) {
        for (unsigned bit = 1; bit <= 128; bit *= 2) {
            p[i] ^= bit;
            CHECK(!equal_bits(actual, want, n));
            if (g)
                CHECK(!conserved(actual, n, g));
            ++mutations;
            p[i] ^= bit;
        }
    }
}

static void center(size_t groups, size_t g, const int64_t *fixture, int inject)
{
    size_t n = groups * g;
    CHECK(n <= CAP && valid_center(x, groups, g));
    /* Oracle from pairwise differences, with no group sum or scaling. */
    for (size_t base = 0; base < n; base += g) {
        for (size_t i = base; i < base + g; ++i) {
            expected[i] = 0;
            for (size_t j = base; j < base + g; ++j)
                expected[i] += x[i] - x[j];
        }
    }
    CHECK(!fixture || equal_bits(fixture, expected, n));
    for (size_t k = 0; k < count; ++k) {
        int64_t *actual = output(n);
        kernels[k].center(x, actual, groups, g);
        CHECK(conserved(actual, n, g));
        CHECK(equal_bits(actual, expected, n));
        if (inject) {
            flip_bits(actual, expected, n, g);
            ++actual[0];
            --actual[1];
            CHECK(conserved(actual, n, g) && !equal_bits(actual, expected, n));
            ++mutations;
        }
        free(actual);
    }
    groups_checked += groups;
    center_lanes += n;
}

static void ppo(size_t n, int64_t unit, int64_t eps,
                const int64_t *values, const int64_t *flags, int inject)
{
    CHECK(n <= CAP && valid_ppo(x, y, n, unit, eps));
    /* Hinge penalty above the signed cap unit*A + eps*|A|.
       Its two terms have magnitudes below 2^62 and 2^61 respectively. */
    for (size_t i = 0; i < n; ++i) {
        int64_t magnitude = y[i] < 0 ? -y[i] : y[i];
        int64_t excess = (x[i] - unit) * y[i] - eps * magnitude;
        expected_mask[i] = excess > 0;
        expected[i] = x[i] * y[i] - (excess > 0 ? excess : 0);
    }
    CHECK(!values || equal_bits(values, expected, n));
    CHECK(!flags || equal_bits(flags, expected_mask, n));
    for (size_t k = 0; k < count; ++k) {
        int64_t *actual = output(n), *mask = output(n);
        kernels[k].ppo(x, y, actual, mask, n, unit, eps);
        CHECK(equal_bits(actual, expected, n));
        CHECK(equal_bits(mask, expected_mask, n));
        if (inject) {
            flip_bits(actual, expected, n, 0);
            flip_bits(mask, expected_mask, n, 0);
        }
        free(mask);
        free(actual);
    }
    ppo_lanes += n;
}

static void reject(int accepted)
{
    CHECK(!accepted);
    ++invalid;
}

static void preflight(void)
{
    int64_t above = (int64_t)INT32_MAX + 1, below = (int64_t)INT32_MIN - 1;
    int64_t large[] = {1, above}, small[] = {1, below};
    int64_t valid[] = {1, 2}, zero[] = {1, 0}, negative[] = {1, -1};
    reject(valid_center(NULL, 1, 2));
    reject(valid_center(valid, 0, 2));
    reject(valid_center(valid, 1, 0));
    reject(valid_center(valid, 1, 1));
    reject(valid_center(x, 1, 1025));
    reject(valid_center(valid, SIZE_MAX, 2));
    reject(valid_center(valid, SIZE_MAX / 8, 2));
    reject(valid_center(large, 1, 2));
    reject(valid_center(small, 1, 2));
    reject(valid_ppo(NULL, valid, 2, 2, 1));
    reject(valid_ppo(valid, NULL, 2, 2, 1));
    reject(valid_ppo(valid, valid, 0, 2, 1));
    reject(valid_ppo(valid, valid, SIZE_MAX, 2, 1));
    reject(valid_ppo(negative, valid, 2, 2, 1));
    reject(valid_ppo(zero, valid, 2, 2, 1));
    reject(valid_ppo(large, valid, 2, 2, 1));
    reject(valid_ppo(valid, large, 2, 2, 1));
    reject(valid_ppo(valid, small, 2, 2, 1));
    reject(valid_ppo(valid, valid, 2, 2, 2));
    reject(valid_ppo(valid, valid, 2, 2, 0));
    reject(valid_ppo(valid, valid, 2, 2, -1));
    reject(valid_ppo(valid, valid, 2, 0, 1));
    reject(valid_ppo(valid, valid, 2, INT32_MAX, 1));
    reject(valid_ppo(valid, valid, 2, INT64_MAX, 1));
    reject(valid_ppo(valid, valid, 2, 2, INT64_MAX));
    reject(valid_ppo(valid, valid, 2, INT64_MIN, INT64_MIN));
}

static void grids(void)
{
    size_t groups = 5;
    for (size_t g = 2; g <= 5; ++g) {
        groups *= 5;
        for (size_t row = 0; row < groups; ++row) {
            size_t code = row;
            for (size_t i = 0; i < g; ++i) {
                x[row * g + i] = (int64_t)(code % 5) - 2;
                code /= 5;
            }
        }
        center(groups, g, NULL, 0);
    }
    for (int unit = 2; unit <= 10; ++unit) {
        for (int eps = 1; eps < unit; ++eps) {
            size_t n = 0;
            for (int r = 1; r <= 2 * unit + 1; ++r) {
                for (int a = -6; a <= 6; ++a) {
                    x[n] = r;
                    y[n++] = a;
                }
            }
            ppo(n, unit, eps, NULL, NULL, 0);
        }
    }
}

static uint32_t word(void)
{
    static uint32_t s = 0x65a91ef3;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static void extremes(void)
{
    for (size_t i = 0; i < CAP; ++i) {
        if (i < 1024)
            x[i] = INT32_MIN;
        else if (i < 2048)
            x[i] = INT32_MAX;
        else
            x[i] = (int64_t)word() + INT32_MIN;
    }
    x[0] = INT32_MAX;
    x[1024] = INT32_MIN;
    center(1, 19, NULL, 1);
    for (size_t g = 2; g <= 33; ++g)
        center(CAP / g, g, NULL, 0);
    const size_t wide[] = {63, 64, 127, 128, 255, 256, 511, 512, 1023, 1024};
    for (size_t i = 0; i < sizeof wide / sizeof *wide; ++i)
        center(CAP / wide[i], wide[i], NULL, 0);

    const int64_t ratios[] = {1, INT32_MAX, 2, INT32_MAX - 1};
    const int64_t advantages[] = {INT32_MIN, INT32_MAX, -1, 0, 1};
    for (size_t i = 0; i < CAP; ++i) {
        x[i] = i < 20 ? ratios[i % 4] : 1 + (int64_t)(word() % INT32_MAX);
        y[i] = i < 20 ? advantages[i / 4] : (int64_t)word() + INT32_MIN;
    }
    for (size_t n = 1; n <= 33; ++n)
        ppo(n, INT32_MAX - 1, 1, NULL, NULL, n == 19);
    ppo(CAP, INT32_MAX / 2 + 1, INT32_MAX / 2, NULL, NULL, 0);
    ppo(CAP - 1, INT32_MAX / 2, INT32_MAX / 4, NULL, NULL, 0);
}

/* The fixture stream contains whitespace-separated decimal integers. */
static int next_nonspace(FILE *f)
{
    int ch;
    do {
        ch = fgetc(f);
    } while (isspace(ch));
    return ch;
}

static int64_t number(FILE *f)
{
    char buffer[32], *end;
    size_t len = 0;
    int ch = next_nonspace(f);
    while (ch != EOF && !isspace(ch)) {
        CHECK(len + 1 < sizeof buffer && ch != 0);
        buffer[len++] = (char)ch;
        ch = fgetc(f);
    }
    CHECK(len > 0);
    buffer[len] = '\0';
    errno = 0;
    intmax_t v = strtoimax(buffer, &end, 10);
    CHECK(!errno && end == buffer + len && v >= INT64_MIN && v <= INT64_MAX);
    return (int64_t)v;
}

static void fixtures(const char *path)
{
    FILE *f = fopen(path, "r");
    CHECK(f != NULL);
    int64_t rows = number(f), samples = number(f);
    CHECK(rows > 0 && samples > 0);
    for (int64_t row = 0; row < rows; ++row) {
        int64_t size = number(f);
        CHECK(size >= 2 && size <= 1024);
        size_t g = (size_t)size;
        for (size_t i = 0; i < g; ++i)
            x[i] = number(f);
        for (size_t i = 0; i < g; ++i)
            y[i] = number(f);
        center(1, g, y, 0);
    }
    /* Batch consecutive PPO records with the same denominator and radius. */
    static int64_t values[CAP], flags[CAP];
    int64_t unit = 0, eps = 0;
    size_t n = 0;
    for (int64_t row = 0; row < samples; ++row) {
        int64_t u = number(f), e = number(f);
        if (n && (n == CAP || unit != u || eps != e)) {
            ppo(n, unit, eps, values, flags, 0);
            n = 0;
        }
        unit = u;
        eps = e;
        x[n] = number(f);
        y[n] = number(f);
        values[n] = number(f);
        flags[n++] = number(f);
    }
    ppo(n, unit, eps, values, flags, 0);
    CHECK(next_nonspace(f) == EOF && !ferror(f));
    CHECK(fclose(f) == 0);
    printf("fixtures center=%" PRId64 " ppo=%" PRId64 "\n", rows, samples);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    count = available_kernels(kernels);
    CHECK(count && count <= 3);
    preflight();
    fixtures(argv[1]);
    grids();
    extremes();
    printf("native");
    for (size_t i = 0; i < count; ++i)
        printf(" %s", kernels[i].name);
    printf(" groups=%zu center_lanes=%zu ppo_lanes=%zu differing_bits=0"
           " invalid_rejected=%zu mutations_rejected=%zu\n",
           groups_checked, center_lanes, ppo_lanes, invalid, mutations);
    return EXIT_SUCCESS;
}
