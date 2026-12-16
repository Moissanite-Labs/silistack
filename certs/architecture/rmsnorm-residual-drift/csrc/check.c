#include "norm.h"

#include <stdio.h>
#include <stdlib.h>

static unsigned checks;

#define CHECK(expr) do { \
    ++checks; \
    if (!(expr)) { \
        fprintf(stderr, "check.c line %d failed: %s\n", __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

/* Exact-size allocations let the sanitizer catch overreads at SIMD tails. */
static void matrix(size_t batch, size_t dim)
{
    enum { outputs = 3 };
    int32_t *x = malloc(batch * dim * sizeof *x);
    int32_t *w = malloc(outputs * dim * sizeof *w);
    int32_t *gamma = malloc(dim * sizeof *gamma);
    int32_t *s = malloc(dim * sizeof *s);
    int32_t *xm = malloc(batch * dim * sizeof *xm);
    int32_t *wm = malloc(outputs * dim * sizeof *wm);
    int64_t *stats = malloc(batch * NS_FIELDS * sizeof *stats);
    int64_t *dots = malloc(batch * outputs * sizeof *dots);
    CHECK(x && w && gamma && s && xm && wm && stats && dots);
    for (size_t j = 0; j < dim; ++j) {
        gamma[j] = j == 0 ? 100 : (int32_t)(j % 11) - 5;
        s[j] = 1 + (int32_t)(j % 8);
        for (size_t b = 0; b < batch; ++b)
            x[b * dim + j] = ((int32_t)((j * 199 + b * 23) % 8193) - 4096) * s[j];
        for (size_t o = 0; o < outputs; ++o)
            w[o * dim + j] = (int32_t)((j * 157 + o * 47) % 513) - 256;
    }
    CHECK(ns_prepare(x, w, gamma, s, batch, dim, outputs, xm, wm) == NS_OK);
    for (int isa = NS_SCALAR; isa <= NS_AUTO; ++isa) {
        if (!ns_supported(isa)) {
            CHECK(ns_stats(isa, x, batch, dim, stats) == NS_UNSUPPORTED);
            CHECK(ns_project(isa, xm, wm, batch, dim, outputs, dots) == NS_UNSUPPORTED);
            continue;
        }
        CHECK(ns_stats(isa, x, batch, dim, stats) == NS_OK);
        CHECK(ns_project(isa, xm, wm, batch, dim, outputs, dots) == NS_OK);
        for (size_t b = 0; b < batch; ++b) {
            int64_t sum = 0, square = 0, raw[outputs] = {0};
            for (size_t j = 0; j < dim; ++j) {
                int64_t v = x[b * dim + j];
                sum += v;
                square += v * v;
                for (size_t o = 0; o < outputs; ++o)
                    raw[o] += v * gamma[j] * w[o * dim + j];
            }
            int64_t origin = x[b * dim], n = (int64_t)dim;
            const int64_t *row = stats + NS_FIELDS * b;
            CHECK(row[0] == sum);
            CHECK(row[1] == square);
            CHECK(row[2] == sum - n * origin);
            CHECK(row[3] == square - 2 * origin * sum + n * origin * origin);
            CHECK(row[4] == n * square - sum * sum);
            for (size_t o = 0; o < outputs; ++o)
                CHECK(dots[b * outputs + o] == raw[o]);
        }
    }
    free(x);
    free(w);
    free(gamma);
    free(s);
    free(xm);
    free(wm);
    free(stats);
    free(dots);
}

static void extremes(int isa)
{
    static int32_t x[NS_LIMIT];
    int64_t m[NS_FIELDS], dot;
    const int64_t n = NS_LIMIT;
    for (size_t i = 0; i < NS_LIMIT; ++i)
        x[i] = i == 0 ? NS_LIMIT : -NS_LIMIT;
    CHECK(ns_stats(isa, x, 1, NS_LIMIT, m) == NS_OK);
    CHECK(m[3] == (n - 1) * 4 * n * n);
    CHECK(m[4] == (n - 1) * 4 * n * n);
    CHECK(ns_project(isa, x, x, 1, NS_LIMIT, 1, &dot) == NS_OK);
    CHECK(dot == n * n * n);
    CHECK(ns_rms(isa, x, NS_LIMIT, 0, NS_EPS_LIMIT, NS_LIMIT * 131071u, 131071) == NS_OK);
    CHECK(ns_rms(isa, x, NS_LIMIT, 1, NS_EPS_LIMIT, NS_LIMIT, 1) == NS_MISMATCH);
    CHECK(ns_rms(isa, x, NS_LIMIT, 1, 1, UINT32_MAX, UINT32_MAX) == NS_MISMATCH);
    x[0] = 3;
    CHECK(ns_rms(isa, x, 1, 16, 1, 5, 1) == NS_OK);
    CHECK(ns_rms(isa, x, 1, 16, 0, 5, 1) == NS_INVALID);
    CHECK(ns_rms(isa, x, 1, 16, 1, 0, 1) == NS_INVALID);
    CHECK(ns_stats(isa, x, 1, SIZE_MAX, m) == NS_RANGE);
    CHECK(ns_stats(isa, NULL, 1, 1, m) == NS_INVALID);
    x[15] = INT32_MIN;
    CHECK(ns_stats(isa, x, 1, 16, m) == NS_RANGE);
    CHECK(ns_project(isa, x, x, 1, 16, 1, &dot) == NS_RANGE);
}

int main(void)
{
    CHECK(ns_supported(NS_SCALAR));
    CHECK(ns_supported(NS_AUTO));
    CHECK(!ns_supported(-1));
    for (size_t d = 1; d <= 35; ++d)
        matrix(1 + d % 4, d);
    matrix(1, 1023);
    matrix(3, 1024);
    matrix(8, 4097);
    matrix(2, NS_LIMIT);
    for (int isa = NS_SCALAR; isa <= NS_AUTO; ++isa)
        if (ns_supported(isa))
            extremes(isa);

    int32_t v = NS_LIMIT, one = 1, zero = 0, a, b;
    CHECK(ns_prepare(&one, &one, &one, &v, 1, 1, 1, &a, &b) == NS_INEXACT);
    CHECK(ns_prepare(&v, &v, &v, &v, 1, 1, 1, &a, &b) == NS_RANGE);
    CHECK(ns_prepare(&v, &v, &one, &zero, 1, 1, 1, &a, &b) == NS_INVALID);
    printf("native self-test passed (%u checks)\n", checks);
    return EXIT_SUCCESS;
}
