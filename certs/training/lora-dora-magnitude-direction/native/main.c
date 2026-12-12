#include "engine.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Alignas(64) static Batch batch;
_Alignas(64) static Results reference, actual;

static void require(int condition, const char *reason)
{
    if (!condition) {
        fprintf(stderr, "native verification failed: %s\n", reason);
        exit(EXIT_FAILURE);
    }
}

/* H^T H = 4I. In the two preimages, the first two coordinates coincide.
   Across the whole batch, V - W therefore factors through two columns of H. */
static void transform(Row dst[DIM], size_t j, int x, int y, int u, int v)
{
    dst[0][j] = x + y + u + v;
    dst[1][j] = x - y + u - v;
    dst[2][j] = x + y - u - v;
    dst[3][j] = x - y - u + v;
}

static void generate(void)
{
    /* 5 + u^2 + v^2 = t^2 */
    static const int triples[][3] = {
        {0, 2, 3}, {2, 4, 5}, {4, 10, 11}, {8, 10, 13},
        {10, 16, 19}, {6, 20, 21}, {18, 20, 27}
    };
    const size_t count = sizeof triples / sizeof triples[0];
    for (size_t j = 0; j < COLUMNS; ++j) {
        const int *p = triples[(j / count) % count];
        const int *q = triples[(j + 1) % count];
        const int x = (j & 8) ? -1 : 1, y = (j & 16) ? -2 : 2;
        const int u0 = (j & 32) ? -p[0] : p[0], v0 = (j & 64) ? -p[1] : p[1];
        const int u = (j & 128) ? -q[0] : q[0], v = (j & 256) ? -q[1] : q[1];
        transform(batch.w, j, x, y, u0, v0);
        transform(batch.v, j, x, y, u, v);
        batch.a[0][j] = u - u0;
        batch.a[1][j] = v - v0;
        batch.c0[j] = 2 * p[2];
        batch.c[j] = 2 * q[2];
        batch.m[j] = 1 + (int)(j * 13 % 61);
        for (size_t i = 0; i < DIM; ++i)
            batch.g[i][j] = j % 11 == 10 ? batch.v[i][j]
                                         : (int)((17 * j + i * 7) % 39) - 19;
    }
    require(batch.a[0][0] * batch.a[1][1] != batch.a[0][1] * batch.a[1][0],
            "rank-two factor");
}

/* All inputs including fault cases have absolute value <= 64.
   Dot products are bounded by 16384, |q_i| by 1310720, and the largest
   SIMD multiply operand (a squared dot product) by 2^28. Even 4 q_i^2
   is below 2^43. Check before any scalar or vector multiplications. */
static int bounded(int64_t v)
{
    return v >= -64 && v <= 64;
}

static int admissible(size_t j)
{
    for (size_t i = 0; i < DIM; ++i)
        if (!bounded(batch.w[i][j]) || !bounded(batch.v[i][j]) || !bounded(batch.g[i][j]))
            return 0;
    return bounded(batch.a[0][j]) && bounded(batch.a[1][j])
        && batch.c0[j] > 0 && batch.c0[j] <= 64
        && batch.c[j] > 0 && batch.c[j] <= 64
        && batch.m[j] > 0 && batch.m[j] <= 64;
}

static int equal(const Results *lhs, const Results *rhs, size_t n)
{
    for (size_t k = 0; k < FIELDS; ++k)
        if (memcmp(lhs->value[k], rhs->value[k], n * sizeof(int64_t)))
            return 0;
    return 1;
}

static int valid(const Results *out, size_t n)
{
    for (size_t k = 0; k < RADIAL; ++k)
        for (size_t j = 0; j < n; ++j)
            if (out->value[k][j])
                return 0;
    return 1;
}

static void check_tails(Kernel run)
{
    for (size_t n = 0; n <= 17; ++n) {
        for (size_t k = 0; k < FIELDS; ++k)
            for (size_t j = 0; j < 25; ++j)
                actual.value[k][j] = INT64_MIN;
        run(&batch, &actual, n);
        require(equal(&actual, &reference, n), "short batch");
        for (size_t k = 0; k < FIELDS; ++k)
            for (size_t j = n; j < 25; ++j)
                require(actual.value[k][j] == INT64_MIN, "tail overwrite");
    }
}

/* A deliberately invalid norm at the input limit. Each projection numerator
   is -3 * 2^18, so the energy residual is -12 * 2^38, beyond 32 bits. */
static void check_wide_residual(Kernel run)
{
    for (size_t j = 0; j < 8; ++j) {
        for (size_t i = 0; i < DIM; ++i)
            batch.v[i][j] = batch.g[i][j] = 64;
        batch.c[j] = 64;
        require(admissible(j), "wide fault domain");
    }
    run(&batch, &actual, 8);
    for (size_t j = 0; j < 8; ++j)
        require(actual.value[ENERGY][j] == -12 * (INT64_C(1) << 38),
                "truncated energy residual");
    generate();
}

/* Use a full vector plus a tail. A damaged certificate must fail, and each
   engine must agree bit for bit on how it fails. Perturbing g or m alone
   gives another valid identity, so compare its witnesses to the original. */
static size_t mutations(Kernel run, Kernel scalar)
{
    enum { N = 15 };
    static Results damaged;
    size_t caught = 0;
    for (size_t j = 0; j < N; ++j) {
        int64_t *fields[] = {
            &batch.w[0][j], &batch.w[1][j], &batch.w[2][j], &batch.w[3][j],
            &batch.v[0][j], &batch.v[1][j], &batch.v[2][j], &batch.v[3][j],
            &batch.a[0][j], &batch.a[1][j], &batch.c0[j], &batch.c[j],
            &batch.g[0][j], &batch.g[1][j], &batch.g[2][j], &batch.g[3][j], &batch.m[j]
        };
        const size_t field_count = sizeof fields / sizeof fields[0];
        for (size_t f = 0; f < field_count; ++f) {
            ++*fields[f];
            require(admissible(j), "fault outside kernel domain");
            scalar(&batch, &damaged, N);
            run(&batch, &actual, N);
            require(equal(&actual, &damaged, N), "fault disagreement");
            require(!equal(&actual, &reference, N), "undetected input fault");
            if (f < field_count - (DIM + 1))  /* Exclude g and m. */
                require(!valid(&actual, N), "undetected residual");
            if (f < 2 * DIM) {
                const size_t k = f < DIM ? NORM0 : NORM;
                require(actual.value[k][j] && actual.value[UPDATE + f % DIM][j],
                        "missing column fault response");
            }
            if (fields[f] == &batch.a[0][j] || fields[f] == &batch.a[1][j])
                for (size_t i = 0; i < DIM; ++i)
                    require(actual.value[UPDATE + i][j], "missing factor fault response");
            if (fields[f] == &batch.c0[j])
                require(actual.value[NORM0][j], "missing base norm fault response");
            if (fields[f] == &batch.c[j] && j == 0) {
                for (size_t k = NORM; k <= DORA; ++k)
                    require(actual.value[k][j] != 0, "missing norm fault response");
            }
            --*fields[f];
            ++caught;
        }
    }
    run(&batch, &actual, N);
    require(equal(&actual, &reference, N), "fault restoration");
    for (size_t k = 0; k < FIELDS; ++k) {
        /* Flip each bit, including the sign bit, without signed shifts. */
        unsigned char *bytes = (unsigned char *)&actual.value[k][7];
        for (unsigned int bit = 0; bit < 64; ++bit) {
            const unsigned char mask = (unsigned char)(1u << (bit % CHAR_BIT));
            bytes[bit / CHAR_BIT] ^= mask;
            require(!equal(&actual, &reference, N), "undetected output bit flip");
            if (k < RADIAL)
                require(!valid(&actual, N), "undetected residual bit flip");
            bytes[bit / CHAR_BIT] ^= mask;
            ++caught;
        }
    }
    return caught;
}

static int compare_ticks(const void *a, const void *b)
{
    const clock_t x = *(const clock_t *)a, y = *(const clock_t *)b;
    return (x > y) - (x < y);
}

static double benchmark(Kernel run)
{
    enum { N = 1024, REPEATS = 2048, TRIALS = 7 };
    clock_t ticks[TRIALS];
    run(&batch, &actual, N);
    for (size_t trial = 0; trial < TRIALS; ++trial) {
        const clock_t start = clock();
        for (size_t i = 0; i < REPEATS; ++i)
            run(&batch, &actual, N);
        const clock_t end = clock();
        require(start != (clock_t)-1 && end != (clock_t)-1 && end > start, "CPU timer");
        ticks[trial] = end - start;
        require(equal(&actual, &reference, N), "benchmark mismatch");
    }
    qsort(ticks, TRIALS, sizeof ticks[0], compare_ticks);
    return 1e9 * (double)ticks[TRIALS / 2] / CLOCKS_PER_SEC / N / REPEATS;
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Engine engines[MAX_ENGINES];
    const size_t count = available(engines);
    const Engine selected = engines[count - 1];
    generate();
    for (size_t j = 0; j < COLUMNS; ++j)
        require(admissible(j), "input domain");
    const int64_t saved = batch.c[0];
    batch.c[0] = 0;
    require(!admissible(0), "zero norm");
    batch.c[0] = 65;
    require(!admissible(0), "out of range");
    batch.c[0] = saved;

    selected.run(&batch, &reference, COLUMNS);
    require(valid(&reference, COLUMNS), "dispatched residual");
    for (size_t j = 10; j < COLUMNS; j += 11)
        for (size_t i = 0; i < DIM; ++i)
            require(reference.value[TANGENT + i][j] == 0, "collinear gradient");
    printf("native columns=%d fields=%d dispatch=%s domain_faults=2\n",
           COLUMNS, FIELDS, selected.name);
    for (size_t e = 0; e < count; ++e) {
        check_tails(engines[e].run);
        check_wide_residual(engines[e].run);
        const size_t caught = mutations(engines[e].run, engines[0].run);
        memset(&actual, 0xa5, sizeof actual);
        engines[e].run(&batch, &actual, COLUMNS);
        require(valid(&actual, COLUMNS), "nonzero residual");
        require(equal(&actual, &reference, COLUMNS), "output mismatch");
        printf("%s differing_bits=0 residuals=0 mutations_caught=%zu\n",
               engines[e].name, caught);
    }

    if (argc == 2) {
        double baseline = 0.0;
        for (size_t e = 0; e < count; ++e) {
            const double ns = benchmark(engines[e].run);
            if (e == 0)
                baseline = ns;
            printf("%s %.3f ns/column speedup=%.2fx\n",
                   engines[e].name, ns, baseline / ns);
        }
    }
    return EXIT_SUCCESS;
}
