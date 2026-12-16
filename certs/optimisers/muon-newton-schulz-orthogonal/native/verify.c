#define _POSIX_C_SOURCE 200809L

#include "kernels.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Alignas(64) static Batch inputs;
_Alignas(64) static Result expected, actual;

static void fail(const char *message)
{
    fprintf(stderr, "native failure: %s\n", message);
    exit(EXIT_FAILURE);
}

/* Integer recurrence with fixed seed, used only to mix the spectra. */
static int64_t sample(void)
{
    static uint64_t state = 127;
    state = (48271 * state) % 2147483647;
    return (int64_t)(state % 1000000001);
}

static void generate(void)
{
    static const int64_t special[][4] = {
        {3, 4, 5, 2}, {0, 0, 0, 1}, {9, 0, 0, 5}, {0, 2, 0, 1},
        {0, 0, 5, 2}, {1000000000, 1000000000, 1000000000, 1000000000},
        /* Close to 3q^2 (+1, -2) and 5q^2 (+1, -1) in squared units. */
        {708158977, 0, 0, 408855776}, {0, 518408351, 0, 299303201},
        {0, 0, 299537289, 133957148}, {70711162, 0, 0, 31622993}
    };
    for (size_t i = 0; i < CAPACITY; ++i) {
        if (i < 3) {
            static const int64_t witness[][2] = {{9, 5}, {2, 1}, {5, 2}};
            inputs.x[i] = witness[i][0];
            inputs.d[i] = witness[i][1];
        } else {
            /* 197 is coprime to 50100. Visit every numerator/denominator pair. */
            size_t j = ((i-3)*197) % 50100;
            inputs.x[i] = (int64_t)(j % 501) - 250;
            inputs.d[i] = (int64_t)(j / 501) + 1;
        }
        size_t k = i % 64;
        if (k < sizeof special / sizeof special[0]) {
            inputs.u[i] = special[k][0];
            inputs.v[i] = special[k][1];
            inputs.w[i] = special[k][2];
            inputs.q[i] = special[k][3];
        } else {
            inputs.u[i] = sample();
            inputs.v[i] = sample();
            inputs.w[i] = sample();
            inputs.q[i] = 1 + sample() % 1000000000;
        }
    }
}

/* An independent exact oracle. The maps come from the factored errors
 * and the cubic error from its expansion. For the spectrum use a square
 * of a sum (at most 9 * 10^18) and remove the three cross terms. */
static void reference(void)
{
    unsigned char seen[50100] = {0};
    for (size_t i = 0; i < CAPACITY; ++i) {
        int64_t x = inputs.x[i], d = inputs.d[i];
        if (x < -250 || x > 250 || d < 1 || d > 100)
            fail("coordinate domain");
        if (i >= 3 && seen[(d-1)*501 + x + 250]++)
            fail("duplicate grid point");
        int64_t gap = d - x;
        int64_t den3 = 2*d*d*d, den5 = 8*d*d*d*d*d;
        int64_t p3 = den3 - gap*gap*(2*d+x);
        int64_t p5 = den5 - gap*gap*gap*(3*x*x + 9*x*d + 8*d*d);
        int64_t error = den3 - 3*x*d*d + x*x*x;
        if (den3 - p3 != error)
            fail("cubic identity");
        if (x > 0 && x < d &&
            (p3 <= 2*x*d*d || p3 >= den3 || p5 <= 8*x*d*d*d*d || p5 >= den5))
            fail("strict contraction on (0,1)");
        expected.col[CUBIC][i] = p3;
        expected.col[QUINTIC][i] = p5;
        expected.col[ERROR3][i] = error;

        int64_t u = inputs.u[i], v = inputs.v[i], w = inputs.w[i], q = inputs.q[i];
        if (u < 0 || v < 0 || w < 0 || q < 1 || u > 1000000000 ||
            v > 1000000000 || w > 1000000000 || q > 1000000000)
            fail("spectrum domain");
        int64_t sum = (u+v+w)*(u+v+w) - 2*(u*v+v*w+w*u);
        int64_t max = u;
        if (v > max)
            max = v;
        if (w > max)
            max = w;
        if (sum < max*max)
            fail("Frobenius bound");
        expected.col[SUM2][i] = sum;
        expected.col[MAX2][i] = max*max;
        expected.col[SAFE][i] = (u+v+w > 0);
        expected.col[SIGN_LOSS][i] = (max*max - 3*q*q >= 0);
        expected.col[ESCAPE][i] = (max*max - 5*q*q > 0);
    }
}

static void run(Engine e, size_t first, size_t end)
{
    e.maps(&inputs, &actual, first, end);
    e.bounds(&inputs, &actual, first, end);
}

static int matches(size_t first, size_t end)
{
    for (size_t f = 0; f < FIELDS; ++f) {
        if (memcmp(actual.col[f]+first, expected.col[f]+first,
                   (end-first)*sizeof(int64_t)) != 0)
            return 0;
    }
    return 1;
}

static void check(Engine e)
{
    /* Reject writes on either side of a short, unaligned span. */
    for (size_t n = 0; n <= 17; ++n) {
        const size_t first = 3, end = first+n;
        for (size_t f = 0; f < FIELDS; ++f)
            for (size_t i = 0; i < 32; ++i)
                actual.col[f][i] = INT64_MIN;
        run(e, first, end);
        for (size_t f = 0; f < FIELDS; ++f)
            for (size_t i = 0; i < 32; ++i)
                if ((i < first || i >= end) && actual.col[f][i] != INT64_MIN)
                    fail("out-of-range write");
        if (!matches(first, end))
            fail("short batch");
    }
    memset(&actual, 0x55, sizeof actual);
    run(e, 0, CAPACITY);
    if (!matches(0, CAPACITY)) {
        for (size_t f = 0; f < FIELDS; ++f)
            for (size_t i = 0; i < CAPACITY; ++i)
                if (actual.col[f][i] != expected.col[f][i]) {
                    fprintf(stderr, "%s field %zu row %zu: got %" PRId64 ", expected %" PRId64 "\n",
                            e.name, f, i, actual.col[f][i], expected.col[f][i]);
                    fail("integer mismatch");
                }
        fail("bit mismatch");
    }
}

static size_t inject(Engine e)
{
    size_t killed = 0;
    /* Flip every bit of each result field in eight rows and the final scalar tail. */
    for (size_t f = 0; f < FIELDS; ++f) {
        for (size_t j = 0; j <= 8; ++j) {
            size_t i = j < 8 ? j : CAPACITY - 1;
            for (unsigned bit = 0; bit < 64; ++bit) {
                int64_t mask = bit == 63 ? INT64_MIN : INT64_C(1) << bit;
                actual.col[f][i] ^= mask;
                if (matches(i, i+1))
                    fail("undetected output corruption");
                actual.col[f][i] ^= mask;
                ++killed;
            }
        }
    }
    /* Perturb each input independently with the reference held fixed. */
    int64_t *columns[] = {inputs.x, inputs.d, inputs.u, inputs.v, inputs.w, inputs.q};
    for (size_t k = 0; k < sizeof columns / sizeof columns[0]; ++k) {
        ++columns[k][0];
        run(e, 0, 8);
        if (matches(0, 8))
            fail("undetected input corruption");
        --columns[k][0];
        ++killed;
    }
    run(e, 0, 8);
    if (!matches(0, CAPACITY))
        fail("corruption recovery");
    return killed;
}

enum { ROWS = 8192, REPEATS = 512, SAMPLES = 7 };

static double seconds(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now))
        fail("monotonic clock unavailable");
    return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

static double measure(Kernel kernel)
{
    /* A volatile indirect call keeps repeated identical batches observable. */
    Kernel volatile call = kernel;
    call(&inputs, &actual, 0, ROWS);
    double start = seconds();
    for (size_t i = 0; i < REPEATS; ++i)
        call(&inputs, &actual, 0, ROWS);
    double elapsed = seconds() - start;
    if (elapsed <= 0 || !matches(0, ROWS))
        fail("benchmark");
    return elapsed * 1e9 / (ROWS * REPEATS);
}

static double median(double a[SAMPLES])
{
    for (size_t i = 1; i < SAMPLES; ++i) {
        double x = a[i];
        size_t j = i;
        while (j > 0 && x < a[j-1]) {
            a[j] = a[j-1];
            --j;
        }
        a[j] = x;
    }
    return a[SAMPLES/2];
}

static void benchmark(const Engine engines[], size_t count)
{
    double maps[3][SAMPLES], bounds[3][SAMPLES];
    for (size_t s = 0; s < SAMPLES; ++s) {
        for (size_t k = 0; k < count; ++k) {
            size_t i = (s+k) % count;
            maps[i][s] = measure(engines[i].maps);
            bounds[i][s] = measure(engines[i].bounds);
        }
    }
    double base_maps = median(maps[0]), base_bounds = median(bounds[0]);
    printf("bench median of %d samples, %d x %d rows per sample\n", SAMPLES, REPEATS, ROWS);
    for (size_t i = 0; i < count; ++i) {
        double p = median(maps[i]), b = median(bounds[i]);
        printf("%-8s maps %.3f ns/row (%.2fx), bounds %.3f ns/row (%.2fx)\n",
               engines[i].name, p, base_maps/p, b, base_bounds/b);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0))
        fail("usage: verify [--bench]");
    Engine engines[3];
    size_t count = detect(engines);
    generate();
    reference();
    printf("native rows=%d fields=%d dispatch=%s\n", CAPACITY, FIELDS, engines[count-1].name);
    for (size_t i = count; i > 0; --i) {
        Engine e = engines[i-1];
        check(e);
        size_t killed = inject(e);
        printf("%-8s PASS differing_bits=0 short_lengths=18 mutations_rejected=%zu\n",
               e.name, killed);
    }
    if (argc == 2)
        benchmark(engines, count);
    return EXIT_SUCCESS;
}
