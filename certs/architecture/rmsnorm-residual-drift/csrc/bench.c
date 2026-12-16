#include "norm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { max_batch = 8, max_dim = 4096, max_outputs = 32, samples = 7 };
enum operation { stats, project };
static int32_t x[max_batch * max_dim], xm[max_batch * max_dim];
static int32_t w[max_outputs * max_dim], wm[max_outputs * max_dim];
static int32_t gamma[max_dim], scale[max_dim];
static int64_t reference[max_batch * max_outputs], result[max_batch * max_outputs];

static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void prepare(size_t batch, size_t dim, size_t outputs)
{
    for (size_t j = 0; j < dim; ++j) {
        gamma[j] = j ? (int32_t)(j % 9) - 4 : 100;
        scale[j] = 1 + (int32_t)(j % 8);
        for (size_t b = 0; b < batch; ++b)
            x[b * dim + j] = ((int32_t)((j * 37 + b * 13) % 101) - 50) * scale[j];
        for (size_t o = 0; o < outputs; ++o)
            w[o * dim + j] = (int32_t)((j * 53 + o * 43) % 211) - 105;
    }
    if (ns_prepare(x, w, gamma, scale, batch, dim, outputs, xm, wm) != NS_OK)
        fail("invalid benchmark fixture");
}

static double measure(enum operation op, int isa, size_t batch, size_t dim,
                      size_t outputs, size_t repeats)
{
    clock_t start = clock();
    for (size_t r = 0; r < repeats; ++r) {
        int status = op == stats ?
            ns_stats(isa, x, batch, dim, result) :
            ns_project(isa, xm, wm, batch, dim, outputs, result);
        if (status != NS_OK)
            fail("benchmark kernel failed");
    }
    clock_t stop = clock();
    if (start == (clock_t)-1 || stop == (clock_t)-1 || stop < start)
        fail("process clock unavailable");
    size_t words = batch * (op == stats ? (size_t)NS_FIELDS : outputs);
    if (memcmp(result, reference, words * sizeof *result))
        fail("output differs from scalar");
    return (double)(stop - start) / CLOCKS_PER_SEC;
}

static void report(enum operation op, size_t batch, size_t dim, size_t outputs)
{
    static const char *const names[] = {"scalar", "AVX2", "AVX-512F"};
    int status = op == stats ?
        ns_stats(NS_SCALAR, x, batch, dim, reference) :
        ns_project(NS_SCALAR, xm, wm, batch, dim, outputs, reference);
    if (status != NS_OK)
        fail("scalar reference failed");

    double baseline = 0.0;
    for (int isa = NS_SCALAR; isa <= NS_AVX512F; ++isa) {
        if (!ns_supported(isa))
            continue;
        /* Warm the inputs and choose a repetition count for this machine. */
        size_t repeats = 1;
        while (measure(op, isa, batch, dim, outputs, repeats) < 0.010) {
            if (repeats > SIZE_MAX / 2)
                fail("insufficient clock resolution");
            repeats *= 2;
        }
        double elapsed[samples];
        for (size_t i = 0; i < samples; ++i) {
            double t = measure(op, isa, batch, dim, outputs, repeats);
            size_t j = i;
            while (j && elapsed[j - 1] > t) {
                elapsed[j] = elapsed[j - 1];
                --j;
            }
            elapsed[j] = t;
        }
        double median = elapsed[samples / 2];
        if (median <= 0.0)
            fail("insufficient clock resolution");
        size_t units = batch * dim * (op == stats ? 1 : outputs);
        double rate = (double)units * (double)repeats / median / 1e9;
        if (isa == NS_SCALAR)
            baseline = rate;
        printf("%-7s %5zu %5zu %4zu %-9s %8.3f %s %6.2fx\n",
               op == stats ? "stats" : "project", batch, dim,
               op == stats ? (size_t)0 : outputs, names[isa], rate,
               op == stats ? "Gelem/s" : "GMAC/s ", rate / baseline);
    }
}

int main(void)
{
    static const size_t shapes[][3] = {{1, 257, 8}, {4, 1024, 16}, {8, 4096, 32}};
    puts("kernel  batch   dim  out ISA         throughput    speedup");
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; ++i) {
        size_t b = shapes[i][0], d = shapes[i][1], o = shapes[i][2];
        prepare(b, d, o);
        report(stats, b, d, o);
        report(project, b, d, o);
    }
    return EXIT_SUCCESS;
}
