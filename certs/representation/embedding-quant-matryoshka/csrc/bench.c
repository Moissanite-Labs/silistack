#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_D = 4096, MAX_N = 4096, SAMPLES = 5 };
static uint8_t bits[MAX_D / 8], docs[MAX_N * (MAX_D / 8)];
static int8_t query[MAX_D];
static int64_t expected[MAX_N], scores[MAX_N];

static unsigned next_byte(void) {
    static uint32_t s = UINT32_C(0xb246bf7d);
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s & 255;
}

static void scan(int isa, int asym, size_t d, size_t n, int64_t *dst) {
    int status = asym ? eq_asymmetric(isa, d, n, query, docs, dst)
                      : eq_binary(isa, d, n, bits, docs, dst);
    if (status) {
        fputs("scoring failed\n", stderr);
        exit(EXIT_FAILURE);
    }
}

static double measure(int isa, int asym, size_t d, size_t n, unsigned scans) {
    clock_t start = clock();
    for (unsigned i = 0; i < scans; ++i) scan(isa, asym, d, n, scores);
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end < start) {
        fputs("CPU time unavailable\n", stderr);
        exit(EXIT_FAILURE);
    }
    if (memcmp(scores, expected, n * sizeof scores[0])) {
        fputs("score mismatch during benchmark\n", stderr);
        exit(EXIT_FAILURE);
    }
    return (double)(end - start) / CLOCKS_PER_SEC;
}

static double throughput(int isa, int asym, size_t d, size_t n) {
    unsigned scans = 1;
    /* Warm the buffers, doubling until the batch consumes at least 20 ms. */
    while (measure(isa, asym, d, n, scans) < 0.020) {
        if (scans >= 1u << 28) {
            fputs("CPU clock has insufficient resolution\n", stderr);
            exit(EXIT_FAILURE);
        }
        scans *= 2;
    }
    double times[SAMPLES];
    for (int i = 0; i < SAMPLES; ++i) {
        double elapsed = measure(isa, asym, d, n, scans);
        int j = i;
        while (j > 0 && times[j - 1] > elapsed) {
            times[j] = times[j - 1];
            --j;
        }
        times[j] = elapsed;
    }
    if (times[SAMPLES / 2] <= 0) {
        fputs("invalid median time\n", stderr);
        exit(EXIT_FAILURE);
    }
    return (double)n * scans / times[SAMPLES / 2] / 1e6;
}

static void compare(size_t d, size_t n) {
    const char *names[] = {"auto", "scalar", "AVX2", "AVX-512F"};
    for (int asym = 0; asym <= 1; ++asym) {
        scan(EQ_SCALAR, asym, d, n, expected);
        double baseline = 0;
        for (int isa = EQ_SCALAR; isa <= EQ_AVX512F; ++isa) {
            if (!eq_supported(isa)) continue;
            double rate = throughput(isa, asym, d, n);
            if (isa == EQ_SCALAR) baseline = rate;
            printf("%5zu %5zu %-11s %-9s %9.3f %7.2fx\n", d, n,
                   asym ? "asymmetric" : "binary", names[isa], rate, rate / baseline);
        }
    }
}

int main(void) {
    for (size_t i = 0; i < sizeof bits; ++i) bits[i] = (uint8_t)next_byte();
    for (size_t i = 0; i < MAX_D; ++i) query[i] = (int8_t)((int)next_byte() - 128);
    for (size_t i = 0; i < sizeof docs; ++i) docs[i] = (uint8_t)next_byte();
    puts("    d     n operation   path       M docs/s  speedup");
    compare(256, 1024);
    compare(1537, 257);
    compare(MAX_D, MAX_N);
    return EXIT_SUCCESS;
}
