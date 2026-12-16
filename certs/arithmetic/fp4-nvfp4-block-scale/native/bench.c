#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { COLS = 1032, VALUES = 16 * COLS, SAMPLES = 9, REPEATS = 128 };

static int32_t x[VALUES], s[VALUES/16], twice[VALUES];
static uint8_t bytes[VALUES/2];
static int64_t matrix[VALUES], transformed[VALUES];

static int64_t now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (int64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void fill(size_t width)
{
    uint32_t state = 23;
    for (size_t i = 0; i < VALUES; ++i) {
        state = state * 1664525u + 1013904223u;
        if (!width) {
            matrix[i] = (int32_t)(state % (2*LIMIT+1)) - LIMIT;
        } else {
            if (i % width == 0)
                s[i/width] = 1 + (int32_t)((state >> 8) % (LIMIT/6));
            int32_t peak = 6*s[i/width];
            x[i] = (int32_t)(state % (2*peak+1)) - peak;
        }
    }
}

static int64_t elapsed(const struct engine *e, size_t width)
{
    int64_t t = now();
    if (width) {
        for (size_t r = 0; r < REPEATS; ++r) {
            e->encode(VALUES/width, width, x, s, bytes);
            e->decode(VALUES/width, width, bytes, s, twice);
        }
    } else {
        for (size_t r = 0; r < REPEATS; ++r)
            e->h16(COLS, matrix, transformed);
    }
    return now() - t;
}

static int compare(const void *a, const void *b)
{
    int64_t x1 = *(const int64_t *)a, x2 = *(const int64_t *)b;
    return (x1 > x2) - (x1 < x2);
}

static int run(const struct engine **engines, size_t n, size_t width, const char *name)
{
    int64_t times[MAX_ENGINES][SAMPLES];
    static uint8_t expected_bytes[VALUES/2];
    static int32_t expected_twice[VALUES];
    static int64_t expected_matrix[VALUES];
    fill(width);
    if (width) {
        engines[0]->encode(VALUES/width, width, x, s, expected_bytes);
        engines[0]->decode(VALUES/width, width, expected_bytes, s, expected_twice);
    } else {
        engines[0]->h16(COLS, matrix, expected_matrix);
    }
    for (size_t k = 0; k < n; ++k)
        elapsed(engines[k], width);
    for (size_t r = 0; r < SAMPLES; ++r) {
        for (size_t step = 0; step < n; ++step) {
            size_t k = (r + step) % n;
            if (width) {
                memset(bytes, 0xa5, sizeof bytes);
                memset(twice, 0x5a, sizeof twice);
            } else {
                memset(transformed, 0x5a, sizeof transformed);
            }
            times[k][r] = elapsed(engines[k], width);
            int mismatch = width
                ? memcmp(bytes, expected_bytes, sizeof bytes)
                  || memcmp(twice, expected_twice, sizeof twice)
                : memcmp(transformed, expected_matrix, sizeof transformed);
            if (mismatch) {
                fprintf(stderr, "%s %s benchmark mismatch\n", name, engines[k]->name);
                return 0;
            }
            if (times[k][r] <= 0) {
                fputs("nonpositive benchmark duration\n", stderr);
                return 0;
            }
        }
    }
    for (size_t k = 0; k < n; ++k) {
        qsort(times[k], SAMPLES, sizeof(int64_t), compare);
        double median = (double)times[k][SAMPLES/2];
        printf("%s %s median_ns_per_value=%.3f speedup_vs_scalar=%.2fx mismatches=0\n", name, engines[k]->name,
               median / (REPEATS*VALUES), times[0][SAMPLES/2] / median);
    }
    return 1;
}

int benchmark(const struct engine **engines, size_t n)
{
    printf("median samples=%d repetitions=%d values=%d\n", SAMPLES, REPEATS, VALUES);
    return run(engines, n, 16, "encode+decode-B16")
        && run(engines, n, 32, "encode+decode-B32")
        && run(engines, n, 0, "H16");
}
