#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { TRACES = 8, REPEATS = 2048, SAMPLES = 7 };
static struct batch inputs[TRACES];
static struct result outputs[TRACES];

static void prepare(struct batch *b, size_t seed)
{
    b->n = 256;
    b->steps = 16;
    b->dims = 8;
    for (size_t i = 0; i < b->n; ++i) {
        b->pin[i] = (i + seed) % 17 == 0;
        b->keep[i] = (i + seed) % 3 == 0;
        for (size_t t = 0; t < b->steps; ++t)
            b->weights[t * b->n + i] = 1 + (int64_t)((17 * i + 11 * t + seed) % 256);
        for (size_t k = 0; k < b->dims; ++k)
            b->values[k * b->n + i] = (int64_t)((991 * i + 137 * k + seed) % 8193) - 4096;
    }
}

static int64_t now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts)) {
        perror("clock");
        exit(2);
    }
    return (int64_t)ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static int compare(const void *left, const void *right)
{
    const double x = *(const double *)left, y = *(const double *)right;
    return (x > y) - (x < y);
}

static double measure(void (*kernel)(const struct batch *, struct result *))
{
    const int64_t start = now_ns();
    for (size_t r = 0; r < REPEATS; ++r)
        for (size_t i = 0; i < TRACES; ++i)
            kernel(&inputs[i], &outputs[i]);
    return (double)(now_ns() - start) / (REPEATS * TRACES);
}

int benchmark(const struct engine *engines, size_t count)
{
    struct result baseline[TRACES] = {0};
    for (size_t i = 0; i < TRACES; ++i) {
        prepare(&inputs[i], i);
        engines[0].scores(&inputs[i], &baseline[i]);
        engines[0].mass(&inputs[i], &baseline[i]);
    }
    printf("benchmark n=%zu steps=%zu d=%zu traces=%d calls/sample=%d samples=%d\n",
           inputs[0].n, inputs[0].steps, inputs[0].dims, TRACES, TRACES * REPEATS, SAMPLES);
    double scores[MAX_ENGINES][SAMPLES], mass[MAX_ENGINES][SAMPLES];
    for (size_t round = 0; round < SAMPLES; ++round) {
        for (size_t j = 0; j < count; ++j) {
            const size_t k = (round + j) % count;
            memset(outputs, 0, sizeof(outputs));
            scores[k][round] = measure(engines[k].scores);
            mass[k][round] = measure(engines[k].mass);
            if (memcmp(baseline, outputs, sizeof(outputs))) {
                fprintf(stderr, "benchmark mismatch for %s\n", engines[k].name);
                return 1;
            }
        }
    }
    for (size_t k = 0; k < count; ++k) {
        qsort(scores[k], SAMPLES, sizeof(double), compare);
        qsort(mass[k], SAMPLES, sizeof(double), compare);
        const double a = scores[k][SAMPLES / 2], b = mass[k][SAMPLES / 2];
        if (a <= 0 || b <= 0)
            return 2;
        printf("%s scores+victim=%.2f ns (%.3fx) mass+residual=%.2f ns (%.3fx)\n",
               engines[k].name, a, scores[0][SAMPLES / 2] / a, b, mass[0][SAMPLES / 2] / b);
    }
    return 0;
}
