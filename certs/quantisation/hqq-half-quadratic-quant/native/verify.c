#include "hqq.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { CASES = 16384, EXTREMES = 4, BOUNDARIES = 256, LIMIT = 1 << 20 };

typedef struct {
    const char *name;
    dot_fn *dot;
    step_fn *step;
} implementation;

static const implementation kernels[] = {
    { "scalar", scalar_dot, scalar_step },
    { "AVX2", avx2_dot, avx2_step },
    { "AVX-512F", avx512f_dot, avx512f_step }
};

enum { PATHS = sizeof kernels / sizeof kernels[0] };

static uint32_t draw(void)
{
    static uint32_t state = UINT32_C(0x61c88647);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static int32_t symmetric(int32_t limit)
{
    return (int32_t)(draw() % (uint32_t)(2 * limit + 1)) - limit;
}

/* Keep the original unpacked codes for an independent reference. */
static void sample(int index, group *g, int32_t q[GROUP])
{
    g->scale = 1 + (int32_t)(draw() % 4096);
    g->bias = symmetric(65536);
    g->threshold = (int32_t)(draw() % (LIMIT + 1));
    if (index < EXTREMES) {
        g->scale = 4096;
        g->bias = (index & 1) ? 65536 : -65536;
        g->threshold = (index & 2) ? LIMIT : 0;
    } else if (index < EXTREMES + BOUNDARIES) {
        const int32_t thresholds[] = { 0, 1, 257, 65535 };
        g->threshold = thresholds[index % 4];
        if (index == EXTREMES)
            g->scale = 1;
    }

    for (int i = 0; i < GROUP; ++i) {
        if (index < EXTREMES) {
            q[i] = (index & 1) ? 0 : 15;
            g->x[i] = (index & 2) ? -127 : 127;
            g->weight[i] = (index & 1) ? LIMIT : -LIMIT;
        } else if (index < EXTREMES + BOUNDARIES) {
            /* Every byte pattern, at and one unit either side of both kinks. */
            const int byte = index - EXTREMES;
            q[i] = (i % 2) ? byte / 16 : byte % 16;
            g->x[i] = symmetric(127);
            const int32_t kink = (i % 6 < 3) ? g->threshold : -g->threshold;
            g->weight[i] = g->scale * q[i] - g->bias + kink + (i % 3) - 1;
        } else {
            q[i] = (int32_t)(draw() % 16);
            g->x[i] = symmetric(127);
            g->weight[i] = symmetric(LIMIT);
        }
    }
    for (int i = 0; i < GROUP; i += 2)
        g->packed[i / 2] = (uint8_t)(q[i] + 16 * q[i + 1]);
}

typedef struct {
    int32_t dot, next, r[GROUP], e[GROUP];
} result;

/* The oracle accumulates in 64 bits and evaluates the zero point directly. */
static result reference(const group *g, const int32_t q[GROUP])
{
    result out;
    int64_t dot = 0, next = 0;
    for (int i = 0; i < GROUP; ++i) {
        const int64_t scaled = (int64_t)g->scale * q[i];
        const int64_t r = g->weight[i] - (scaled - g->bias);
        const int64_t excess = llabs(r) - g->threshold;
        const int64_t e = (r < 0 ? -1 : 1) * (excess > 0 ? excess : 0);
        dot += g->x[i] * (scaled - g->bias);
        next += scaled - g->weight[i] + e;
        out.r[i] = (int32_t)r;
        out.e[i] = (int32_t)e;
    }
    out.dot = (int32_t)dot;
    out.next = (int32_t)next;
    return out;
}

static int compare_bits(int32_t x, int32_t y)
{
    return __builtin_popcount((uint32_t)x ^ (uint32_t)y);
}

static int verify(void)
{
    int differences = 0;
    for (int n = 0; n < CASES; ++n) {
        group g;
        int32_t q[GROUP];
        sample(n, &g, q);
        const result expected = reference(&g, q);
        for (int k = 0; k < PATHS; ++k) {
            result actual;
            /* Poison every lane so omitted stores cannot pass on zero inputs. */
            memset(&actual, 0x7f, sizeof actual);
            actual.dot = kernels[k].dot(&g);
            actual.next = kernels[k].step(&g, actual.r, actual.e);
            int bits = compare_bits(actual.dot, expected.dot)
                     + compare_bits(actual.next, expected.next);
            for (int i = 0; i < GROUP; ++i) {
                bits += compare_bits(actual.r[i], expected.r[i]);
                bits += compare_bits(actual.e[i], expected.e[i]);
            }
            if (bits && differences == 0)
                fprintf(stderr, "%s mismatch in group %d (%d bits)\n",
                        kernels[k].name, n, bits);
            differences += bits;
        }
    }
    printf("%d groups, %d paths, %d bits checked, %d differing bits\n",
           CASES, PATHS, CASES * PATHS * (2 + 2 * GROUP) * 32, differences);
    return differences ? EXIT_FAILURE : EXIT_SUCCESS;
}

enum { TRIALS = 7, BATCH = 1024, REPEATS = 512 };
static group batch[BATCH];

static clock_t measure(const implementation *kernel, int step, uint64_t *checksum)
{
    uint64_t sum = 0;
    int32_t r[GROUP], e[GROUP];
    const clock_t start = clock();
    for (int round = 0; round < REPEATS; ++round) {
        if (step) {
            for (int i = 0; i < BATCH; ++i)
                sum += (uint32_t)kernel->step(&batch[i], r, e);
        } else {
            for (int i = 0; i < BATCH; ++i)
                sum += (uint32_t)kernel->dot(&batch[i]);
        }
    }
    const clock_t finish = clock();
    *checksum = sum;
    if (start == (clock_t)-1 || finish == (clock_t)-1 || finish <= start) {
        fputs("CPU clock unavailable or too coarse\n", stderr);
        exit(EXIT_FAILURE);
    }
    return finish - start;
}

static int by_duration(const void *a, const void *b)
{
    const clock_t x = *(const clock_t *)a, y = *(const clock_t *)b;
    return (x > y) - (x < y);
}

static int benchmark(void)
{
    for (int i = 0; i < BATCH; ++i) {
        int32_t q[GROUP];
        sample(EXTREMES + BOUNDARIES + i, &batch[i], q);
    }

    printf("Process CPU medians, %d trials, %d groups per trial\n",
           TRIALS, BATCH * REPEATS);
    for (int step = 0; step <= 1; ++step) {
        clock_t elapsed[PATHS][TRIALS];
        uint64_t expected = 0;
        for (int trial = 0; trial < TRIALS; ++trial) {
            for (int i = 0; i < PATHS; ++i) {
                const int k = (i + trial) % PATHS;
                uint64_t checksum;
                elapsed[k][trial] = measure(&kernels[k], step, &checksum);
                if (trial == 0 && i == 0)
                    expected = checksum;
                if (checksum != expected) {
                    fputs("benchmark checksum mismatch\n", stderr);
                    return EXIT_FAILURE;
                }
            }
        }
        for (int k = 0; k < PATHS; ++k) {
            qsort(elapsed[k], TRIALS, sizeof(clock_t), by_duration);
            const uint64_t ticks = (uint64_t)elapsed[k][TRIALS / 2];
            const uint64_t us = ticks * 1000000 / (uint64_t)CLOCKS_PER_SEC;
            const uint64_t ratio = (100 * (uint64_t)elapsed[0][TRIALS / 2] + ticks / 2) / ticks;
            printf("%s %-8s %8" PRIu64 " us  %" PRIu64 ".%02" PRIu64 "x\n",
                   step ? "step" : "dot ", kernels[k].name, us, ratio / 100, ratio % 100);
        }
    }
    return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification requires both AVX2 and AVX-512F\n", stderr);
        return EXIT_FAILURE;
    }
    if (argc == 1)
        return verify();
    if (argc == 2 && strcmp(argv[1], "--benchmark") == 0)
        return benchmark();
    return EXIT_FAILURE;
}
