#include "kernels.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Single-threaded kernel throughput. Keep preflight and checks outside timing. */
enum { N = 16384, G = 64, UNIT = 1000, EPS = 200, REPS = 512, SAMPLES = 9 };
static int64_t rewards[N], ratio[N], adv[N], values[N], mask[N];
static int64_t reference[N], reference_mask[N];

static uint32_t next_word(void)
{
    static uint32_t state = 1;
    state = (uint32_t)(1664525ULL * state + 1013904223ULL);
    return state;
}

static void die(const char *message)
{
    fprintf(stderr, "benchmark failed (%s)\n", message);
    exit(EXIT_FAILURE);
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void run(const Kernel *k, int ppo, int reps)
{
    if (ppo) {
        for (int i = 0; i < reps; ++i)
            k->ppo(ratio, adv, values, mask, N, UNIT, EPS);
    } else {
        for (int i = 0; i < reps; ++i)
            k->center(rewards, values, N / G, G);
    }
}

static void measure(const Kernel *kernels, size_t count, int ppo)
{
    double times[3][SAMPLES];
    run(&kernels[0], ppo, 1);
    memcpy(reference, values, sizeof values);
    if (ppo)
        memcpy(reference_mask, mask, sizeof mask);

    for (size_t round = 0; round < SAMPLES; ++round) {
        for (size_t j = 0; j < count; ++j) {
            size_t i = (j + round) % count;
            run(&kernels[i], ppo, 8);
            clock_t start = clock();
            run(&kernels[i], ppo, REPS);
            clock_t end = clock();
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start)
                die("CPU timer unavailable or too coarse");
            times[i][round] = (double)(end - start) * 1e9 / CLOCKS_PER_SEC / REPS / N;
            if (memcmp(reference, values, sizeof values) ||
                (ppo && memcmp(reference_mask, mask, sizeof mask)))
                die(kernels[i].name);
        }
    }
    for (size_t i = 0; i < count; ++i) {
        qsort(times[i], SAMPLES, sizeof(double), compare);
        double median = times[i][SAMPLES / 2];
        printf("bench %s %-8s %.3f ns/lane %.2fx scalar\n",
               ppo ? "ppo   " : "center", kernels[i].name, median,
               times[0][SAMPLES / 2] / median);
    }
}

int main(void)
{
    Kernel kernels[3];
    size_t count = available_kernels(kernels);
    for (size_t i = 0; i < N; ++i) {
        rewards[i] = (int64_t)next_word() + INT32_MIN;
        ratio[i] = 1 + next_word() % (2 * UNIT);
        adv[i] = (int64_t)next_word() + INT32_MIN;
    }
    if (!count || count > 3 || !valid_center(rewards, N / G, G) ||
        !valid_ppo(ratio, adv, N, UNIT, EPS))
        die("preflight");
    printf("median CPU time, %d samples of %d batches, %d lanes, G=%d\n",
           SAMPLES, REPS, N, G);
    measure(kernels, count, 0);
    measure(kernels, count, 1);
    return EXIT_SUCCESS;
}
