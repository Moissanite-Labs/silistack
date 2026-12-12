#include "test.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROWS = 64, REPEATS = 256, TRIALS = 7 };
static int32_t input[ROWS][MAX_N], image[ROWS][MAX_N];

static int shift(size_t row)
{
    return row % 4 == RMS ? 0 : (int)row - 24;
}

static uint64_t sweep(kernel *k, size_t repeats)
{
    struct evidence out;
    uint64_t checksum = 0;
    for (size_t i = 0; i < repeats; ++i)
        for (size_t j = 0; j < ROWS; ++j) {
            if (!k((enum family)(j % 4), MAX_N, 3, shift(j), input[j], image[j], &out))
                return 0;
            checksum += (uint64_t)(out.input.corrected + out.image.energy +
                                   out.residual[1][(j + i) % MAX_N]);
        }
    return checksum;
}

static uint64_t median(uint64_t t[TRIALS])
{
    for (size_t i = 1; i < TRIALS; ++i)
        for (size_t j = i; j && t[j - 1] > t[j]; --j) {
            const uint64_t tmp = t[j];
            t[j] = t[j - 1];
            t[j - 1] = tmp;
        }
    return t[TRIALS / 2];
}

int benchmark(void)
{
    uint64_t ticks[PATHS][TRIALS], reference = 0;
    for (size_t j = 0; j < ROWS; ++j)
        for (size_t i = 0; i < MAX_N; ++i) {
            input[j][i] = (int32_t)((i * 997 + j * 673) % 12001) - 6000;
            image[j][i] = 3 * input[j][i] + shift(j);
        }

    for (size_t p = 0; p < PATHS; ++p)
        if (!sweep(paths[p], 1))
            return EXIT_FAILURE;
    for (size_t t = 0; t < TRIALS; ++t)
        for (size_t pos = 0; pos < PATHS; ++pos) {
            const size_t p = (t + pos) % PATHS;
            const clock_t start = clock();
            const uint64_t result = sweep(paths[p], REPEATS);
            const clock_t end = clock();
            if (!t && !pos)
                reference = result;
            if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start ||
                !result || result != reference) {
                fputs("Invalid CPU time or benchmark checksum.\n", stderr);
                return EXIT_FAILURE;
            }
            ticks[p][t] = (uint64_t)(end - start);
        }
    printf("CPU time, %d trials per path, %d blocks x %d elements, checksum=%" PRIu64 "\n",
           TRIALS, ROWS * REPEATS, MAX_N, reference);
    const uint64_t baseline = median(ticks[0]);
    for (size_t p = 0; p < PATHS; ++p) {
        const uint64_t mid = median(ticks[p]);
        const uint64_t us = mid * UINT64_C(1000000) / CLOCKS_PER_SEC;
        const uint64_t speed = (baseline * 1000 + mid / 2) / mid;
        printf("%-8s median_us=%" PRIu64 " speedup=%" PRIu64 ".%03" PRIu64 "x\n",
               names[p], us, speed / 1000, speed % 1000);
    }
    return EXIT_SUCCESS;
}
