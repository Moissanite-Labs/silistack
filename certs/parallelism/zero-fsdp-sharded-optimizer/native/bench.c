#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { TRIALS = 7, REPEATS = 512 };

static int ascending(const void *left, const void *right)
{
    clock_t a = *(const clock_t *)left, b = *(const clock_t *)right;
    return (a > b) - (a < b);
}

static volatile uint64_t sink;

static clock_t trial(kernel *run, const struct inputs *cases)
{
    struct outputs result;
    clock_t start = clock();
    for (int pass = 0; pass < REPEATS; ++pass) {
        for (size_t block = 0; block < BLOCKS; ++block) {
            run(&cases[block], &result, used(block), NO_FAULT);
            sink ^= result.col[pass % OUTPUTS][0];
        }
    }
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start)
        return 0;
    return end - start;
}

int benchmark(const struct backend *list, size_t count, const struct inputs *cases)
{
    clock_t ticks[3][TRIALS];
    for (size_t i = 0; i < TRIALS; ++i) {
        for (size_t j = 0; j < count; ++j) {
            size_t path = (i + j) % count;
            ticks[path][i] = trial(list[path].run, cases);
            if (!ticks[path][i]) {
                fputs("CPU clock unavailable or insufficient resolution\n", stderr);
                return 0;
            }
        }
    }
    printf("Process CPU median of %d trials, %d rows/trial\n", TRIALS, REPEATS * ROWS);
    for (size_t path = 0; path < count; ++path) {
        qsort(ticks[path], TRIALS, sizeof(clock_t), ascending);
        uint64_t base = (uint64_t)ticks[0][TRIALS / 2];
        uint64_t elapsed = (uint64_t)ticks[path][TRIALS / 2];
        uint64_t us = (elapsed * 1000000 + CLOCKS_PER_SEC / 2) / CLOCKS_PER_SEC;
        uint64_t ratio = (base * 1000 + elapsed / 2) / elapsed;
        printf("%s %" PRIu64 " us, %" PRIu64 ".%03" PRIu64 "x scalar\n",
               list[path].name, us, ratio / 1000, ratio % 1000);
    }
    return 1;
}
