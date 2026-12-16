/* Single-thread CPU time. Interleave implementations to limit order effects. */
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { ROWS = 8, COLS = 4096, N = ROWS * COLS, K = 32, ROUNDS = 7, PASSES = 128 };
enum task { FILTER, BEAM, TASKS };
static int64_t mass[N], z[N], repeat[N], base[ROWS], tokens[N];

struct result {
    int64_t keep[N], prefix[N], penalty[N], masked[N], scores[N];
    size_t counts[ROWS], indices[K];
};
static struct result control, measured[3];

static void prepare(void)
{
    uint32_t state = 421;
    for (size_t i = 0; i < N; ++i) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        mass[i] = (int64_t)(COLS - i % COLS);
        z[i] = (int64_t)state - INT64_C(2147483648);
        repeat[i] = (state >> 15) & 1;
        tokens[i] = -(int64_t)(state >> 8);
    }
    for (size_t b = 0; b < ROWS; ++b)
        base[b] = -(int64_t)(b * 11);
}

static void run(const struct engine *e, enum task task, struct result *out)
{
    if (task == FILTER) {
        e->penalty(z, repeat, 2, out->penalty, N);
        for (size_t b = 0; b < ROWS; ++b) {
            size_t offset = b * COLS;
            e->min_p(mass + offset, 1, 4, out->keep + offset, COLS);
            int64_t target = (INT64_C(9) * COLS * (COLS + 1) + 19) / 20;
            out->counts[b] = e->scan(mass + offset, target, out->prefix + offset, COLS);
        }
        e->mask(out->penalty, out->keep, out->masked, N);
    } else {
        e->expand(base, tokens, out->scores, ROWS, COLS);
        e->topk(out->scores, out->indices, N, K);
    }
}

static double sample(const struct engine *e, enum task task, struct result *out)
{
    clock_t start = clock();
    for (int r = 0; r < PASSES; ++r)
        run(e, task, out);
    clock_t end = clock();
    if (start == (clock_t)-1 || end == (clock_t)-1 || end <= start) {
        fputs("insufficient clock resolution\n", stderr);
        exit(EXIT_FAILURE);
    }
    if (memcmp(out, &control, sizeof control)) {
        fputs("benchmark output mismatch\n", stderr);
        exit(EXIT_FAILURE);
    }
    return 1e9 * (double)(end - start) / (CLOCKS_PER_SEC * (double)PASSES * N);
}

static int ascending(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void)
{
    const struct engine *impl[3];
    size_t count = 0;
    const enum backend choices[] = {SCALAR, AVX2, AVX512F};
    for (size_t i = 0; i < 3; ++i) {
        const struct engine *e = get_engine(choices[i]);
        if (e)
            impl[count++] = e;
    }
    if (!count || impl[0] != get_engine(SCALAR))
        return EXIT_FAILURE;

    prepare();
    for (int task = 0; task < TASKS; ++task) {
        run(impl[0], task, &control);
        for (size_t i = 0; i < count; ++i)
            run(impl[i], task, &measured[i]);
    }

    printf("benchmark rows=%d cols=%d k=%d rounds=%d passes=%d\n",
           ROWS, COLS, K, ROUNDS, PASSES);
    for (int task = 0; task < TASKS; ++task) {
        double times[3][ROUNDS];
        for (size_t r = 0; r < ROUNDS; ++r)
            for (size_t slot = 0; slot < count; ++slot) {
                size_t i = (r + slot) % count;
                times[i][r] = sample(impl[i], task, &measured[i]);
            }
        for (size_t i = 0; i < count; ++i) {
            qsort(times[i], ROUNDS, sizeof(double), ascending);
            double median = times[i][ROUNDS / 2];
            printf("%-6s %-8s %7.3f ns/lane  speedup=%.3fx\n",
                   task == FILTER ? "filter" : "beam", impl[i]->name, median,
                   times[0][ROUNDS / 2] / median);
        }
    }
    return EXIT_SUCCESS;
}
