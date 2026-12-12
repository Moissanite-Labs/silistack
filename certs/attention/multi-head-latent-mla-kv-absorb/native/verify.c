#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const char *name;
    Kernel *run;
} Backend;

static Batch batches[POSITIONS];
static Results expected[POSITIONS], actual;

static int detect(Backend *engines)
{
    int count = 0;
    engines[count++] = (Backend){"scalar", scalar};
#if X86_SIMD
    /* Runtime checks include operating-system support for the register state. */
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
        engines[count++] = (Backend){"avx2", avx2};
    if (__builtin_cpu_supports("avx512f"))
        engines[count++] = (Backend){"avx512f", avx512f};
#endif
    return count;
}

static int matches(const Results *got, const Results *want)
{
    return memcmp(got->field, want->field, sizeof(got->field)) == 0;
}

static void check(const Backend *backend, int batch)
{
    const Results *want = &expected[batch];
    if (matches(&actual, want))
        return;
    for (int f = 0; f < FIELDS; ++f) {
        for (int n = 0; n < ROWS; ++n) {
            if (actual.field[f][n] != want->field[f][n]) {
                fprintf(stderr, "%s query=%d field=%d lane=%d got=%" PRId64
                        " expected=%" PRId64 "\n", backend->name, batch, f, n,
                        actual.field[f][n], want->field[f][n]);
                exit(EXIT_FAILURE);
            }
        }
    }
    exit(EXIT_FAILURE);
}

/* Corrupt each field in a vector body and in the last lane. Then inject
   four independent input faults and recompute against the frozen oracle. */
static int mutations(const Backend *backend, int batch)
{
    const Results *want = &expected[batch];
    int killed = 0;
    for (int f = 0; f < FIELDS; ++f) {
        for (int end = 0; end < 2; ++end) {
            int n = end ? ROWS - 1 : 0;
            int64_t mask = end ? (INT64_C(1) << 48) : 1;
            actual.field[f][n] ^= mask;
            if (matches(&actual, want))
                goto missed;
            actual.field[f][n] ^= mask;
            ++killed;
        }
    }
    Batch *x = &batches[batch];
    int64_t *fault[] = {&x->latent[0][0], &x->delta.c[0], &x->a[0], &x->gqa_floor[0]};
    const enum Field affected[] = {ABSORBED, RELATIVE, NORM, GQA_LOW};
    for (size_t i = 0; i < sizeof(fault) / sizeof(*fault); ++i) {
        --*fault[i];
        backend->run(x, &actual);
        ++*fault[i];
        if (matches(&actual, want) ||
            actual.field[affected[i]][0] == want->field[affected[i]][0])
            goto missed;
        ++killed;
    }
    return killed;
missed:
    fprintf(stderr, "%s missed mutation %d in batch %d\n", backend->name, killed, batch);
    exit(EXIT_FAILURE);
}

static double now(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int order(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(const Backend *engines, int count)
{
    enum { ROUNDS = 9, REPEATS = 100 };
    double elapsed[3][ROUNDS];
    for (int round = 0; round < ROUNDS; ++round) {
        for (int j = 0; j < count; ++j) {
            int i = (round + j) % count;
            const Backend *backend = &engines[i];
            backend->run(&batches[0], &actual);
            double start = now();
            for (int rep = 0; rep < REPEATS; ++rep)
                for (int b = 0; b < POSITIONS; ++b)
                    backend->run(&batches[b], &actual);
            elapsed[i][round] = now() - start;
            check(backend, POSITIONS - 1);
        }
    }
    printf("bench rounds=%d lanes_per_round=%d\n", ROUNDS, REPEATS * POSITIONS * ROWS);
    for (int i = 0; i < count; ++i) {
        qsort(elapsed[i], ROUNDS, sizeof(double), order);
        double median = elapsed[i][ROUNDS / 2];
        printf("bench %s median_ns_per_lane=%.3f speedup=%.3fx\n",
               engines[i].name, median * 1e9 / (REPEATS * POSITIONS * ROWS),
               elapsed[0][ROUNDS / 2] / median);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench") != 0)) {
        fputs("usage: verify [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    Backend engines[3];
    int count = detect(engines);
    int commuting = 0;
    for (int b = 0; b < POSITIONS; ++b) {
        generate(&batches[b], b);
        reference(&batches[b], b, &expected[b]);
        for (int i = 0; i < ROWS; ++i)
            commuting += expected[b].field[NORM][i] == 0;
    }
    printf("native dispatch=%s lanes=%d fields=%d commuting=%d\n",
           engines[count - 1].name, POSITIONS * ROWS, FIELDS, commuting);
    for (int i = 0; i < count; ++i) {
        const Backend *backend = &engines[i];
        int killed = 0;
        for (int b = 0; b < POSITIONS; ++b) {
            memset(&actual, 0xa5, sizeof actual);
            backend->run(&batches[b], &actual);
            check(backend, b);
            killed += mutations(backend, b);
        }
        if (killed != POSITIONS * (2 * FIELDS + 4)) {
            fprintf(stderr, "%s incomplete mutation suite\n", backend->name);
            return EXIT_FAILURE;
        }
        printf("native %s differing_bits=0 mutations=%d/%d PASS\n",
               backend->name, killed, POSITIONS * (2 * FIELDS + 4));
    }
    if (argc == 2)
        bench(engines, count);
    return EXIT_SUCCESS;
}
