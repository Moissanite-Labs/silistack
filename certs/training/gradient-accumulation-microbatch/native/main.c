#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { SERIES = 40, SIGN_CASE = 4 };
static Batch batch;
static Result expected, result;
static Engine engines[3];

static void require(int condition, const char *why)
{
    if (!condition) {
        fprintf(stderr, "FAIL native: %s\n", why);
        exit(EXIT_FAILURE);
    }
}

static uint32_t draw(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

static void shuffle(int *ids, int n, uint32_t *state)
{
    for (int i = n - 1; i > 0; --i) {
        int k = (int)(draw(state) % (uint32_t)(i + 1));
        int x = ids[i];
        ids[i] = ids[k];
        ids[k] = x;
    }
}

/* Series 0..7 all use the very same 16 tokens. Series 8 and 9 hit both
 * count bounds. The rest vary widths across and around the SIMD cutoffs. */
static void build(Batch *b, int m, int series)
{
    uint32_t layout = 17u + 59u * (unsigned)series + 937u * (unsigned)m;
    uint32_t data = series < 8 ? 271u : layout;
    b->m = m;
    b->width = series < 10 ? LANES :
               series < 26 ? series - 9 : LANES - (series - 26) % 8;
    b->total = 0;
    for (int a = 0; a < m; ++a) {
        int count;
        if (series < 4)
            count = 16 / m;
        else if (series < 8)
            count = (a == m - 1) ? 17 - m : 1;
        else if (series <= 9)
            count = series == 8 ? SLOTS : 1;
        else
            count = 1 + (int)(draw(&layout) % SLOTS);
        b->count[a] = count;
        b->total += count;
    }

    int order[MAX_N];
    for (int t = 0; t < b->total; ++t) {
        order[t] = t;
        for (int j = 0; j < DIM; ++j) {
            int64_t *x = b->x[t][j];
            x[0] = LIMIT;
            x[1] = 0;
            x[2] = t == 0 ? 3 : -1;
            x[3] = (t % 2) ? LIMIT : -LIMIT;
            x[4] = (j % 2) ? LIMIT : -LIMIT;
            for (int i = 5; i < LANES; ++i)
                x[i] = (int)(draw(&data) % (2 * LIMIT + 1)) - LIMIT;
        }
    }
    if (series != 0 && series != SIGN_CASE)
        shuffle(order, b->total, &layout);
    int next = 0;
    for (int a = 0; a < m; ++a) {
        for (int k = 0; k < SLOTS; ++k)
            b->index[a][k] = k < b->count[a] ? order[next++] : IGNORE;
        if (series != SIGN_CASE)
            shuffle(b->index[a], SLOTS, &layout);
    }
}

static const char *difference(const Result *x, const Result *y)
{
#define FIELD(f) if (memcmp(x->f, y->f, sizeof x->f)) return #f
    FIELD(sum);
    FIELD(weighted);
    FIELD(bias);
    FIELD(pairs);
    FIELD(dot);
    FIELD(reversed);
    FIELD(row);
    FIELD(rms);
    FIELD(group);
    FIELD(delta);
#undef FIELD
    return NULL;
}

static void check_engine(Engine e, int series)
{
    memset(&result, 0, sizeof result);
    e.run(&batch, &result, 0);
    const char *field = difference(&result, &expected);
    if (field) {
        fprintf(stderr, "FAIL %s M=%d series=%d field=%s\n", e.name, batch.m, series, field);
        exit(EXIT_FAILURE);
    }
}

static int bad_inputs(void)
{
    int caught = 0;
#define REJECT(field, bad) do {                                \
    build(&batch, 2, SIGN_CASE);                               \
    batch.field = (bad);                                       \
    require(!reference(&batch, &result), "accepted " #field);  \
    ++caught;                                                  \
} while (0)
    REJECT(m, MAX_M + 1);
    REJECT(total, 17);
    REJECT(width, LANES + 1);
    REJECT(count[0], 2);
    REJECT(index[0][0], IGNORE);
    REJECT(index[1][0], 0);
    REJECT(index[1][0], -1);
    REJECT(index[1][0], 16);
    REJECT(x[0][0][0], LIMIT + 1);
    REJECT(x[0][0][0], INT64_MIN);
#undef REJECT
    return caught;
}

static int inject(Engine e)
{
    int caught = 0;
    build(&batch, 2, SIGN_CASE);
    require(reference(&batch, &expected), "invalid mutation fixture");
    check_engine(e, SIGN_CASE);
    /* One-bit damage at both the first lane and the scalar tail. */
    for (int i = 0; i < LANES; i += LANES - 1) {
#define FLIP(field) do {                                                  \
    result.field ^= 1;                                                    \
    require(difference(&result, &expected) != NULL, "missed " #field);     \
    result.field ^= 1;                                                    \
    ++caught;                                                             \
} while (0)
        FLIP(sum[0][i]);
        FLIP(weighted[1][i]);
        FLIP(bias[2][i]);
        FLIP(pairs[3][i]);
        FLIP(dot[i]);
        FLIP(reversed[i]);
        FLIP(row[0][i]);
        FLIP(rms[1][i]);
        FLIP(group[2][0][i]);
        FLIP(group[3][1][i]);
        FLIP(delta[1][0][i]);
#undef FLIP
    }

    /* Stale certificates must fail even if a changed partition preserves
     * the full token sum, row variances and all active counts. */
    batch.index[0][0] = 1;
    batch.index[1][0] = 0;
    e.run(&batch, &result, 0);
    require(!memcmp(result.sum, expected.sum, sizeof result.sum) &&
            !memcmp(result.row, expected.row, sizeof result.row) &&
            !memcmp(result.rms, expected.rms, sizeof result.rms) &&
            !memcmp(result.group, expected.group, sizeof result.group) &&
            result.reversed[2] == 0 && result.bias[0][2] != expected.bias[0][2] &&
            result.delta[0][0][2] == expected.delta[0][0][2] &&
            result.delta[1][0][2] != expected.delta[1][0][2] &&
            difference(&result, &expected) != NULL, "missed changed partition");
    ++caught;

    batch.x[1][1][0] -= 1;
    e.run(&batch, &result, 0);
    require(result.sum[1][0] == expected.sum[1][0] - 1 &&
            result.row[1][0] != expected.row[1][0] &&
            result.rms[1][0] != expected.rms[1][0] &&
            result.group[1][0][0] != expected.group[1][0][0] &&
            result.group[1][1][0] == expected.group[1][1][0] &&
            difference(&result, &expected) != NULL, "missed changed token");
    return caught + 1;
}

static void verify(int paths)
{
    static Result anchor;
    int plans = 0, trials = 0, reversed = 0, row_tests = 0, differing = 0;
    for (int m = 1; m <= MAX_M; m *= 2) {
        for (int series = 0; series < SERIES; ++series) {
            build(&batch, m, series);
            require(reference(&batch, &expected), "invalid fixture");
            if (m == 1 && series == 0) {
                anchor = expected;
                require(anchor.rms[0][4] == DIM * LIMIT * LIMIT &&
                        anchor.group[0][0][4] == 4 * LIMIT * LIMIT &&
                        anchor.group[0][1][4] == 4 * LIMIT * LIMIT, "row moments");
            }
            if (series < 8) {
                require(!memcmp(anchor.sum, expected.sum, sizeof anchor.sum) &&
                        !memcmp(anchor.row, expected.row, sizeof anchor.row) &&
                        !memcmp(anchor.rms, expected.rms, sizeof anchor.rms) &&
                        !memcmp(anchor.group, expected.group, sizeof anchor.group),
                        "repartition changed global sum or row moments");
            }
            if (m == 2 && series == SIGN_CASE) {
                /* Each channel has means (3, -1) with lengths (1, 15). */
                require(expected.reversed[2] && expected.dot[2] == -96 * SCALE &&
                        expected.bias[0][2] == 56 * SCALE, "sign witness");
            }
            if (m == MAX_M && series == 8)
                require(expected.dot[0] > INT32_MAX, "missing wide product");

            for (int p = 0; p < paths; ++p)
                check_engine(engines[p], series);
            ++plans;
            trials += batch.width;
            row_tests += batch.total * batch.width;
            for (int i = 0; i < batch.width; ++i) {
                int changed = 0;
                reversed += (int)result.reversed[i];
                for (int a = 0; a < m; ++a)
                    for (int j = 0; j < DIM; ++j)
                        changed |= result.delta[a][j][i] != 0;
                if (m == 1 || i == 0 || i == 1 || i == 4)
                    require(!changed, "spurious column variance change");
                if (m > 1 && i == 2)
                    require(changed, "missed column variance change");
                differing += changed;
            }
        }
    }
    int caught = bad_inputs();
    for (int p = 0; p < paths; ++p)
        caught += inject(engines[p]);

    printf("PASS native paths=");
    for (int p = 0; p < paths; ++p)
        printf("%s%s", p ? "," : "", engines[p].name);
    printf(" dispatch=%s plans=%d trials=%d reversals=%d invariant_rows=%d"
           " rms_rows=%d group_variances=%d batch_variance_changes=%d"
           " differing_bits=0 mutations=%d\n",
           engines[paths - 1].name, plans, trials, reversed, row_tests, row_tests,
           row_tests * (DIM / 2), differing, caught);
}

static double seconds(void)
{
    struct timespec ts;
    require(clock_gettime(CLOCK_MONOTONIC, &ts) == 0, "clock failed");
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int compare_seconds(const void *p, const void *q)
{
    double x = *(const double *)p, y = *(const double *)q;
    return (x > y) - (x < y);
}

static void benchmark(int paths)
{
    enum { ROUNDS = 9, CALLS = 256, FIXTURE = 29 };
    double elapsed[3][ROUNDS];
    build(&batch, MAX_M, FIXTURE);
    require(reference(&batch, &expected), "invalid benchmark fixture");
    printf("bench M=%d N=%d lanes=%d rounds=%d calls=%d\n",
           batch.m, batch.total, batch.width, ROUNDS, CALLS);

    for (int round = 0; round < ROUNDS; ++round) {
        for (int step = 0; step < paths; ++step) {
            int p = (round + step) % paths;
            Kernel run = engines[p].run;
            check_engine(engines[p], FIXTURE);
            double start = seconds();
            for (int i = 0; i < CALLS; ++i)
                run(&batch, &result, 0);
            elapsed[p][round] = (seconds() - start) / CALLS;
            require(elapsed[p][round] > 0 && !difference(&result, &expected),
                    "benchmark failed");
        }
    }
    for (int p = 0; p < paths; ++p) {
        qsort(elapsed[p], ROUNDS, sizeof(double), compare_seconds);
        double median = elapsed[p][ROUNDS / 2];
        printf("bench %s median_us=%.3f speedup=%.3fx\n", engines[p].name,
               median * 1e6, elapsed[0][ROUNDS / 2] / median);
    }
}

int main(int argc, char **argv)
{
    if (argc > 2 || (argc == 2 && strcmp(argv[1], "--bench"))) {
        fputs("usage: verifier [--bench]\n", stderr);
        return EXIT_FAILURE;
    }
    int paths = available(engines);
    verify(paths);
    if (argc == 2)
        benchmark(paths);
    return EXIT_SUCCESS;
}
