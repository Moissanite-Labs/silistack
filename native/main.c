#define _POSIX_C_SOURCE 200809L
#include "attention.h"

#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Reused across cases. Only the verifier and split-stage benchmarks
   materialize score matrices. */
static struct problem p;
static struct scores reference, trace;
static struct result want, got;
static const struct engine *engines[MAX_ENGINES];
static int count;

static void fail(const char *message)
{
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static void poison(void)
{
    memset(got.row, 0xa5, (size_t)p.n * sizeof(*got.row));
    for (int i = 0; i < p.n; ++i)
        for (int j = 0; j < p.n; ++j)
            trace.a[i][j] = INT64_MIN;
}

enum difference { OK, PAIRS, SKIPS, SCORE, MASK, MAXIMUM, MASS, NUMERATOR };

static enum difference compare(bool check_scores, bool check_state)
{
    if (got.pairs != want.pairs) return PAIRS;
    if (got.skipped != want.skipped) return SKIPS;
    for (int i = 0; i < p.n; ++i) {
        if (check_scores) {
            for (int j = 0; j < p.n; ++j)
                if (trace.a[i][j] != reference.a[i][j])
                    return p.causal && j > i ? MASK : SCORE;
        }
        if (check_state) {
            if (got.row[i].m != want.row[i].m) return MAXIMUM;
            if (got.row[i].z != want.row[i].z) return MASS;
            for (int h = 0; h < p.dv; ++h)
                if (got.row[i].u[h] != want.row[i].u[h]) return NUMERATOR;
        }
    }
    return OK;
}

static void verify(void)
{
    if (!dense(&p, &reference, &want)) fail("active score span exceeds 32");
    for (int k = 0; k < count; ++k) {
        poison();
        tiled(engines[k], &p, NULL, &trace, &got, false);
        const enum difference error = compare(true, true);
        if (error != OK) {
            fprintf(stderr, "%s mismatch %d at n=%d br=%d bc=%d causal=%d\n",
                    engines[k]->name, error, p.n, p.br, p.bc, p.causal);
            exit(EXIT_FAILURE);
        }
    }
}

/* The first coordinate forces a spread of exactly 32. Other coordinates
   give a large, signed row offset independent of the key index. */
static void fixture(int n, int d, int dv)
{
    p.n = n;
    p.d = d;
    p.dv = dv;
    for (int i = 0; i < n; ++i) {
        p.q[i][0] = i % 2 ? 1 : -1;
        p.k[i][0] = i == 0 ? -16 : i == 1 ? 16 : (i * 13 % 33) - 16;
        for (int h = 1; h < d; ++h) {
            p.q[i][h] = (i + h) % 2 ? MAX_X : -MAX_X;
            p.k[i][h] = h % 3 ? MAX_X - h : -MAX_X;
        }
        for (int h = 0; h < dv; ++h) {
            const int magnitude = MAX_V - (i * 1171 + h * 37) % (MAX_V + 1);
            p.v[i][h] = (i + h) % 2 ? magnitude : -magnitude;
        }
    }
}

static const struct engine *subject;
static int rejected;

static int64_t wrong_score(const int64_t *q, const int64_t *k, int d)
{
    return subject->dot(q, k, d) + 1;
}

static void wrong_weight(int64_t *u, const int64_t *v, int width, int power)
{
    subject->accumulate(u, v, width, power > 0 ? power - 1 : 0);
}

static void wrong_scale(int64_t *u, const int64_t *v, int width, int a, int b)
{
    subject->merge(u, v, width, b, a);
}

static void expect_rejection(enum difference reason)
{
    if (compare(true, true) != reason) fail("mutation not caught as expected");
    ++rejected;
}

static void mutations(const struct engine *e)
{
    fixture(13, 17, 9);
    p.br = 3;
    p.bc = 1;
    p.causal = 1;
    if (!dense(&p, &reference, &want)) fail("invalid mutation fixture");
    subject = e;
    struct engine faulty = *e;
    poison();
    faulty.dot = wrong_score;
    tiled(&faulty, &p, NULL, &trace, &got, false);
    expect_rejection(SCORE);
    faulty = *e;
    poison();
    faulty.accumulate = wrong_weight;
    tiled(&faulty, &p, NULL, &trace, &got, false);
    expect_rejection(NUMERATOR);
    faulty = *e;
    poison();
    faulty.merge = wrong_scale;
    tiled(&faulty, &p, NULL, &trace, &got, false);
    expect_rejection(NUMERATOR);

    poison();
    tiled(e, &p, NULL, &trace, &got, false);
    if (compare(true, true) != OK) fail("invalid mutation baseline");
    --got.pairs;
    expect_rejection(PAIRS);
    ++got.pairs;
    --got.skipped;
    expect_rejection(SKIPS);
    ++got.skipped;
    trace.a[0][1] = 0;
    expect_rejection(MASK);
    trace.a[0][1] = INT64_MIN;
    trace.a[12][12] ^= INT64_C(1) << 40;
    expect_rejection(SCORE);
    trace.a[12][12] ^= INT64_C(1) << 40;
    ++got.row[12].m;
    expect_rejection(MAXIMUM);
    --got.row[12].m;
    got.row[12].z ^= 1;
    expect_rejection(MASS);
    got.row[12].z ^= 1;
    got.row[12].u[8] ^= INT64_C(1) << 48;
    expect_rejection(NUMERATOR);
}

static void check(void)
{
    const int shapes[][3] = {
        {1, 1, 1}, {5, 3, 3}, {9, 4, 7}, {11, 8, 8},
        {13, 13, 17}, {17, 33, 32}, {19, 256, 256}
    };
    const int heights[] = {1, 4, 23};
    int cases = 0, pairs = 0, skipped = 0;
    for (size_t j = 0; j < sizeof(shapes) / sizeof(*shapes); ++j) {
        fixture(shapes[j][0], shapes[j][1], shapes[j][2]);
        for (p.causal = 0; p.causal < 2; ++p.causal) {
            for (size_t h = 0; h < sizeof(heights) / sizeof(*heights); ++h) {
                p.br = heights[h];
                for (p.bc = 1; p.bc <= p.n + 1; ++p.bc) {
                    verify();
                    ++cases;
                    pairs += got.pairs;
                    skipped += got.skipped;
                }
            }
        }
    }

    /* Attain the maximum possible magnitude of a weighted sum. */
    fixture(MAX_N, 1, 8);
    p.br = MAX_N;
    p.bc = MAX_N - 1;
    p.causal = 0;
    for (int j = 0; j < p.n; ++j) {
        p.k[j][0] = 0;
        p.v[j][0] = MAX_V;
        p.v[j][1] = -MAX_V;
    }
    verify();
    if (got.row[0].u[0] != (INT64_C(1) << 57) ||
        got.row[0].u[1] != -(INT64_C(1) << 57)) fail("bound check failed");
    ++cases;
    pairs += got.pairs;
    for (int k = 0; k < count; ++k) mutations(engines[k]);
    printf("native cases=%d pairs=%d skipped=%d engines=", cases, pairs, skipped);
    for (int k = 0; k < count; ++k)
        printf("%s%s", k ? "," : "", engines[k]->name);
    if (rejected != count * 10) fail("missing mutations");
    printf(" differing_bits=0 mutations=%d/%d\n", rejected, count * 10);
}

/* Bounded token parser. Reject overlong input before any integer conversion
   could overflow. INT_MIN is outside every valid field's domain. */
static int number(int lo, int hi)
{
    int c;
    do {
        c = getchar();
    } while (isspace(c));
    if (c == EOF && !ferror(stdin)) return INT_MIN;
    const bool negative = c == '-';
    if (negative || c == '+') c = getchar();
    if (!isdigit(c)) fail("invalid input token");
    int value = 0;
    for (int digits = 0; isdigit(c); ++digits) {
        if (digits >= 8) fail("overlong input token");
        value = 10 * value + (c - '0');
        c = getchar();
    }
    if (ferror(stdin) || (c != EOF && !isspace(c))) fail("invalid input");
    if (negative) value = -value;
    if (value < lo || value > hi) fail("input outside bounds");
    return value;
}

static int required(int lo, int hi)
{
    const int value = number(lo, hi);
    if (value == INT_MIN) fail("truncated input");
    return value;
}

static void stream(void)
{
    bool any = false;
    while ((p.n = number(1, MAX_N)) != INT_MIN) {
        p.d = required(1, MAX_D);
        p.dv = required(1, MAX_D);
        p.br = required(1, MAX_N);
        p.bc = required(1, MAX_N);
        p.causal = required(0, 1);
        for (int i = 0; i < p.n; ++i)
            for (int h = 0; h < p.d; ++h)
                p.q[i][h] = required(-MAX_X, MAX_X);
        for (int i = 0; i < p.n; ++i)
            for (int h = 0; h < p.d; ++h)
                p.k[i][h] = required(-MAX_X, MAX_X);
        for (int i = 0; i < p.n; ++i)
            for (int h = 0; h < p.dv; ++h)
                p.v[i][h] = required(-MAX_V, MAX_V);
        verify();
        for (int i = 0; i < p.n; ++i) {
            const struct state *r = &got.row[i];
            printf("%" PRId64 " %" PRId64, r->m, r->z);
            for (int h = 0; h < p.dv; ++h)
                printf(" %" PRId64, r->u[h]);
            for (int j = 0; j < (p.causal ? i + 1 : p.n); ++j)
                printf(" %" PRId64, trace.a[i][j]);
            putchar('\n');
        }
        any = true;
    }
    if (!any) fail("empty input");
}

static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) fail("clock failed");
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static int compare_times(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void bench(void)
{
    enum { ROUNDS = 9, REPEATS = 3 };
    const char *stages[] = { "score", "state", "fused" };
    fixture(256, 128, 128);
    p.br = 16;
    p.bc = 32;
    p.causal = 1;
    verify();
    printf("bench causal n=%d d=%d dv=%d br=%d bc=%d rounds=%d repeats=%d\n",
           p.n, p.d, p.dv, p.br, p.bc, ROUNDS, REPEATS);
    for (int phase = 0; phase < 3; ++phase) {
        double times[MAX_ENGINES][ROUNDS];
        for (int round = 0; round < ROUNDS; ++round) {
            for (int pos = 0; pos < count; ++pos) {
                const int k = (pos + round) % count;
                poison();
                const double start = now();
                for (int repeat = 0; repeat < REPEATS; ++repeat)
                    tiled(engines[k], &p, phase == 1 ? &reference : NULL,
                          phase == 0 ? &trace : NULL, &got, phase == 0);
                const double elapsed = now() - start;
                if (elapsed <= 0) fail("invalid timing");
                times[k][round] = elapsed * 1000 / REPEATS;
                if (compare(phase == 0, phase != 0) != OK)
                    fail("benchmark mismatch");
            }
        }
        for (int k = 0; k < count; ++k) {
            qsort(times[k], ROUNDS, sizeof(double), compare_times);
            const double ms = times[k][ROUNDS / 2];
            printf("%s %s %.3f ms %.2fx\n", stages[phase], engines[k]->name,
                   ms, times[0][ROUNDS / 2] / ms);
        }
    }
}

int main(int argc, char **argv)
{
    count = available(engines);
    if (argc == 2 && strcmp(argv[1], "--check") == 0) check();
    else if (argc == 2 && strcmp(argv[1], "--bench") == 0) bench();
    else if (argc == 2 && strcmp(argv[1], "--stream") == 0) stream();
    else fail("expected --check, --bench or --stream");
    if (fflush(stdout) || ferror(stdout)) fail("output error");
    return EXIT_SUCCESS;
}
