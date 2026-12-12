#define _POSIX_C_SOURCE 200809L
#include "kernels.h"

#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void require(int ok, const char *message)
{
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", message);
        exit(EXIT_FAILURE);
    }
}

static int64_t triangle(int64_t n)
{
    return n % 2 ? n * ((n + 1) / 2) : (n / 2) * (n + 1);
}

/*
 * Compare absolute-position scores, a quotient threshold, clipped row bounds
 * and a minimum hop count. Split edge counts into ramp and plateau lengths.
 * Unwritten lanes retain poison so overlong stores are detectable.
 */
static void reference(const struct batch *b, struct result *r, size_t n)
{
    memset(r, 0xa5, sizeof *r);
    for (size_t k = 0; k < n; ++k) {
        int64_t i = b->i[k], j = b->j[k], d = i - j, m = b->slope[k];
        int64_t s = b->length[k], w = b->width[k], margin = b->score[k] - b->local[k];
        int64_t left = i + 1 > w ? i + 1 - w : 0;
        r->v[BIASED][k] = j > i ? INT64_MIN : b->score[k] - m * i + m * j;
        r->v[LOST][k] = j <= i && (margin < 0 || (m && d > margin / m));
        r->v[ACTIVE][k] = left <= j && j <= i;
        r->v[REACHED][k] = j == i ||
            (j < i && w > 1 && 1 + (d - 1) / (w - 1) <= b->layers[k]);
        r->v[FULL][k] = triangle(s);
        r->v[EDGES][k] = triangle(w) + (s - w) * w;
        r->v[SAVED][k] = r->v[FULL][k] - r->v[EDGES][k];
    }
}

static int matches(const struct result *a, const struct result *b)
{
    return memcmp(a->v, b->v, sizeof a->v) == 0;
}

static void compare(const struct engine *e, const struct result *actual,
                    const struct result *expected)
{
    if (matches(actual, expected))
        return;
    for (size_t f = 0; f < FIELDS; ++f) {
        for (size_t k = 0; k < CAP; ++k) {
            if (actual->v[f][k] != expected->v[f][k]) {
                fprintf(stderr, "FAIL %s field=%zu lane=%zu got=%" PRId64
                        " expected=%" PRId64 "\n", e->name, f, k,
                        actual->v[f][k], expected->v[f][k]);
                exit(EXIT_FAILURE);
            }
        }
    }
    require(0, "output bytes differ");
}

static void run(const struct engine *e, const struct batch *b, struct result *r, size_t n)
{
    memset(r, 0xa5, sizeof *r);
    e->score(b, r, n);
    e->window(b, r, n);
    e->edges(b, r, n);
}

struct suite {
    const struct engine *list[MAX_ENGINES];
    size_t count;
    uint64_t lanes, matrices;
};

static void check_batch(struct suite *suite, const struct batch *b, size_t n,
                        int64_t *totals)
{
    struct result expected, actual;
    require(valid(b, n), "out-of-range batch");
    reference(b, &expected, n);
    for (size_t z = 0; z < suite->count; ++z) {
        const struct engine *e = suite->list[z];
        if (z + 1 == suite->count) {
            memset(&actual, 0xa5, sizeof actual);
            require(evaluate(b, &actual, n) == e, "runtime dispatch");
        } else {
            run(e, b, &actual, n);
        }
        compare(e, &actual, &expected);
        if (totals) {
            for (size_t k = 0; k < n; ++k)
                totals[z] += actual.v[ACTIVE][k];
            require(actual.v[FULL][0] - actual.v[EDGES][0] == actual.v[SAVED][0],
                    "edge conservation");
        }
    }
    suite->lanes += n;
}

/* Traverse every ordered pair, including the entire future triangle. */
static void matrices(struct suite *suite)
{
    struct batch b;
    for (int64_t s = 1; s <= 48; ++s) {
        for (int64_t w = 1; w <= s; ++w) {
            int64_t totals[MAX_ENGINES] = {0};
            size_t n = 0;
            for (int64_t i = 0; i < s; ++i) {
                for (int64_t j = 0; j < s; ++j) {
                    b.i[n] = i;
                    b.j[n] = j;
                    b.length[n] = s;
                    b.width[n] = w;
                    b.layers[n] = (3 * i + j + s) % 9;
                    b.slope[n] = 128 >> ((i + j) % 8);
                    b.local[n] = 5 * j - 2 * i;
                    b.score[n] = b.local[n] + 61 * w - 7;
                    if (++n == CAP) {
                        check_batch(suite, &b, n, totals);
                        n = 0;
                    }
                }
            }
            if (n)
                check_batch(suite, &b, n, totals);
            for (size_t z = 0; z < suite->count; ++z)
                require(totals[z] == triangle(s) - triangle(s - w), "mask sum");
            ++suite->matrices;
        }
    }
}

/* Include d* - 1, d*, d* + 1 at scale 256 for each of the eight slopes.
 * Exercise both signed extremes of the distance and products wider than 32 bits. */
static void boundaries(struct batch *b)
{
    for (int64_t k = 0; k < CAP; ++k) {
        int64_t t = k % 16;
        b->length[k] = INT32_MAX;
        b->width[k] = k * k + 1;
        b->layers[k] = k % 9;
        b->i[k] = INT32_MAX - 1;
        b->j[k] = 0;
        b->local[k] = -k;
        b->score[k] = -SCORE_LIMIT;
        b->slope[k] = INT32_MAX;
        if (t < 8) {
            b->slope[k] = 128 >> t;
            b->score[k] = b->local[k] + (INT64_C(1) << 25);
            b->j[k] = k + 19;
            b->i[k] = b->j[k] + (INT64_C(1) << (18 + t)) + (k / 16) % 3 - 1;
        } else if (t == 9) {
            b->score[k] = SCORE_LIMIT;
            b->j[k] = INT32_MAX - 1;
            b->i[k] = 0;
        } else if (t == 10) {
            b->score[k] = b->local[k] = SCORE_LIMIT;
            b->j[k] = b->i[k];
            b->layers[k] = 0;
        } else if (t == 11) {
            b->width[k] = INT32_MAX;
            b->layers[k] = INT32_MAX;
            b->local[k] = -SCORE_LIMIT;
        } else if (t == 12) {
            b->i[k] = k;
            b->j[k] = k + 1;
        } else if (t == 13) {
            b->width[k] = 1;
            b->i[k] = 1;
            b->layers[k] = INT32_MAX;
        } else if (t == 14) {
            b->width[k] = INT32_MAX;
            b->layers[k] = 1;
        } else if (t == 15) {
            b->slope[k] = 0;
            b->score[k] = SCORE_LIMIT;
            b->local[k] = -SCORE_LIMIT;
        }
    }
}

static size_t mutations(const struct suite *suite, struct batch *b)
{
    enum { N = 13 };  /* lane 7 is vectorized and lane 12 is in the scalar tail */
    struct result expected, actual;
    size_t rejected = 0;
    reference(b, &expected, N);
    for (size_t z = 0; z < suite->count; ++z) {
        run(suite->list[z], b, &actual, N);
        compare(suite->list[z], &actual, &expected);
        for (size_t f = 0; f < FIELDS; ++f) {
            for (size_t k = 7; k < N; k += 5) {
                unsigned char *bytes = (unsigned char *)&actual.v[f][k];
                for (size_t bit = 0; bit < 64; ++bit) {
                    unsigned char mask = (unsigned char)(1u << (bit % CHAR_BIT));
                    bytes[bit / CHAR_BIT] ^= mask;
                    require(!matches(&actual, &expected), "undetected bit flip");
                    bytes[bit / CHAR_BIT] ^= mask;
                    ++rejected;
                }
            }
        }
        compare(suite->list[z], &actual, &expected);
    }

    const int64_t too_large = (int64_t)INT32_MAX + 1;
    struct fault { int64_t *array; int64_t bad; };
    const struct fault faults[] = {
        {b->width, 0}, {b->width, too_large}, {b->length, 0}, {b->length, too_large},
        {b->i, -1}, {b->i, INT32_MAX}, {b->j, -1}, {b->j, INT32_MAX},
        {b->layers, -1}, {b->layers, too_large}, {b->slope, -1}, {b->slope, too_large},
        {b->score, SCORE_LIMIT + 1}, {b->score, -SCORE_LIMIT - 1},
        {b->local, SCORE_LIMIT + 1}, {b->local, -SCORE_LIMIT - 1}
    };
    for (size_t k = 0; k < sizeof faults / sizeof faults[0]; ++k) {
        int64_t *lane = &faults[k].array[N - 1], saved = *lane;
        *lane = faults[k].bad;
        require(!evaluate(b, &actual, N), "accepted invalid input");
        *lane = saved;
        ++rejected;
    }
    require(valid(b, N) && !evaluate(b, &actual, CAP + 1), "batch capacity");
    compare(suite->list[suite->count - 1], &actual, &expected);
    return rejected + 1;
}

static uint64_t nanoseconds(void)
{
    struct timespec t;
    require(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "clock error");
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static int order(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void bench(const struct suite *suite, const struct batch *b)
{
    enum { SAMPLES = 9, REPS = 8192 };
    const char *names[] = {"score+crossover", "mask+cone", "edges"};
    struct result expected, result;
    require(valid(b, CAP), "benchmark input");
    reference(b, &expected, CAP);
    printf("bench lanes=%d reps=%d samples=%d statistic=median\n", CAP, REPS, SAMPLES);
    for (size_t group = 0; group < 3; ++group) {
        uint64_t times[MAX_ENGINES][SAMPLES];
        for (size_t sample = 0; sample < SAMPLES; ++sample) {
            /* Rotate engine order. Check all output bits outside the timed loop. */
            for (size_t slot = 0; slot < suite->count; ++slot) {
                size_t z = (slot + sample) % suite->count;
                const struct engine *e = suite->list[z];
                kernel kernels[] = {e->score, e->window, e->edges};
                kernel fn = kernels[group];
                run(e, b, &result, CAP);
                compare(e, &result, &expected);
                uint64_t start = nanoseconds();
                for (size_t rep = 0; rep < REPS; ++rep)
                    fn(b, &result, CAP);
                times[z][sample] = nanoseconds() - start;
                require(times[z][sample] > 0, "insufficient clock resolution");
                compare(e, &result, &expected);
            }
        }
        for (size_t z = 0; z < suite->count; ++z) {
            qsort(times[z], SAMPLES, sizeof times[z][0], order);
            double ns = (double)times[z][SAMPLES / 2];
            printf("%-16s %-7s %.4f ns/lane %.3fx\n", names[group], suite->list[z]->name,
                   ns / (CAP * REPS), (double)times[0][SAMPLES / 2] / ns);
        }
    }
}

int main(int argc, char **argv)
{
    struct suite suite = {0};
    _Alignas(64) struct batch b;
    suite.count = engines(suite.list);
    boundaries(&b);
    if (argc == 2 && !strcmp(argv[1], "--bench")) {
        bench(&suite, &b);
        return EXIT_SUCCESS;
    }
    if (argc != 1) {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    matrices(&suite);
    for (size_t n = 0; n <= CAP; ++n)
        check_batch(&suite, &b, n, NULL);
    size_t rejected = mutations(&suite, &b);
    printf("native PASS engines=");
    for (size_t z = 0; z < suite.count; ++z)
        printf("%s%s", z ? "," : "", suite.list[z]->name);
    printf(" dispatch=%s matrices=%" PRIu64 " lanes/engine=%" PRIu64
           " fields=%d differing_bits=0 mutations_rejected=%zu\n",
           suite.list[suite.count - 1]->name, suite.matrices, suite.lanes, FIELDS, rejected);
    return EXIT_SUCCESS;
}
