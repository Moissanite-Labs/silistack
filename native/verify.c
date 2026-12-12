#include "fixture.h"

#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static void require(bool ok, const char *what)
{
    if (!ok) {
        fprintf(stderr, "failed native check: %s\n", what);
        exit(EXIT_FAILURE);
    }
}

/* Decode an adjacent magnitude in units of one quarter of the center's
   spacing. The exponent differs by at most one. 0x7f80 supplies the
   virtual next value 2^128 for the overflow midpoint. */
static int position(int a, int base)
{
    int scale = a < 128 ? 1 : a / 128;
    int significand = a < 128 ? a : 128 + a % 128;
    return significand * (1 << (2 + scale - base));
}

/* Compare distances on the number line. No branch for powers of two. */
static uint16_t nearest(uint16_t u, int d)
{
    int a = u % 32768;
    int base = a < 128 ? 1 : a / 128;
    int point = position(a, base) + (u >= 32768 ? d : -d);
    int lo = abs(point - position(a - 1, base));
    int hi = abs(point - position(a + 1, base));
    int other = lo < hi ? lo : hi;
    return abs(d) < other || (abs(d) == other && a % 2 == 0);
}

static void reference(const Batch *x, Result *ref, size_t n)
{
    memset(ref, 0xa5, sizeof *ref);
    ref->norm2 = 0;
    for (size_t i = 0; i < n; ++i) {
        int64_t square = x->g[i] * x->g[i];
        ref->norm2 += square;
        ref->m[i] = 4 * x->m[i] + (x->g[i] - x->m[i]);
        ref->v[i] = 8 * x->v[i] + (square - x->v[i]);
        int64_t excess = ref->v[i] - 8 * x->h[i];
        ref->h[i] = ref->v[i] - (excess < 0 ? excess : 0);
        ref->w[i] = 32 * x->w[i] - (x->w[i] + 4 * x->p[i]);
        ref->stuck[i] = nearest(x->u[i], x->d[i]);
    }
    for (size_t i = 0; i < n; ++i)
        ref->clip[i] = ref->norm2 - x->tau[i] * x->tau[i] > 0;
}

/* Include the untouched suffix in each check to detect tail overwrites. */
static bool equal(const Result *a, const Result *b)
{
    return a->norm2 == b->norm2 &&
           !memcmp(a->m, b->m, sizeof a->m) &&
           !memcmp(a->v, b->v, sizeof a->v) &&
           !memcmp(a->h, b->h, sizeof a->h) &&
           !memcmp(a->w, b->w, sizeof a->w) &&
           !memcmp(a->clip, b->clip, sizeof a->clip) &&
           !memcmp(a->stuck, b->stuck, sizeof a->stuck);
}

static void check(const Engine *engines, size_t count, const Batch *x,
                  const Result *ref, size_t n)
{
    Result actual;
    for (size_t k = 0; k < count; ++k) {
        memset(&actual, 0xa5, sizeof actual);
        engines[k].update(x, &actual, n);
        engines[k].classify(x, &actual, n);
        require(equal(&actual, ref), engines[k].name);
    }
}

static size_t flip_bits(Result *z, const Result *ref, void *start, size_t bytes)
{
    unsigned char *p = start;
    for (size_t i = 0; i < bytes; ++i) {
        for (unsigned bit = 0; bit < CHAR_BIT; ++bit) {
            p[i] ^= 1u << bit;
            require(!equal(z, ref), "undetected bit flip");
            p[i] ^= 1u << bit;
        }
    }
    return bytes * CHAR_BIT;
}

static size_t corrupt(const Result *ref)
{
    Result z = *ref;
    size_t hits = flip_bits(&z, ref, &z.norm2, sizeof z.norm2);
    hits += flip_bits(&z, ref, z.m, ROWS * sizeof *z.m);
    hits += flip_bits(&z, ref, z.v, ROWS * sizeof *z.v);
    hits += flip_bits(&z, ref, z.h, ROWS * sizeof *z.h);
    hits += flip_bits(&z, ref, z.w, ROWS * sizeof *z.w);
    hits += flip_bits(&z, ref, z.clip, ROWS * sizeof *z.clip);
    hits += flip_bits(&z, ref, z.stuck, ROWS * sizeof *z.stuck);
    require(equal(&z, ref), "restore output after corruption");
    return hits;
}

static size_t mutate(const Engine *e, const Batch *x, const Result *ref)
{
    Result z;
    const size_t mutants = 7;
    for (size_t j = 0; j < mutants; ++j) {
        memset(&z, 0xa5, sizeof z);
        e->update(x, &z, ROWS);
        e->classify(x, &z, ROWS);
        for (size_t i = 0; i < ROWS; ++i) {
            switch (j) {
            case 0: z.m[i] = 4 * x->m[i] + x->g[i]; break;
            case 1: z.v[i] = 7 * x->v[i] + x->g[i]; break;
            case 2: z.h[i] = z.v[i]; break;
            case 3: z.w[i] = 32 * x->w[i] - 4 * x->p[i]; break;
            case 4: z.norm2 = x->g[i] * x->g[i]; break;
            case 5: z.clip[i] = z.norm2 >= x->tau[i] * x->tau[i]; break;
            case 6: z.stuck[i] = abs(x->d[i]) < 2; break;
            }
        }
        require(!equal(&z, ref), "arithmetic mutant survived");
    }
    return mutants;
}

/* A deterministic bounded integer workload, also used for tail tests. */
static void populate(Batch *x)
{
    for (int64_t i = 0; i < CAPACITY; ++i) {
        x->g[i] = i * 97531 % 100001 - 50000;
        x->m[i] = i * 456789 % 2000001 - 1000000;
        x->v[i] = i * 1234567 % 2500000000;
        x->h[i] = x->v[i] + (i % 2) * 1000000000;
        x->w[i] = 1000000 - i * 888881 % 2000001;
        x->p[i] = i * 321011 % 2000001 - 1000000;
        x->tau[i] = i * 15791 % 2000000;
        x->u[i] = (uint16_t)(1 + i * 113 % 32639 + i % 2 * 32768);
        x->d[i] = (int16_t)(i * 353 % 11 - 5);
    }
}

static void tails(const Engine *engines, size_t count, Batch *x)
{
    Result ref;
    populate(x);
    x->g[0] = -1000000;
    x->tau[0] = 1000000;
    x->v[0] = x->h[0] = INT64_C(1000000000000);
    for (size_t n = 0; n <= CAPACITY; ++n) {
        reference(x, &ref, n);
        check(engines, count, x, &ref, n);
    }
    for (size_t i = 0; i < CAPACITY; ++i) {
        x->g[i] = (i & 1) ? -1000000 : 1000000;
        x->m[i] = x->w[i] = x->g[i];
        x->p[i] = -x->g[i];
        x->v[i] = x->h[i] = INT64_C(1000000000000);
        x->tau[i] = 10000000;
    }
    reference(x, &ref, CAPACITY);
    check(engines, count, x, &ref, CAPACITY);
}

static size_t exhaustive(const Engine *engines, size_t count, Batch *x)
{
    Result ref;
    size_t cases = 0, n = 0;
    populate(x);
    for (int sign = 0; sign <= 1; ++sign) {
        for (int a = 1; a < 32640; ++a) {
            for (int d = -16; d <= 16; ++d) {
                x->u[n] = (uint16_t)(sign * 32768 + a);
                x->d[n] = (int16_t)d;
                ++cases;
                if (++n == CAPACITY) {
                    reference(x, &ref, n);
                    check(engines, count, x, &ref, n);
                    n = 0;
                }
            }
        }
    }
    if (n) {
        /* Reuse the previous suffix so every pair reaches SIMD lanes.
           The separate length sweep already exercises scalar tails. */
        reference(x, &ref, CAPACITY);
        check(engines, count, x, &ref, CAPACITY);
    }
    return cases;
}

enum { SAMPLES = 7, REPEATS = 8192 };
enum Task { UPDATE, CLASSIFY, BOTH };

static double measure(const Engine *e, const Batch *x, const Result *ref,
                      enum Task task)
{
    _Alignas(64) Result actual;
    clock_t samples[SAMPLES];
    for (size_t s = 0; s < SAMPLES; ++s) {
        memset(&actual, 0xa5, sizeof actual);
        if (task == CLASSIFY)
            e->update(x, &actual, CAPACITY);
        if (task == UPDATE)
            e->classify(x, &actual, CAPACITY);
        clock_t start = clock();
        for (size_t i = 0; i < REPEATS; ++i) {
            if (task != CLASSIFY)
                e->update(x, &actual, CAPACITY);
            if (task != UPDATE)
                e->classify(x, &actual, CAPACITY);
        }
        clock_t end = clock();
        require(start != (clock_t)-1 && end != (clock_t)-1 && end > start, "timer");
        require(equal(&actual, ref), "benchmark output");
        size_t j = s;
        while (j && samples[j - 1] > end - start) {
            samples[j] = samples[j - 1];
            --j;
        }
        samples[j] = end - start;
    }
    return 1e9 * samples[SAMPLES / 2] / CLOCKS_PER_SEC / REPEATS / CAPACITY;
}

static void benchmark(const Engine *engines, size_t count, Batch *x)
{
    Result ref;
    populate(x);
    reference(x, &ref, CAPACITY);
    check(engines, count, x, &ref, CAPACITY);
    printf("median CPU ns/lane, %d samples x %d repeats x %d lanes\n",
           SAMPLES, REPEATS, CAPACITY);
    const char *labels[] = {"update", "classify", "combined"};
    for (enum Task task = UPDATE; task <= BOTH; ++task) {
        double baseline = measure(engines, x, &ref, task);
        printf("%-8s scalar %.3f", labels[task], baseline);
        for (size_t k = 1; k < count; ++k) {
            double cost = measure(engines + k, x, &ref, task);
            printf("  %s %.3f (%.2fx)", engines[k].name, cost, baseline / cost);
        }
        putchar('\n');
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: engine DATA_FILE | --bench\n", stderr);
        return EXIT_FAILURE;
    }
    Engine engines[MAX_ENGINES];
    size_t count = dispatch(engines);
    const Engine *preferred = &engines[count - 1];
    _Alignas(64) Batch x = {0};
    if (!strcmp(argv[1], "--bench")) {
        benchmark(engines, count, &x);
        return EXIT_SUCCESS;
    }
    Result fixture, ref;
    memset(&fixture, 0xa5, sizeof fixture);
    read_fixture(argv[1], &x, &fixture);
    reference(&x, &ref, ROWS);
    require(equal(&ref, &fixture), "native fixture vs integer oracle");
    check(engines, count, &x, &fixture, ROWS);
    size_t flips = corrupt(&fixture);
    size_t mutants = mutate(preferred, &x, &fixture);
    size_t invalid = parser_tests();
    tails(engines, count, &x);
    size_t cases = exhaustive(engines, count, &x);
    printf("native dispatch=%s verified=", preferred->name);
    for (size_t k = 0; k < count; ++k)
        printf("%s%s", k ? "," : "", engines[k].name);
    printf(" rows=%d lengths=0..%d bf16/path=%zu differing_bits=0\n",
           ROWS, CAPACITY, cases);
    printf("native rejected arithmetic=%zu bit_flips=%zu malformed=%zu\n",
           mutants, flips, invalid);
    return EXIT_SUCCESS;
}
