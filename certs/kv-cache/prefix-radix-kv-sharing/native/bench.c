#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { PAIRS = 128, ITEMS = PAIRS * PACKED, SAMPLES = 7 };
enum Work { LCP32, LCP64, KV, LRU, WORKS };

static Pair pairs[PAIRS];
static uint32_t x32[ITEMS], y32[ITEMS];
static uint64_t x64[ITEMS], y64[ITEMS];
static Tokens tokens;
static Trace trace;

typedef struct {
    Match matches[PAIRS];
    States states;
    Ledger ledger;
} Output;

static void prepare(void)
{
    for (size_t r = 0; r < PAIRS; ++r) {
        size_t base = r * PACKED;
        pairs[r] = (Pair){base, base, PACKED, PACKED, 16};
        for (size_t i = base; i < base + PACKED; ++i) {
            x32[i] = y32[i] = (uint32_t)i;
            x64[i] = y64[i] = i + (UINT64_C(1) << 48);
        }
        size_t diff = base + PACKED/2 + (r*47) % (PACKED/2);
        y32[diff] ^= 1;
        y64[diff] ^= UINT64_C(1) << 44;
    }
    tokens.n = LENGTH;
    for (int i = 0; i < LENGTH; ++i)
        for (int j = 0; j < LANES; ++j)
            tokens.x[i][j] = (i*5 + j*9) % 129 - 64;
    make_trace(&trace, LENGTH, REQUESTS, 5153);
}

static uint64_t now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static double measure(const Engine *e, enum Work work, Output *out)
{
    /* Calls go through the runtime table. Retain the entire final output
       of every trial for comparison with the scalar baseline. */
    uint64_t start = now(), elapsed;
    unsigned reps = 0;
    do {
        switch (work) {
        case LCP32:
            e->match32(x32, y32, pairs, PAIRS, out->matches);
            break;
        case LCP64:
            e->match64(x64, y64, pairs, PAIRS, out->matches);
            break;
        case KV:
            e->prefill(&tokens, &out->states);
            break;
        case LRU:
            e->replay(&trace, &out->ledger);
            break;
        default:
            abort();
        }
        ++reps;
        elapsed = now() - start;
    } while (elapsed < UINT64_C(8000000));
    return (double)elapsed / reps;
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int benchmark(void)
{
    static const char *const names[] = {"lcp32", "lcp64", "kv", "lru"};
    prepare();
    for (enum Work w = LCP32; w < WORKS; ++w) {
        Output reference = {0};
        double times[MAX_ENGINES][SAMPLES];
        measure(engines[0], w, &reference);
        for (int s = 0; s < SAMPLES; ++s) {
            for (int i = 0; i < count; ++i) {
                int j = (i+s) % count;
                Output out = {0};
                times[j][s] = measure(engines[j], w, &out);
                if (memcmp(&out, &reference, sizeof(out))) {
                    fprintf(stderr, "inconsistent %s output\n", names[w]);
                    return EXIT_FAILURE;
                }
            }
        }
        for (int j = 0; j < count; ++j) {
            qsort(times[j], SAMPLES, sizeof(double), compare);
            double ns = times[j][SAMPLES/2];
            printf("%s %s median_ns_per_batch=%.1f speedup=%.3fx\n",
                   names[w], engines[j]->name, ns, times[0][SAMPLES/2] / ns);
        }
    }
    return EXIT_SUCCESS;
}
