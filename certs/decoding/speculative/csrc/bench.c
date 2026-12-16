#define _POSIX_C_SOURCE 200809L
#include "fixture.h"
#include "speculative.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { ROUNDS = 11 };
typedef uint32_t (*scan_fn)(const uint32_t *, const uint32_t *, size_t,
                            uint32_t *, uint32_t *);

static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static int compare(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

/* Print a nonnegative ratio, rounded to the nearest thousandth. */
static void field(uint64_t a, uint64_t b)
{
    uint64_t scaled = ((unsigned __int128)a * 1000 + b / 2) / b;
    printf(",%" PRIu64 ".%03" PRIu64, scaled / 1000, scaled % 1000);
}

static void benchmark(size_t n)
{
    uint32_t *p = malloc(4 * n * sizeof *p);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    uint32_t *q = p + n, *r = q + n, *s = r + n;
    uint32_t d = fill_pair(p, q, n);
    scan_fn scans[] = {sc_scalar, sc_avx512};
    uint32_t z = 0;
    for (int k = 0; k < 2; ++k) {
        uint32_t a = scans[k](p, q, n, r, s);
        if (!sc_verify(p, q, n, d, r, s, a) || d == a)
            exit(EXIT_FAILURE);
        z = d - a;
    }

    /* Same buffers and evenly spaced tickets for both implementations.
       Repeat a complete warm-up round, then alternate measurement order. */
    size_t calls = 8388608 / n;
    uint64_t ns[2][ROUNDS];
    for (int round = 0; round <= ROUNDS; ++round) {
        uint64_t digest[2] = {0};
        for (int pass = 0; pass < 2; ++pass) {
            int k = (round + pass) % 2;
            scan_fn scan = scans[k];
            uint64_t start = now_ns();
            for (size_t j = 0; j < calls; ++j) {
                uint32_t a = scan(p, q, n, r, s);
                uint32_t ticket = (uint64_t)j * z / calls;
                digest[k] += (uint64_t)a + sc_draw(s, n, ticket);
            }
            uint64_t elapsed = now_ns() - start;
            if (elapsed == 0)
                exit(EXIT_FAILURE);
            if (round)
                ns[k][round - 1] = elapsed;
        }
        if (digest[0] != digest[1])
            exit(EXIT_FAILURE);
    }

    for (int k = 0; k < 2; ++k)
        qsort(ns[k], ROUNDS, sizeof ns[k][0], compare);
    uint64_t scalar = ns[0][ROUNDS / 2], dispatch = ns[1][ROUNDS / 2];
    printf("%zu,%s", n, sc_has_avx512() ? "avx512f" : "scalar");
    field(scalar, calls * 1000);
    field(dispatch, calls * 1000);
    /* Logical rate in decimal GB/s. Reads p and q, writes r and s.
       Exclude binary search probes and cache-line effects from bytes. */
    field(16 * n * calls, scalar);
    field(16 * n * calls, dispatch);
    field(scalar, dispatch);
    putchar('\n');
    free(p);
}

int main(void)
{
    puts("vocab,backend,scalar_us,dispatch_us,scalar_gbps,dispatch_gbps,speedup");
    for (size_t j = 0; j < sizeof vocab_sizes / sizeof *vocab_sizes; ++j)
        benchmark(vocab_sizes[j]);
    return 0;
}
