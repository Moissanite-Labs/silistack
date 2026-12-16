#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "mx.h"
#include "support.h"

enum { PAIRS = 2048, TRIALS = 7, PATHS = 3 };
static mx_block left[PAIRS], right[PAIRS];

static void fail(const char *reason)
{
    fprintf(stderr, "Benchmark failed: %s\n", reason);
    exit(EXIT_FAILURE);
}

static uint32_t next_word(void)
{
    static uint32_t state = UINT32_C(0x76290fbc);
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static void fill(mx_block *block)
{
    block->scale = (uint8_t)(next_word() % 255u);
    for (size_t i = 0; i < MX_BYTES; ++i)
        block->data[i] = (uint8_t)next_word();
}

static mx_product dot(const mx_kernel *path, mx_format f, size_t i)
{
    mx_product result;
    if (!path->dot(f, &left[i], &right[i], &result))
        fail("finite scale rejected");
    return result;
}

/* Sum unsigned representations modulo 2^64, including both result fields. */
static uint64_t bits(mx_product p)
{
    return ((uint64_t)(uint32_t)p.exponent << 32) | (uint32_t)p.coefficient;
}

static uint64_t preflight(const mx_kernel *paths[], size_t count, mx_format f)
{
    uint64_t expected = 0;
    for (size_t i = 0; i < PAIRS; ++i) {
        const uint64_t scalar = bits(dot(&mx_scalar, f, i));
        for (size_t p = 1; p < count; ++p)
            if (bits(dot(paths[p], f, i)) != scalar)
                fail("packed dot differs from scalar result");
        expected += scalar;
    }
    return expected;
}

static double seconds(const mx_kernel *path, mx_format f,
                      size_t sweeps, uint64_t expected)
{
    uint64_t sum = 0;
    const clock_t start = clock();
    for (size_t run = 0; run < sweeps; ++run)
        for (size_t i = 0; i < PAIRS; ++i)
            sum += bits(dot(path, f, i));
    const clock_t stop = clock();
    if (start == (clock_t)-1 || stop == (clock_t)-1 || stop < start)
        fail("process CPU clock unavailable");
    if (sum != expected * sweeps)
        fail("inconsistent timed result");
    return (double)(stop - start) / CLOCKS_PER_SEC;
}

static double median(double sample[TRIALS])
{
    for (size_t i = 1; i < TRIALS; ++i) {
        const double x = sample[i];
        size_t j = i;
        while (j > 0 && sample[j - 1] > x) {
            sample[j] = sample[j - 1];
            --j;
        }
        sample[j] = x;
    }
    return sample[TRIALS / 2];
}

static void benchmark(const mx_kernel *paths[], size_t count, mx_format f)
{
    size_t sweeps[PATHS];
    double samples[PATHS][TRIALS];
    const uint64_t expected = preflight(paths, count, f);

    /* Untimed for the report. Aim for 30 to 60 ms per measured trial. */
    for (size_t p = 0; p < count; ++p) {
        size_t n = 1;
        while (seconds(paths[p], f, n, expected) < 0.005) {
            if (n >= 1048576)
                fail("process CPU clock stalled");
            n *= 2;
        }
        sweeps[p] = 6 * n;
    }
    for (size_t t = 0; t < TRIALS; ++t) {
        for (size_t k = 0; k < count; ++k) {
            const size_t p = (k + t) % count;
            const double elapsed = seconds(paths[p], f, sweeps[p], expected);
            if (elapsed == 0)
                fail("insufficient clock resolution");
            samples[p][t] = elapsed * 1e9 / ((double)sweeps[p] * PAIRS);
        }
    }
    double baseline = 0;
    for (size_t p = 0; p < count; ++p) {
        const double ns = median(samples[p]);
        if (p == 0)
            baseline = ns;
        printf("%s %-9s %8.2f ns/block  %5.2fx scalar  (%zu sweeps/trial)\n",
               f == MX_E3M2 ? "E3M2" : "E2M3", paths[p]->name,
               ns, baseline / ns, sweeps[p]);
    }
}

int main(void)
{
    const mx_kernel *paths[PATHS];
    const size_t count = mx_available(paths);
    for (size_t i = 0; i < PAIRS; ++i) {
        fill(&left[i]);
        fill(&right[i]);
    }
    printf("Packed dot, %d pairs, median of %d trials, single-thread CPU time\n",
           PAIRS, TRIALS);
    benchmark(paths, count, MX_E3M2);
    benchmark(paths, count, MX_E2M3);
    return 0;
}
