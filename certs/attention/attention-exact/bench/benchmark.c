#define _POSIX_C_SOURCE 200809L

#include "kernel.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { REPEATS = 256, RUNS = 5 };

static uint64_t now_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) exit(1);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static bool measure(int run, bool scalar, size_t n, size_t d, size_t b,
                    const uint8_t *scores, const int8_t *values) {
    kernel_state out;
    uint64_t start = now_ns();
    for (int r = 0; r < REPEATS; r++) {
        /* kernel_run is in another translation unit. Build without LTO. */
        if (!kernel_run(n, d, b, scores, values, scalar, &out)) return false;
    }
    uint64_t elapsed = now_ns() - start;
    printf("%d %s %zu %zu %zu %" PRIu64 " %" PRId64 " %" PRId64,
           run, scalar ? "scalar" : "avx512f", n, d, b, elapsed,
           out.maximum, out.mass);
    for (size_t j = 0; j < d; j++) printf(" %" PRId64, out.numerator[j]);
    putchar('\n');
    return true;
}

int main(void) {
    static uint8_t scores[4096];
    static int8_t values[4096 * 128];
    bool vector = kernel_has_avx512();
    printf("%d %d %d %s\n", RUNS, REPEATS, vector, __VERSION__);
    for (int run = 0; run <= RUNS; run++) {
        for (size_t n = 256; n <= 4096; n *= 4) {
            for (size_t d = 64; d <= 128; d *= 2) {
                if (!kernel_fixture(n, d, scores, values)) return 1;
                for (size_t b = 16; b <= 128; b *= 2) {
                    bool scalar_first = !vector || (run % 2 == 0);
                    if (!measure(run, scalar_first, n, d, b, scores, values)) return 1;
                    if (vector && !measure(run, !scalar_first, n, d, b, scores, values)) return 1;
                }
            }
        }
    }
    return 0;
}
