#define _POSIX_C_SOURCE 200809L
#include "fwht.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static void measure(size_t n, bool vector)
{
    static int32_t input[8192], signs[8192], work[8192];
    uint32_t state = 42;
    for (size_t i = 0; i < n; ++i) {
        input[i] = (int32_t)((i * 17 + 23) % 257) - 128;
        state = 1664525u * state + 1013904223u;
        signs[i] = state >> 31 ? -1 : 1;
    }
    const size_t reps = (1u << 24) / n;
    uint64_t elapsed[5];
    int64_t checksum = 0;
    for (int sample = -1; sample < 5; ++sample) {
        uint64_t start = now_ns();
        for (size_t k = 0; k < reps; ++k) {
            memcpy(work, input, n * sizeof(*work));
            if (!fwht(work, signs, n, vector)) {
                fputs("transform failed\n", stderr);
                exit(EXIT_FAILURE);
            }
        }
        uint64_t duration = now_ns() - start;
        int64_t sum = 0;
        for (size_t i = 0; i < n; ++i)
            sum += (int64_t)(i+1) * work[i];
        if (sample < 0) {
            checksum = sum;  /* untimed checksum of the warmup result */
        } else {
            if (sum != checksum || duration == 0) {
                fputs("inconsistent sample\n", stderr);
                exit(EXIT_FAILURE);
            }
            elapsed[sample] = duration;
        }
    }
    printf("%zu %s %zu", n, vector ? "avx512f" : "scalar", reps);
    for (size_t i = 0; i < 5; ++i)
        printf(" %" PRIu64, elapsed[i]);
    printf(" %" PRId64 "\n", checksum);
}

int main(void)
{
    const size_t sizes[] = {256, 1024, 1536, 4096, 8192};
    for (size_t i = 0; i < sizeof(sizes)/sizeof(*sizes); ++i) {
        measure(sizes[i], false);
        if (fwht_avx512())
            measure(sizes[i], true);
    }
    return 0;
}
