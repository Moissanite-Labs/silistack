#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 &&
               FLT_MIN_EXP == -125 && sizeof(float) == 4, "binary32 required");

double seconds(void)
{
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)now.tv_sec + 1e-9 * (double)now.tv_nsec;
}

static uint32_t encoding(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof word);
    return word;
}

/* Volatile stores force each rounding point, including the overflowing
   exponential before division. The test requires gradual underflow. */
static int binary32(void)
{
    if (fegetround() != FE_TONEAREST) {
        fputs("binary32 needs round-to-nearest\n", stderr);
        return 1;
    }
    volatile float logit = 89.0f;
    volatile float unshifted = expf(logit);
    volatile float ratio = unshifted / unshifted;
    if (!isinf(unshifted) || unshifted < 0 || !isnan(ratio)) {
        fputs("unexpected expf or quotient\n", stderr);
        return 1;
    }
    volatile float one = 1.0f;
    static const int gaps[] = {126, 127, 148, 149, 150, 151, 200};
    static const uint32_t expected[] = {0x00800000, 0x00400000, 2, 1, 0, 0, 0};
    for (size_t i = 0; i < sizeof gaps / sizeof *gaps; ++i) {
        volatile float w = ldexpf(one, -gaps[i]);
        if (encoding(w) != expected[i]) {
            fprintf(stderr, "unexpected rounding at gap %d\n", gaps[i]);
            return 1;
        }
    }
    volatile float small = 0x1p-148f;
    volatile float den = 2.0f + small;
    volatile float first = one + small;
    volatile float cancelled = one - one;
    volatile float lost = (first - one) / den;
    volatile float retained = (cancelled + small) / den;
    if (encoding(lost) != 0 || encoding(retained) != 1) {
        fputs("unexpected subnormal cancellation\n", stderr);
        return 1;
    }
    volatile float large = 100000000.0f;
    volatile float sequential = large;
    for (int k = 0; k < 8; ++k)
        sequential += one;
    volatile float grouped = large + 8.0f;
    if (sequential != large || grouped - sequential != 8.0f) {
        fputs("unexpected binary32 summation\n", stderr);
        return 1;
    }
    puts("binary32 expf(89)=inf inf/inf=NaN shift_cases=7 "
         "cancellation=0_vs_2^-149 absorption=100000000_vs_100000008");
    return 0;
}

int main(int argc, char **argv)
{
    int bench = argc == 2 && strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) {
        fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (binary32() || check_merge() || check_geometry())
        return EXIT_FAILURE;
    if (bench && (bench_merge() || bench_geometry()))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
