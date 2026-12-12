#ifndef CORPUS_H
#define CORPUS_H

#include "kernels.h"
#include <stdio.h>
#include <stdlib.h>

static const struct kernels *const paths[] = {&scalar, &avx2, &avx512f};
enum { PATHS = sizeof paths / sizeof paths[0] };

static void require_cpu(void)
{
    if (!__builtin_cpu_supports("popcnt") || !__builtin_cpu_supports("avx2") ||
        !__builtin_cpu_supports("avx512f")) {
        fputs("The full test requires POPCNT, AVX2 and AVX-512F.\n", stderr);
        exit(EXIT_FAILURE);
    }
}

/* Deterministic SplitMix64 stream. */
static uint64_t next_word(void)
{
    static uint64_t state = UINT64_C(0x5a17ef3c210dd678);
    state += UINT64_C(0x9e3779b97f4a7c15);
    uint64_t z = state;
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
#endif
