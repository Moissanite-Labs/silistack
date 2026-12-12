#ifndef ROTATION_FIXTURES_H
#define ROTATION_FIXTURES_H

#include <stdint.h>
#include <stdio.h>

#include "kernels.h"

enum { MAX_D = 64, PATHS = 3 };

typedef struct {
    const char *name;
    void (*fwht)(const int32_t *, int32_t *, int);
    void (*apply)(const int32_t *, const int32_t *, int32_t *, int);
    metrics (*measure)(const int32_t *, int);
} backend;

static const backend paths[PATHS] = {
    {"scalar", fwht_scalar, apply_scalar, measure_scalar},
    {"AVX2", fwht_avx2, apply_avx2, measure_avx2},
    {"AVX-512F", fwht_avx512, apply_avx512, measure_avx512}
};

/* This translation unit uses the baseline ISA. Check before any vector call. */
static int have_vectors(void)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification requires AVX2 and AVX-512F.\n", stderr);
        return 0;
    }
    return 1;
}

/* R/5 is the Cayley transform of [[0,1/2],[-1/2,0]]. Store numerators
   of I ⊗ R for neighbouring channels or R ⊗ R ⊗ I for distant channels. */
static void make_matrix(int32_t *matrix, int d, int scale)
{
    static const int32_t r[2][2] = {{3, -4}, {4, 3}};
    const int q = d / 4;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < d; ++j) {
            int32_t value = 0;
            if (scale == 5 && i / 2 == j / 2) {
                value = r[i % 2][j % 2];
            } else if (scale == 25 && i % q == j % q) {
                value = r[i / (2 * q)][j / (2 * q)] * r[i / q % 2][j / q % 2];
            }
            matrix[i * d + j] = value;
        }
    }
}

/* Deterministic non-cryptographic data for both the tests and the timings. */
static uint32_t next_word(uint32_t *state)
{
    uint32_t z = *state;
    z ^= z << 13;
    z ^= z >> 17;
    z ^= z << 5;
    *state = z;
    return z;
}

#endif
