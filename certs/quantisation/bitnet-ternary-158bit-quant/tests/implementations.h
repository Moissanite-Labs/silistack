#ifndef IMPLEMENTATIONS_H
#define IMPLEMENTATIONS_H

#include "ternary.h"

#include <stdio.h>
#include <stdlib.h>

typedef bool (*unpack_fn)(const uint8_t *, size_t, int8_t *);
typedef bool (*matrix_fn)(const uint8_t *, size_t, size_t, const int8_t *, int32_t *);

struct implementation {
    const char *name;
    unpack_fn unpack;
    matrix_fn gemv;
    matrix_fn lut4;
};

static const struct implementation engines[] = {
    {"scalar", scalar_unpack, scalar_gemv, scalar_lut4},
    {"AVX2", avx2_unpack, avx2_gemv, avx2_lut4},
    {"AVX-512F", avx512_unpack, avx512_gemv, avx512_lut4},
};

#define ENGINE_COUNT (sizeof engines / sizeof engines[0])

static void require_vector_support(void)
{
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("avx512f")) {
        fputs("Full verification requires AVX2 and AVX-512F.\n", stderr);
        exit(EXIT_FAILURE);
    }
}

#endif
