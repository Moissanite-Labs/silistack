#ifndef ENGINE_H
#define ENGINE_H

#include <stdint.h>

enum { N = 3, BATCH = 64, Q = 32, DAMPING = 4 };

/* Consecutive lanes belong to different matrices. */
typedef struct { int32_t e[N][N][BATCH]; } matrix;
typedef struct {
    matrix a, x, b, g;
    int32_t h[N][BATCH];
} inputs;
typedef struct { matrix axb, y, z; } outputs;

typedef void kernel(const inputs *, outputs *);
extern kernel scalar_axb, scalar_step;
extern kernel avx2_axb, avx2_step;
extern kernel avx512f_axb, avx512f_step;

enum fault {
    NONE, SWAP_AX, TRANSPOSE_B, OMIT_DAMPING, RIGHT_GRAM,
    REVERSE_ZY, WRONG_COEFFICIENT, REVERSE_YT, REVERSE_TZ, FAULT_COUNT
};
#ifdef MUTATION_TESTS
extern enum fault injected;
#else
#define injected NONE
#endif

#endif
