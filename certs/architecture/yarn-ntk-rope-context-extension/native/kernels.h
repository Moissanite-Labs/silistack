#ifndef ROPE_KERNELS_H
#define ROPE_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum { CAPACITY = 256, MAX_ENGINES = 3 };
enum input_field { X, S, M, N, U, V, A, B, QX, QY, KX, KY, INPUTS };
enum output_field {
    BAND, NUM, DEN, M_NUM, N_NUM, RX, RY, RD, SX, SY, SD, DOT_NUM, DOT_DEN,
    COEFF_C, COEFF_D, OUTPUTS
};
struct inputs { int64_t col[INPUTS][CAPACITY]; };
struct outputs { int64_t col[OUTPUTS][CAPACITY]; };

/*
 * theta = X / 32768, scale S. BAND is 0 (low), 1 (ramp) or 2 (high).
 * NUM / DEN is the extended frequency at tau = 710 / 113. M_NUM and
 * N_NUM use the same denominator. The symbolic value at tau = 2 pi is
 * (COEFF_C + COEFF_D / tau) / (32768 * 248 * S).
 * (RX,RY) / RD and (SX,SY) / SD are the exact rotations of Q and K
 * by the supplied (U,V) and (A,B). The dot product uses RD * SD.
 */
struct engine {
    const char *name;
    /* The caller supplies validated, disjoint buffers with count <= CAPACITY. */
    void (*run)(const struct inputs *, struct outputs *, size_t count);
};

/* Return supported engines in order of increasing vector width. */
size_t engines(const struct engine *list[MAX_ENGINES]);

/* Checked dispatch. NULL on invalid input, without writing any output.
 * 1 <= X <= 32768, 2 <= S <= 64, 0 <= M,N <= 262144.
 * Nonzero rotation pairs with components in [-1024,1024].
 * Q and K components in [-255,255]. Input and output must be disjoint.
 */
const struct engine *evaluate(const struct inputs *, struct outputs *, size_t count);

#endif
