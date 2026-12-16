#ifndef ROTATION_KERNELS_H
#define ROTATION_KERNELS_H

#include <stdint.h>

/* Internal kernels. Supply disjoint buffers and d in {16, 32, 64}.
 * fwht and apply take |x[i]| <= 32767. For apply, store the numerator
 * M of Q = M/s in row-major order, |M[i,j]| <= 25. Outputs are xH
 * and xM. The caller keeps the divisors sqrt(d) and s, respectively.
 * measure accepts |x[i]| <= 52,427,200. The squared incoherence ratio is
 * peak2 / energy when energy is positive, regardless of the divisor. */
typedef struct {
    uint64_t peak2, energy;
} metrics;

void fwht_scalar(const int32_t *x, int32_t *y, int d);
void fwht_avx2(const int32_t *x, int32_t *y, int d);
void fwht_avx512(const int32_t *x, int32_t *y, int d);

void apply_scalar(const int32_t *x, const int32_t *matrix, int32_t *y, int d);
void apply_avx2(const int32_t *x, const int32_t *matrix, int32_t *y, int d);
void apply_avx512(const int32_t *x, const int32_t *matrix, int32_t *y, int d);

metrics measure_scalar(const int32_t *x, int d);
metrics measure_avx2(const int32_t *x, int d);
metrics measure_avx512(const int32_t *x, int d);

#endif
