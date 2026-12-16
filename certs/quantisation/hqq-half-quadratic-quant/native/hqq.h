#ifndef HQQ_H
#define HQQ_H

#include <stdint.h>

enum { GROUP = 64 };

/*
 * For any common denominator D > 0, represent s = scale/D, z = bias/scale,
 * w = weight/D and lambda = threshold/D. Even indices use the low nibble.
 * Preconditions: 1 <= scale <= 4096, |bias| <= 65536, |x| <= 127,
 * |weight| <= 2^20, 0 <= threshold <= 2^20. Arrays must be disjoint.
 *
 * |scale*q - bias| <= 126976, so even an arbitrary partial dot sum is
 * bounded by 64*127*126976. |r| <= 1175552, |e| <= |r| and the updated
 * bias numerator is bounded by 64*(65536 + 2^20). All fit signed 32 bits.
 */
typedef struct {
    uint8_t packed[GROUP / 2];
    int32_t x[GROUP], weight[GROUP];
    int32_t scale, bias, threshold;
} group;

/* Dot product divided by D gives the dequantised inner product. */
typedef int32_t dot_fn(const group *g);

/*
 * Write residual r and shrinkage e in units of 1/D.
 * With c = clip(r, -threshold, threshold), e = r - c. Consequently
 * sum(scale*q - weight + e) = GROUP*bias - sum(c).
 * Divide the return value by GROUP * scale for the next zero point.
 */
typedef int32_t step_fn(const group *restrict g,
                        int32_t r[restrict GROUP], int32_t e[restrict GROUP]);

dot_fn scalar_dot, avx2_dot, avx512f_dot;
step_fn scalar_step, avx2_step, avx512f_step;

#endif
