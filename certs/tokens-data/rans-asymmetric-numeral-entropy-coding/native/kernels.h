#ifndef RANS_KERNELS_H
#define RANS_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum { LANES = 16, LOWER = 1 << 16 };

/*
 * A trusted model partitions [0, 2^m) into [c, c+f) for each symbol s.
 * At every slot j in that interval, slots[j] = ((f-1) << 16) | s
 * and residues[j] = j-c. This also represents a frequency of 65536.
 * The digit buffer holds one zero-extended byte or word per uint32_t.
 * Each lane reads its own [pos, end) in increasing order. Both indices
 * must fit a signed 32-bit gather offset, measured in array elements.
 */
typedef struct {
    unsigned m, bits;
    const uint32_t *slots, *residues, *digits;
    uint32_t x[LANES], pos[LANES], end[LANES];
} Rans;

/*
 * Decode exactly rounds rows into out[rounds][LANES] in row-major order.
 * Success (1) commits x and pos. On invalid parameters, invalid initial
 * states, out-of-range digits or exhaustion, return 0 and discard out.
 * The caller supplies disjoint buffers of the indicated lengths, checks
 * the model and verifies terminal states and digit counts at block end.
 */
typedef int Decode(Rans *r, size_t rounds, uint32_t *out);

/*
 * Apply the raw encode step to one row. Each array has LANES elements.
 * The caller ensures m <= 16, 1 <= f <= 2^m, c+f <= 2^m, and x is the
 * reduced state after emitting digits, so that C(x,s) fits in uint32_t.
 */
typedef void Encode(unsigned m, const uint32_t *x, const uint32_t *f,
                    const uint32_t *c, uint32_t *out);

Decode decode_scalar, decode_avx2, decode_avx512;
Encode encode_scalar, encode_avx2, encode_avx512;

#endif
