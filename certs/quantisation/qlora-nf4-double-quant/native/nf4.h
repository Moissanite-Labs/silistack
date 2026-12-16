#ifndef NF4_H
#define NF4_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { BLOCK = 64, PACKED = BLOCK / 2, GROUP = 256 };

/* Read-only arrays in block order. A group starts at block zero. */
typedef struct {
    const uint8_t *packed;   /* PACKED bytes per block, low nibble first */
    const uint8_t *fp8;      /* one non-negative E4M3FN code per block */
    const float *group;      /* one positive finite multiplier per group */
    const float *x;          /* BLOCK entries per block */
} nf4_input;

typedef struct {
    _Alignas(64) float weight[BLOCK];
    uint8_t index[BLOCK];
    float scale;
    float dot;
} nf4_output;

/* Supply finite inputs with no overflow and round-to-nearest, ties-to-even.
   The output array must have 64-byte alignment and be disjoint from the inputs.
   A bad FP8 code returns false. Discard partial results in that case. */
typedef bool nf4_kernel(size_t count, const nf4_input *in, nf4_output *restrict out);
nf4_kernel nf4_scalar, nf4_avx2, nf4_avx512f;

#ifdef NF4_MUTATE
enum fault {
    NONE, WRONG_BIAS, FLUSH_SUBNORMALS, FIRST_GROUP, NO_FP8,
    SWAP_NIBBLES, THREE_BITS, NO_ZERO, NO_SCALE, SEQUENTIAL_SUM,
    BAD_SPLIT, LOW_TABLE, LOST_QUARTER
};
extern enum fault injected;
#endif

#endif
