#ifndef SOFTMAX_MERGE_H
#define SOFTMAX_MERGE_H

#include <stddef.h>
#include <stdint.h>

enum {
    SM_MAX_ROWS = 4096,
    SM_MAX_DIM = 256,
    SM_SCORE_LIMIT = 1000000000,
    SM_VALUE_LIMIT = 1048576,
    SM_BITS = 24,
    SM_EMPTY = -SM_SCORE_LIMIT - 1
};

enum sm_isa { SM_SCALAR, SM_AVX2, SM_AVX512F, SM_AUTO };
enum sm_tree { SM_LINEAR, SM_SPLIT };

struct sm_row {
    size_t n, d;
    const int32_t *scores;   /* n elements */
    const uint8_t *active;   /* n elements, each 0 or 1 */
    const int32_t *values;   /* n by d, row major */
};

struct sm_summary {
    int32_t m;
    int64_t ell;
    int64_t o[SM_MAX_DIM];
};

int sm_supported(enum sm_isa isa);

/*
 * Return 1 and write m, ell and o[0:d] on success. Both sums carry 24
 * fractional bits. Empty rows give SM_EMPTY and zero sums. tile in [1,n]
 * or larger gives a fixed width. Zero selects a repeating mixed schedule.
 * The input and output must be disjoint. SM_AUTO uses the widest supported
 * path. Invalid parameters, unsupported paths or unsafe ranges return 0
 * and leave the output unchanged.
 */
int sm_reduce(const struct sm_row *row, size_t tile, enum sm_tree tree,
              enum sm_isa isa, struct sm_summary *out);

#endif
