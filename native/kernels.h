#ifndef RING_KERNELS_H
#define RING_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* Each argument after n addresses a separate array of n signed 64-bit integers.
 * No SIMD alignment is required. Callers must honor the per-lane bounds below. */
typedef struct {
    const char *name;

    /* In-place sums. Inputs have common scales, both sums must fit int64_t. */
    void (*merge)(size_t n, int64_t *num, int64_t *z,
                  const int64_t *delta_num, const int64_t *delta_z);

    /* Count (q,k) with k <= q in [q0,q1) x [k0,k1).
     * Each interval satisfies 0 <= lo <= hi < 2^30. */
    void (*mask)(size_t n, int64_t *count,
                 const int64_t *q0, const int64_t *q1,
                 const int64_t *k0, const int64_t *k1);

    /* 0 <= rank < p, b = tokens per rank is positive and even, p*b < 2^30.
     * Outputs are twice the work. Contiguous and zig-zag charge half the
     * diagonal. Striped counts all allowed pairs, including the full diagonal. */
    void (*work)(size_t n, int64_t *contig2, int64_t *zigzag2, int64_t *striped2,
                 const int64_t *p, const int64_t *rank, const int64_t *b);

    /* Compute (2*b*d)*bw - (dkv*bytes)*rate. All inputs are positive,
     * each parenthesized factor fits int32_t and each product fits int64_t.
     * Rates can exceed 32 bits. Nonnegative results permit full overlap. */
    void (*margin)(size_t n, int64_t *out, const int64_t *b, const int64_t *d,
                   const int64_t *dkv, const int64_t *bytes,
                   const int64_t *bw, const int64_t *rate);
} Kernels;

/* "auto" selects the widest supported path. Explicit choices are "scalar",
 * "avx2" and "avx512f". Unsupported and unknown requests return NULL. */
const Kernels *select_kernels(const char *name);

#endif
