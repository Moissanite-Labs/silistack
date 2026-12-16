#ifndef KERNELS_H
#define KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* Each call compares n pairs of contiguous, row-major signatures. Supply two
   separate output buffers, disjoint from both inputs. A set bit at (j+1)*r-1
   reports a match on band j. All other bits are zero. Return 0 on success or
   -1 for invalid dimensions, size overflow or a missing non-empty buffer.

   MinHash has 1..64 rows. Each pair produces a matching-row count (the
   numerator of the estimate over 'rows') and one 64-bit band mask.
   SimHash has 64 or 256 bits. Each pair produces one distance and bits/64
   mask words in the same order as the input, least significant bit first.
   In each case r is positive and must divide the signature length. */
struct kernels {
    const char *name;
    int (*min32)(const uint32_t *a, const uint32_t *b, size_t n,
                 unsigned rows, unsigned r, uint64_t *matches, uint64_t *bands);
    int (*min64)(const uint64_t *a, const uint64_t *b, size_t n,
                 unsigned rows, unsigned r, uint64_t *matches, uint64_t *bands);
    int (*sim)(const uint64_t *a, const uint64_t *b, size_t n,
               unsigned bits, unsigned r, uint64_t *distances, uint64_t *bands);
};

/* Callers must check processor support before choosing a vector backend. */
extern const struct kernels scalar, avx2, avx512f;

#endif
