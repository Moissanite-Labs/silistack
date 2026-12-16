#ifndef CODEBOOK_KERNELS_H
#define CODEBOOK_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/*
 * Every input coordinate is a signed numerator over 256, |v| <= LIMIT.
 * Table entries, outputs and squared distances have denominator 256^2.
 * Every partial sum is safe even if all terms have the same sign.
 */
enum { DIM = 8, LIMIT = 8191, MAX_BOOKS = 2, MAX_ENTRIES = 65536 };
_Static_assert(INT64_C(1) * MAX_BOOKS * DIM * LIMIT * LIMIT <= INT32_MAX,
               "dot product or table sum can overflow");
_Static_assert(INT64_C(4) * DIM * LIMIT * LIMIT <= INT32_MAX,
               "squared distance can overflow");

/*
 * The caller supplies disjoint arrays. 1 <= n <= MAX_ENTRIES, m in {1,2},
 * 1 <= g <= 65536. Each book is coordinate-major, C[j*n+k]. Indices are
 * int32_t in [0,n), expanded from the stored codes before these calls.
 */
struct kernels {
    const char *name;
    /* One book and one activation vector produce n lookup values. */
    void (*setup)(size_t n, const int32_t *c, const int32_t *x, int32_t *table);
    /* For each group h sum table[b*n + index[b*g+h]] over books b. */
    void (*gemv)(size_t n, size_t m, size_t g, const int32_t *table,
                 const int32_t *index, int32_t *y);
    /* Write n squared distances and return the first minimiser. */
    size_t (*nearest)(size_t n, const int32_t *c, const int32_t *q, int32_t *dist);
};

extern const struct kernels scalar, avx2, avx512f;

#endif
