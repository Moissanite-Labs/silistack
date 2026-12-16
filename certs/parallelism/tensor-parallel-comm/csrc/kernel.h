#ifndef TP_KERNEL_H
#define TP_KERNEL_H

#include <stdint.h>

enum tp_isa { TP_AUTO = -1, TP_SCALAR, TP_AVX2, TP_AVX512F };
enum tp_schedule { TP_FLAT, TP_TREE, TP_RING };
enum tp_status { TP_OK, TP_INVALID, TP_UNSUPPORTED, TP_RANGE, TP_ALLOC, TP_MISMATCH };

/* All buffers are caller-owned, disjoint, dense and row-major. Pass positive
   dimensions and provide the full lengths below. Scales are implicit. */
int tp_supported(int isa);

/* Reduce values[p][length] in place, replicating the sum on every rank.
   The sum of magnitudes in each lane must be at most INT64_MAX. */
int tp_reduce(int isa, int schedule, int p, int length, int64_t *values);

/* widths[p] partitions the hidden axis into positive contiguous intervals.
   x[m][k] times w1[k][h] times w2[h][n] gives out[p][m][n].
   With A, B and C the input magnitude maxima, require
   k*A*B <= INT64_MAX and h*k*A*B*C <= INT64_MAX. */
int tp_project(int isa, int schedule, int p, int m, int k, int h, int n,
               const int *widths, const int32_t *x, const int32_t *w1,
               const int32_t *w2, int64_t *out);

/* Recompute the dense product and check every output replica. */
int tp_verify(int p, int m, int k, int h, int n, const int32_t *x,
              const int32_t *w1, const int32_t *w2, const int64_t *out);

#endif
