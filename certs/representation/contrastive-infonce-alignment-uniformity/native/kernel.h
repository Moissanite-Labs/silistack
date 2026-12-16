#ifndef KERNEL_H
#define KERNEL_H

#include <stdint.h>

enum { MAX_K = 64, MAX_D = 256, MAX_Q = 2048 };

typedef struct {
    int k, d;
    int32_t q;
    int32_t u[MAX_K * MAX_D];
} batch;

typedef struct {
    int32_t gram[MAX_K * MAX_K];
    int32_t margin[MAX_K];
    int64_t potential, alignment, off_diagonal;
} result;

/* Private kernels. The caller checks the shape and every row's norm first. */
typedef void kernel(const batch *, result *);
kernel scalar, avx2, avx512;

#endif
