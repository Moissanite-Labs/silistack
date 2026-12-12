#ifndef GEMM_H
#define GEMM_H

#include <stdint.h>

enum {
    DIM = 16, K_MAX = 1024, GROUPS = K_MAX / 32,
    SCALE_MAX = 1000000, MAX_ENGINES = 3
};

/* Contiguous arrays with logical strides. Each output column starts a new
   byte in packed[], even when the previous column has odd length. */
typedef struct {
    int m, n, k, g, za;
    int8_t a[DIM * K_MAX];
    uint8_t packed[DIM * (K_MAX / 2)];
    int32_t z[DIM * GROUPS], scale[DIM * GROUPS];
} Problem;

typedef struct {
    int32_t partial[DIM * DIM * GROUPS];
    int64_t total[DIM * DIM];
} Output;

static inline int groups(const Problem *p)
{
    return (p->k + p->g - 1) / p->g;
}

typedef int32_t (*RawDot)(const int8_t *, const uint8_t *, int);
typedef struct {
    const char *name;
    RawDot dot;
} Engine;

/* Return supported engines in preference order, scalar first, best last. */
int detect(Engine engines[MAX_ENGINES]);
void gemm(const Problem *p, RawDot dot, Output *out);

#endif
