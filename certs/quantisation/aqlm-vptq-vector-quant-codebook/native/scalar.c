#include "kernels.h"

static void setup(size_t n, const int32_t *c, const int32_t *x, int32_t *table)
{
    for (size_t k = 0; k < n; ++k) {
        int32_t sum = 0;
        for (size_t j = 0; j < DIM; ++j)
            sum += x[j] * c[j*n+k];
        table[k] = sum;
    }
}

static void gemv(size_t n, size_t m, size_t g, const int32_t *table,
                 const int32_t *index, int32_t *y)
{
    for (size_t h = 0; h < g; ++h) {
        int32_t sum = table[index[h]];
        if (m == 2)
            sum += table[n + (size_t)index[g+h]];
        y[h] = sum;
    }
}

static size_t nearest(size_t n, const int32_t *c, const int32_t *q, int32_t *dist)
{
    size_t best = 0;
    for (size_t k = 0; k < n; ++k) {
        int32_t sum = 0;
        for (size_t j = 0; j < DIM; ++j) {
            const int32_t delta = q[j] - c[j*n+k];
            sum += delta * delta;
        }
        dist[k] = sum;
        if (sum < dist[best])
            best = k;
    }
    return best;
}

const struct kernels scalar = {"scalar", setup, gemv, nearest};
