#include "hqq.h"

static int32_t dequantise(const group *g, int i)
{
    const int32_t packed = g->packed[i / 2];
    const int32_t q = (packed >> (4 * (i % 2))) & 15;
    return g->scale * q - g->bias;
}

int32_t scalar_dot(const group *g)
{
    int32_t sum = 0;
    for (int i = 0; i < GROUP; ++i)
        sum += g->x[i] * dequantise(g, i);
    return sum;
}

int32_t scalar_step(const group *restrict g,
                    int32_t r[restrict GROUP], int32_t e[restrict GROUP])
{
    const int32_t t = g->threshold;
    int32_t next = GROUP * g->bias;
    for (int i = 0; i < GROUP; ++i) {
        r[i] = g->weight[i] - dequantise(g, i);
        if (r[i] > t)
            e[i] = r[i] - t;
        else if (r[i] < -t)
            e[i] = r[i] + t;
        else
            e[i] = 0;
        next += e[i] - r[i];
    }
    return next;
}
