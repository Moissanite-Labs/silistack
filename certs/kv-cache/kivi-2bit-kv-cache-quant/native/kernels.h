#ifndef KV_KERNELS_H
#define KV_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* Row-major, four codes per byte, least significant pair first. Each
   packed row starts at a fresh byte. See runner.c for input bounds. */
typedef struct {
    uint32_t tokens, channels, group;
    int32_t *q, *weights;
    int32_t *key_z, *key_s;     /* ceil(tokens/group) x channels */
    int32_t *value_z, *value_s; /* tokens x ceil(channels/group) */
    uint8_t *keys, *values;
} Block;

typedef void Kernel(const Block *b, int32_t *out);

Kernel scalar_key, scalar_value;
Kernel avx2_key, avx2_value;
Kernel avx512f_key, avx512f_value;

static inline int32_t code(const uint8_t *row, size_t j)
{
    return (row[j / 4] >> (2 * (j % 4))) & 3;
}

#endif
