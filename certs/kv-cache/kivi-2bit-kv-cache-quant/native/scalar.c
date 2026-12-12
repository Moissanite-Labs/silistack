#include "kernels.h"

#include <string.h>

void scalar_key(const Block *b, int32_t *out)
{
    const size_t d = b->channels;
    const size_t pitch = (d + 3) / 4;
    for (size_t t = 0; t < b->tokens; ++t) {
        const uint8_t *row = b->keys + t * pitch;
        const size_t base = (t / b->group) * d;
        int32_t sum = 0;
        for (size_t j = 0; j < d; ++j) {
            int32_t key = b->key_z[base + j] + b->key_s[base + j] * code(row, j);
            sum += b->q[j] * key;
        }
        out[t] = sum;
    }
}

void scalar_value(const Block *b, int32_t *out)
{
    const size_t d = b->channels;
    const size_t pitch = (d + 3) / 4;
    memset(out, 0, d * sizeof(*out));
    size_t m = 0;
    for (size_t t = 0; t < b->tokens; ++t) {
        const uint8_t *row = b->values + t * pitch;
        for (size_t start = 0; start < d; start += b->group, ++m) {
            const size_t end = start + b->group < d ? start + b->group : d;
            const int32_t z = b->value_z[m], s = b->value_s[m];
            for (size_t j = start; j < end; ++j) {
                out[j] += b->weights[t] * (z + s * code(row, j));
            }
        }
    }
}
