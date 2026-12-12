#include "internal.h"
#include <string.h>

int decode_scalar(Rans *r, size_t rounds, uint32_t *out)
{
    if (!valid_input(r, rounds))
        return 0;
    uint32_t x[LANES], pos[LANES];
    memcpy(x, r->x, sizeof x);
    memcpy(pos, r->pos, sizeof pos);
    const uint32_t mask = (1u << r->m) - 1u;
    for (size_t row = 0; row < rounds; ++row) {
        for (size_t i = 0; i < LANES; ++i) {
            const uint32_t j = x[i] & mask;
            const uint32_t slot = r->slots[j];
            const uint32_t f = (slot >> 16) + 1u;
            out[row * LANES + i] = slot & 65535u;
            uint32_t y = f * (x[i] >> r->m) + r->residues[j];
            while (y < LOWER) {
                if (pos[i] == r->end[i])
                    return 0;
                const uint32_t d = r->digits[pos[i]++];
                if (d >= (1u << r->bits))
                    return 0;
                y = (y << r->bits) | d;
            }
            x[i] = y;
        }
    }
    memcpy(r->x, x, sizeof x);
    memcpy(r->pos, pos, sizeof pos);
    return 1;
}

void encode_scalar(unsigned m, const uint32_t *x, const uint32_t *f,
                   const uint32_t *c, uint32_t *out)
{
    for (size_t i = 0; i < LANES; ++i)
        out[i] = ((x[i] / f[i]) << m) + c[i] + x[i] % f[i];
}
