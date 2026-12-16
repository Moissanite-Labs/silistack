#ifndef RANS_INTERNAL_H
#define RANS_INTERNAL_H

#include "kernels.h"

static inline int valid_input(const Rans *r, size_t rounds)
{
    if (r->m > 16 || (r->bits != 8 && r->bits != 16)
        || rounds > SIZE_MAX / LANES / sizeof(uint32_t))
        return 0;
    for (size_t i = 0; i < LANES; ++i) {
        if (r->x[i] < LOWER || (r->x[i] >> r->bits) >= LOWER
            || r->pos[i] > r->end[i] || r->end[i] > INT32_MAX)
            return 0;
    }
    return 1;
}

/* With at most 256 slots the two table entries fit in one gather word.
 * Frequency minus one and residue each occupy one byte above the symbol. */
static inline const uint32_t *compact_slots(const Rans *r, uint32_t *packed)
{
    if (r->m > 8)
        return r->slots;
    for (size_t j = 0; j < (1u << r->m); ++j)
        packed[j] = ((r->slots[j] & 0xffff0000u) << 8)
                    | (r->residues[j] << 16) | (r->slots[j] & 0xffffu);
    return packed;
}

#endif
