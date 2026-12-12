#ifndef SPECULATIVE_FIXTURE_H
#define SPECULATIVE_FIXTURE_H

#include <stddef.h>
#include <stdint.h>

static const size_t vocab_sizes[] = {32000, 49152, 128256, 151936};

/* Reversal preserves total mass. Every eleventh weight is zero.
   At the largest size the sum is bounded by 151936 * 4095. */
static uint32_t fill_pair(uint32_t *p, uint32_t *q, size_t n)
{
    uint32_t state = 17, total = 0;
    for (size_t i = 0; i < n; ++i) {
        state = state * 1664525u + 1013904223u;
        uint32_t w = (i + 1) % 11 ? state >> 20 : 0;
        p[i] = w;
        q[n - 1 - i] = w;
        total += w;
    }
    return total;
}

#endif
