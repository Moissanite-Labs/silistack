#ifndef TENSOR_H
#define TENSOR_H

#include "norm.h"

/* Dense storage in sample, channel, site order. Groups have equal widths. */
struct shape {
    size_t batches, channels, sites, groups;
};

/* Pack one normalisation domain, returning its length or zero on error.
   Both shape and the requested block index are checked before reading. */
size_t pack(enum family family, struct shape s, size_t index,
            const int32_t *data, int32_t out[MAX_N]);

#endif
