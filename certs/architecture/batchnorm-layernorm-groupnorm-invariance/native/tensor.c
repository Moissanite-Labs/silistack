#include "tensor.h"
#include <string.h>

size_t pack(enum family family, struct shape s, size_t index,
            const int32_t *data, int32_t out[MAX_N])
{
    if (!data || !out || !s.sites || !s.channels || !s.batches ||
        s.sites > MAX_N || s.channels > MAX_N || s.batches > MAX_N)
        return 0;

    if (family == BATCH) {
        if (index >= s.channels || s.batches * s.sites > MAX_N)
            return 0;
        for (size_t b = 0; b < s.batches; ++b) {
            const size_t start = (b * s.channels + index) * s.sites;
            memcpy(out + b * s.sites, data + start, s.sites * sizeof *out);
        }
        return s.batches * s.sites;
    }

    if (family != GROUP && family != LAYER && family != RMS)
        return 0;
    const size_t groups = family == GROUP ? s.groups : 1;
    if (!groups || s.channels % groups || index >= s.batches * groups)
        return 0;
    const size_t n = (s.channels / groups) * s.sites;
    if (n > MAX_N)
        return 0;
    memcpy(out, data + index * n, n * sizeof *out);
    return n;
}
