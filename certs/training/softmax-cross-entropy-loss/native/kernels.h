#ifndef KERNELS_H
#define KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum { IGNORE = -100, RANGE = 12, SCALE = 2 * RANGE };

/*
 * Internal contract: tiles are nonempty, lengths <= 65536, |logit| <= 12.
 * Each weight is <= 2^24 and a partition or a gradient entry is <= 2^40
 * in magnitude. At most 4096 rows are added, so even partial lane sums
 * are bounded by 2^52 in magnitude.
 * A null values array requests the live count.
 */
struct kernels {
    const char *name;
    int64_t (*maximum)(const int64_t *z, size_t n);
    int64_t (*partition)(const int64_t *z, size_t n, int64_t m);
    void (*gradient)(const int64_t *z, size_t n, int64_t m, int64_t sum,
                     int64_t target, int64_t *out);
    int64_t (*masked)(const int64_t *label, const int64_t *values, size_t n);
};

enum { MAX_ENGINES = 3 };
size_t available(const struct kernels *engines[MAX_ENGINES]);

#endif
