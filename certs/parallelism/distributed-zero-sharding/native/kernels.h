#ifndef SHARD_KERNELS_H
#define SHARD_KERNELS_H

#include <stddef.h>
#include <stdint.h>

typedef void kernel(int64_t *dst, const int64_t *src, size_t count);

struct engine {
    const char *name;
    kernel *add;
    kernel *copy;
};

/* Returns the widest supported engine and lists all paths for verification. */
const struct engine *dispatch(const struct engine *paths[static 3], size_t *count);

#endif
