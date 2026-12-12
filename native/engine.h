#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum { ROWS = 8195, BLOCK = 256, BLOCKS = (ROWS + BLOCK - 1) / BLOCK };
enum input { P, N, K, NS, BW, BATCH, LENGTH, RATE, A, B, C, D, INPUTS };
enum output {
    M0, M1, M2, M3, ONCE, FULL, NAIVE, DEFERRED, NUM, DEN, EXCESS,
    SCALE, HIDES, RING, TREE, OUTPUTS, NO_FAULT = OUTPUTS
};

/* Unused lanes at the end of the last block are zero-filled. */
struct inputs { uint64_t col[INPUTS][BLOCK]; };
struct outputs { uint64_t col[OUTPUTS][BLOCK]; };
typedef void kernel(const struct inputs *, struct outputs *, size_t, enum output);

struct backend {
    const char *name;
    kernel *run;
};

size_t available(struct backend list[3]);
int benchmark(const struct backend *list, size_t count, const struct inputs *cases);

static inline size_t used(size_t block)
{
    size_t remaining = ROWS - block * BLOCK;
    return remaining < BLOCK ? remaining : BLOCK;
}
#endif
