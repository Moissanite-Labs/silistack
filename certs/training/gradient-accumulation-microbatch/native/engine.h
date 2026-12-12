#ifndef ENGINE_H
#define ENGINE_H

#include <stdint.h>

/* A lane holds one independent experiment. Slots contain token indices or
 * IGNORE, so a partition can reorder tokens as well as change the cuts. */
enum {
    DIM = 4, MAX_M = 16, SLOTS = 16, MAX_N = MAX_M * SLOTS, LANES = 67,
    LIMIT = 32, SCALE = 720720, IGNORE = -100
};

typedef struct {
    int m, total, width;
    int count[MAX_M], index[MAX_M][SLOTS];
    int64_t x[MAX_N][DIM][LANES];
} Batch;

typedef struct {
    int64_t sum[DIM][LANES], weighted[DIM][LANES];
    int64_t bias[DIM][LANES], pairs[DIM][LANES];
    int64_t dot[LANES], reversed[LANES];
    int64_t row[MAX_N][LANES], rms[MAX_N][LANES];
    int64_t group[MAX_N][DIM / 2][LANES];
    int64_t delta[MAX_M][DIM][LANES];
} Result;

/* Call only with a validated batch and a zero-initialized destination. */
typedef void (*Kernel)(const Batch *, Result *, int);
typedef struct {
    const char *name;
    Kernel run;
} Engine;

int reference(const Batch *b, Result *r);
int available(Engine engines[3]);
#endif
