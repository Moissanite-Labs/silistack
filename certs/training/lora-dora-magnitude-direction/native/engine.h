#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* The last seven columns exercise scalar tails after both vector widths. */
enum { DIM = 4, COLUMNS = 16384 + 7, STRIDE = COLUMNS + 1 };
typedef int64_t Row[STRIDE];
typedef struct {
    Row w[DIM], v[DIM], g[DIM], a[2];
    Row c0, c, m;
} Batch;

/* Everything before RADIAL is a residual. Retain nontrivial intermediates so
   comparing implementations checks more than two arrays of zeros. */
enum {
    NORM0, NORM, ORTHOGONAL, ENERGY, LORA, DORA, UPDATE,
    RADIAL = UPDATE + DIM, DIST_LORA, DIST_DORA, TANGENT,
    FIELDS = TANGENT + DIM
};
typedef struct {
    Row value[FIELDS];
} Results;

typedef void (*Kernel)(const Batch *, Results *, size_t);
typedef struct {
    const char *name;
    Kernel run;
} Engine;

/* Available implementations in increasing dispatch priority. */
enum { MAX_ENGINES = 3 };
size_t available(Engine engines[MAX_ENGINES]);

#endif
