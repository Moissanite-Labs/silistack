#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* Each lane is an independent dictionary. w[i][r] stores atom i at row r. */
enum { LANES = 8, MAX_D = 32, MAX_M = 64, MAX_ENGINES = 3 };
typedef int64_t Pack[LANES];

typedef struct {
    int d, m;
    Pack w[MAX_M][MAX_D], z[MAX_M], c, tau, lam;
} Batch;

typedef struct {
    Pack gram[MAX_M][MAX_M], slack, peak, welch;
} Bounds;

typedef struct {
    Pack x[MAX_D], corr[MAX_M], jump[MAX_M], p[MAX_M], dual[MAX_M];
    Pack recovered, kkt;
} Encoding;

typedef struct {
    const char *name;
    void (*gram)(const Batch *, Bounds *);
    void (*encode)(const Batch *, Encoding *);
} Engine;

/* Validate each immutable batch once before calling either kernel. */
int valid(const Batch *a);
size_t engines(Engine out[MAX_ENGINES]);

#endif
