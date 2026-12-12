#ifndef ROUTING_ENGINE_H
#define ROUTING_ENGINE_H

#include <stdint.h>

/* One SIMD lane per sequence. The width leaves tails on both vector paths. */
enum { LIMIT = 65, WIDTH = 263 };
typedef int64_t Row[WIDTH];

typedef struct {
    Row capacity, d, ff;
    Row x[LIMIT], score[2][LIMIT];
} Batch;

typedef struct {
    Row mask[2][LIMIT], out[2][LIMIT];
    Row active[2][LIMIT], causal[2][LIMIT];
    Row flips, leaks, dense, routed;
} Certificate;

enum Fault {
    NON_BINARY = 1, CAPACITY = 2, ORDER = 4, RANK = 8,
    BYPASS = 16, GATE = 32, THRESHOLD = 64, CAUSAL_OUT = 128,
    PREFIX = 256, FLIPS = 512, LEAKS = 1024, COST = 2048,
    BOUNDS = 4096, FUTURE_ONLY = 8192
};

/* Valid inputs are the bounded batches in verify.c. Claimed fields may
   contain arbitrary signed 64-bit values, including on mutation runs. */
typedef void (*Engine)(int length, const Batch *input, const Certificate *claim,
                       Certificate *actual, Row faults);

typedef struct {
    const char *name;
    Engine run;
} Backend;

int available(Backend paths[3]);

#endif
