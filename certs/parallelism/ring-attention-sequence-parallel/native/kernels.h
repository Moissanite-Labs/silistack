#ifndef RING_KERNELS_H
#define RING_KERNELS_H

#include <stddef.h>
#include <stdint.h>

enum {
    MAX_P = 32, MAX_B = 64, ROWS = 67, KEYS = MAX_P * MAX_B,
    PLAN_CAPACITY = 4096
};

/* Weights use units of 1/128 and values use units of 1/16. */
typedef struct {
    int32_t weight[KEYS][ROWS];
    int32_t value[KEYS];
} Attention;

typedef struct {
    int64_t num[ROWS], den[ROWS];
} Sums;

typedef struct {
    int32_t devices[PLAN_CAPACITY], rank[PLAN_CAPACITY], block[PLAN_CAPACITY];
    int32_t rate[PLAN_CAPACITY], bandwidth[PLAN_CAPACITY], bytes[PLAN_CAPACITY];
} Plans;

typedef struct {
    int64_t naive[PLAN_CAPACITY], paired[PLAN_CAPACITY];
    int64_t margin[PLAN_CAPACITY], overlaps[PLAN_CAPACITY];
} Results;

typedef struct {
    const char *name;
    void (*accumulate)(const Attention *, const int *, int, int, Sums *);
    void (*evaluate)(const Plans *, size_t, Results *);
} Engine;

enum { MAX_ENGINES = 3 };

/* Supported implementations in priority order, with the preferred one last. */
size_t dispatch(Engine engines[MAX_ENGINES]);

#endif
