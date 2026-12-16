#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum { CAPACITY = 1024, MAX_ENGINES = 3 };

typedef struct {
    int64_t g[CAPACITY], m[CAPACITY], v[CAPACITY], h[CAPACITY];
    int64_t w[CAPACITY], p[CAPACITY], tau[CAPACITY];
    uint16_t u[CAPACITY];
    int16_t d[CAPACITY];
} Batch;

typedef struct {
    int64_t m[CAPACITY], v[CAPACITY], h[CAPACITY], w[CAPACITY];
    int64_t clip[CAPACITY];
    uint16_t stuck[CAPACITY];
    int64_t norm2;
} Result;

/* Call only with n <= CAPACITY and the input bounds in README.md. */
typedef void (*Kernel)(const Batch *, Result *, size_t n);
typedef struct {
    const char *name;
    Kernel update, classify;
} Engine;

/* Returns the available engines with the preferred one last. */
size_t dispatch(Engine engines[MAX_ENGINES]);

#endif
