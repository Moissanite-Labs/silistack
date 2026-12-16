#ifndef EVICTION_ENGINE_H
#define EVICTION_ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum {
    MAX_TOKENS = 257, MAX_STEPS = 64, MAX_DIMS = 8,
    MAX_MASS = 1000000, MAX_ABS_VALUE = 4096, MAX_ENGINES = 3
};

/* Trusted kernel input. The verifier checks all bounds before dispatch.
 * Each step has equal positive mass. Each row has exactly n entries.
 * At least one token is unpinned and the last row has positive kept mass. */
struct batch {
    size_t n, steps, dims;
    int64_t pin[MAX_TOKENS], keep[MAX_TOKENS];
    int64_t weights[MAX_STEPS * MAX_TOKENS];
    int64_t values[MAX_DIMS * MAX_TOKENS];
};

struct result {
    int64_t score[MAX_TOKENS], victim;
    int64_t kept, evicted, residual[MAX_DIMS];
};

struct engine {
    const char *name;
    void (*scores)(const struct batch *, struct result *);
    void (*mass)(const struct batch *, struct result *);
};

/* Return all runnable engines. The last entry is the default dispatch. */
size_t available(struct engine engines[MAX_ENGINES]);
int benchmark(const struct engine *engines, size_t count);

#endif
