#ifndef ATTENTION_H
#define ATTENTION_H

#include <stdbool.h>
#include <stdint.h>

enum {
    MAX_N = 512, MAX_D = 256, MAX_X = 1 << 20, MAX_V = 1 << 16,
    SCALE = 32, MAX_ENGINES = 3
};

struct problem {
    int n, d, dv, br, bc, causal;
    int64_t q[MAX_N][MAX_D], k[MAX_N][MAX_D], v[MAX_N][MAX_D];
};

struct state {
    int64_t m, z, u[MAX_D];
};

struct result {
    struct state row[MAX_N];
    int pairs, skipped;
};

struct scores {
    int64_t a[MAX_N][MAX_N];
};

struct engine {
    const char *name;
    int64_t (*dot)(const int64_t *, const int64_t *, int);
    void (*accumulate)(int64_t *, const int64_t *, int, int);
    void (*merge)(int64_t *, const int64_t *, int, int, int);
};

int available(const struct engine **list);
bool dense(const struct problem *p, struct scores *s, struct result *out);

/* Requires validated dimensions, entries and active score spans (see dense).
   Read cached scores if supplied, optionally record scores, and compute
   states unless only the scores were requested. */
void tiled(const struct engine *e, const struct problem *p,
           const struct scores *cache, struct scores *trace,
           struct result *out, bool scores_only);

#endif
