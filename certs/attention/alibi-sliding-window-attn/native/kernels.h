#ifndef KERNELS_H
#define KERNELS_H

#include <stddef.h>
#include <stdint.h>

/*
 * All arrays use signed 64-bit lanes. A validated batch bounds signed factors
 * by INT32_MAX. Products are below 2^62 and scores stay clear of INT64_MIN,
 * the sentinel for a future token. Score, local and slope use one common scale.
 */
enum { CAP = 256, MAX_ENGINES = 3 };
#define SCORE_LIMIT (INT64_C(1) << 61)

struct batch {
    int64_t i[CAP], j[CAP], score[CAP], local[CAP], slope[CAP];
    int64_t length[CAP], width[CAP], layers[CAP];
};

enum field { BIASED, LOST, ACTIVE, REACHED, FULL, EDGES, SAVED, FIELDS };
struct result {
    int64_t v[FIELDS][CAP];
};

typedef void (*kernel)(const struct batch *, struct result *, size_t);
struct engine {
    const char *name;
    kernel score, window, edges;
};

int valid(const struct batch *b, size_t n);
/* Enumerate available engines in dispatch order, preferred engine last. */
size_t engines(const struct engine *out[MAX_ENGINES]);
/* Checked entry point. Return the selected engine or NULL on invalid input. */
const struct engine *evaluate(const struct batch *b, struct result *r, size_t n);

#endif
