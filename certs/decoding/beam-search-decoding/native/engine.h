#ifndef DECODING_ENGINE_H
#define DECODING_ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum backend { SCALAR, AVX2, AVX512F, AUTO };

/* Arrays must be disjoint and need only their natural C alignment.
   Flags are 0 or 1. Integer bounds below apply to the mathematical
   inputs and results, before machine arithmetic. */
struct engine {
    const char *name;

    /* A zero keep flag replaces a logit by INT64_MIN. */
    void (*mask)(const int64_t *z, const int64_t *keep, int64_t *out, size_t n);

    /* 2 <= theta <= 3037000499. Output is in units of 1/theta:
       z for repeated z >= 0, z*theta^2 for repeated z < 0, z*theta
       otherwise. Each selected product must fit in int64_t. */
    void (*penalty)(const int64_t *z, const int64_t *repeated, int64_t theta,
                    int64_t *out, size_t n);

    /* Nonnegative mass, 0 <= num <= den, den > 0, max*den <= INT64_MAX.
       Keep iff mass[i]*den >= max(mass)*num. */
    void (*min_p)(const int64_t *mass, int64_t num, int64_t den,
                  int64_t *keep, size_t n);

    /* Nonnegative masses, total <= INT64_MAX and threshold >= 1.
       Write every inclusive sum. Return the first count meeting threshold,
       or n+1 when absent. Nucleus filtering supplies masses in rank order. */
    size_t (*scan)(const int64_t *mass, int64_t threshold, int64_t *prefix,
                   size_t n);

    /* One beam score per row. Token and output matrices use row-major
       storage. Each beam[b] + token[b,v] must fit in int64_t. */
    void (*expand)(const int64_t *beam, const int64_t *token, int64_t *out,
                   size_t rows, size_t cols);

    /* k <= n. Write k indices by decreasing score then increasing index.
       All int64_t scores, including INT64_MIN, participate. */
    void (*topk)(const int64_t *scores, size_t *indices, size_t n, size_t k);
};

/* AUTO chooses the widest supported implementation. Explicit requests for
   unavailable instruction sets and unknown enum values return NULL. */
const struct engine *get_engine(enum backend which);

#endif
