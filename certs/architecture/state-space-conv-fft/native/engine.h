#ifndef ENGINE_H
#define ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define PRIME 998244353u
#define MAX_NTT (1u << 23)

typedef uint32_t Word;
typedef struct {
    size_t n;
    Word *reverse;
    Word *roots[2];
    Word scale;
} Plan;

typedef struct {
    Word *a, *b;
} Maps;

typedef struct {
    const char *name;
    void (*ntt)(const Plan *, Word *, bool inverse);
    void (*product)(Word *x, const Word *y, size_t n);
    /* Time-major. Both output buffers have ceil_pow2(length) * lanes entries.
       Input and output buffers are disjoint. All external words are in [0,p). */
    void (*scan)(Maps input, Maps output, size_t length, size_t lanes);
} Engine;

size_t available(const Engine *list[3]);
size_t ceil_pow2(size_t n);
bool plan_init(Plan *plan, size_t n);
void plan_free(Plan *plan);
/* Both operands must already be zero-padded to plan->n. Destroys y. */
void convolve(const Engine *engine, const Plan *plan, Word *x, Word *y);

#endif
