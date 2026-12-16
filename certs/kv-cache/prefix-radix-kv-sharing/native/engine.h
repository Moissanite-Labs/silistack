#ifndef ENGINE_H
#define ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { LANES = 8, LENGTH = 32, LAYERS = 3, REQUESTS = 64, PACKED = 512 };
typedef int64_t Row[LANES];

typedef struct {
    Row x[LENGTH];
    int n;
} Tokens;

typedef struct {
    Row key[LAYERS][LENGTH], value[LAYERS][LENGTH], hidden[LAYERS][LENGTH];
} States;

typedef struct {
    Row token[REQUESTS][LENGTH];
    Row length[REQUESTS];
    int capacity, requests;
} Trace;

typedef struct {
    Row hits[REQUESTS], live[REQUESTS];
} Ledger;

/* Offsets index the two packed arrays independently. */
typedef struct {
    size_t x, y, nx, ny, block;
} Pair;

typedef struct {
    size_t lcp, aligned;
} Match;

typedef struct {
    const char *name;
    void (*match32)(const uint32_t *, const uint32_t *, const Pair *, size_t, Match *);
    void (*match64)(const uint64_t *, const uint64_t *, const Pair *, size_t, Match *);
    void (*prefill)(const Tokens *, States *);
    void (*replay)(const Trace *, Ledger *);
} Engine;

enum { MAX_ENGINES = 3 };
extern const Engine *engines[MAX_ENGINES];
extern int count;
void dispatch(void);
int cross(void);
int benchmark(void);
void make_trace(Trace *trace, int capacity, int requests, unsigned seed);

#endif
