#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

enum { LANES = 8 };
enum { F, B, W };
typedef int64_t Row[LANES];

/* One column per physical rank. Rows follow issue order on each rank. */
typedef struct {
    Row start, end, duration, local, remote, delta;
} Step;

typedef struct {
    Step *steps;
    size_t lanes;
    Row expected;
} Tile;

typedef struct {
    size_t p, m, v, length, tiles;
    int64_t span, numerator, denominator, attached;
    Tile *tile;
    int64_t *natural, *ordered, total;
} Job;

typedef struct {
    Row peak, finish, idle, left, right, invalid;
} Report;

typedef struct {
    int64_t natural, ordered;
} Sums;

typedef struct {
    const char *name;
    void (*schedule)(const Job *, const Tile *, Report *);
    Sums (*gradient)(const Job *);
} Kernel;

typedef struct {
    Job *jobs;
    size_t count, events, gradients;
} Suite;

int decode(const char *input, Suite *suite);
void release(Suite *suite);
enum Verdict { VALID, INVALID, MISMATCH, MALFORMED };
enum Verdict verify(const Job *job, const Kernel kernels[], size_t n);
size_t mutations(const Kernel kernels[], size_t n);
size_t dispatch(Kernel available[3]);

#endif
